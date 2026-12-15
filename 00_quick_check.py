# Quick check: exact round trip in both modes, avalanche of one changed sample, error spread, speed.
import time, numpy as np
from cipher import MSRMCipher, L
from common import KEY, NONCE, load, nscr_uaci

rng = np.random.default_rng(1)
for n in (1000, L, 3 * L + 777, 200000):
    x = rng.integers(-32768, 32768, (n, 2)).astype(np.int16)
    for mode in ("stream", "file"):
        c = MSRMCipher(KEY, NONCE, mode)
        assert (c.decrypt(c.encrypt(x)) == x).all(), (n, mode)
print("round trip: exact for all lengths and both modes")

x, sr = load("MU1")
for mode in ("stream", "file"):
    c = MSRMCipher(KEY, NONCE, mode)
    t = time.time(); ct = c.encrypt(x); te = time.time() - t
    x2 = x.copy(); x2[len(x) // 2, 0] ^= 1
    ct2 = c.encrypt(x2)
    if mode == "stream":
        diff = ct["c"] != ct2["c"]; win = np.flatnonzero(diff)
        print(f"{mode}: changed values {diff.sum()} (one window = {L}), span {win.min()}..{win.max()}")
    else:
        print(f"{mode}: NSCR/UACI whole file", nscr_uaci(ct["c"], ct2["c"]))
    bad = ct.copy(); bad["c"] = ct["c"].copy(); bad["c"][len(ct["c"]) // 2] ^= 1
    err = (c.decrypt(bad) != x).sum()
    print(f"   one flipped cipher bit -> {err} wrong decrypted values; encryption {te:.2f} s for {len(x)/sr:.1f} s audio")

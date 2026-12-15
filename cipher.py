# MSRM-LB: 16-bit multichannel audio cipher built on the 4D memristive sine ring map (4D-MSRM)
# and a keyed chaotic lifting butterfly.
#
# Per window of L = 4096 interleaved 16-bit values (2,048 stereo samples):
#   1. the map is seeded from SHA-256(key, nonce, window index[, chain value]) and run 200 warm-up steps,
#   2. its orbit gives 16-bit keystream words (7 words per step),
#   3. joint L/R permutation (sort order of 32-bit keystream values),
#   4. keyed chaotic lifting butterfly: 12 FFT-like stages of integer lifting steps,
#   5. keystream masking (addition mod 2^16).
# Modes: "stream" = windows independent (packet-loss tolerant);
#        "file"   = a forward chained pass and a backward chained pass, so any change reaches every window.
# A partial last window overlaps the previous one, so the cipher keeps the exact length of the audio.
import hashlib
import numpy as np
from numba import njit, prange

M16 = 0xFFFF
LOGL = 12
L = 1 << LOGL           # values per window
WARM = 200              # warm-up steps of the map per window
TWO_PI = 2.0 * np.pi
NPERM = 2 * L                    # words for the permutation (32-bit sort keys)
NBF = LOGL * (L // 2) * 2        # words for the butterfly (two per pair and stage)
NSTG = LOGL * 4                  # words for the stage constants (multiplier, two rotations, spare)
NMASK = L
NWORDS = NPERM + NBF + NSTG + NMASK


# ------------------------------------------------------------------ key schedule
def _u53(h, i):
    """i-th 53-bit fraction in [0,1) from a 32-byte digest stream."""
    v = int.from_bytes(h[8 * i: 8 * i + 8], "little") >> 11
    return v / float(1 << 53)


def key_params(key):
    """Map parameters a, b, c in [10, 100] and k in [0.5, 10] from the 256-bit key (the key domain, see 04_lyapunov.py)."""
    h = hashlib.sha256(b"MSRM-params" + bytes(key)).digest()
    a, b, c = (10.0 + 90.0 * _u53(h, i) for i in range(3))
    k = 0.5 + 9.5 * _u53(h, 3)
    return np.array([a, b, c, k])


def window_state(key, nonce, j, tag=b"S", chain=b""):
    h = hashlib.sha256(b"MSRM-state" + tag + bytes(key) + bytes(nonce) + int(j).to_bytes(8, "little") + chain).digest()
    x, y, z = (2.0 * _u53(h, i) - 1.0 for i in range(3))
    w = TWO_PI * _u53(h, 3)
    return np.array([x, y, z, w])


# ------------------------------------------------------------------ chaotic keystream
@njit(cache=True)
def keystream(p, s0, nwords, warm=WARM):
    """16-bit words from the orbit of the 4D-MSRM: two words from each of x, y, z (bits 16-47 of the
    scaled value) and one from w, i.e. 7 words per step."""
    a, b, c, k = p[0], p[1], p[2], p[3]
    x, y, z, w = s0[0], s0[1], s0[2], s0[3]
    for _ in range(warm):
        g = k * np.cos(w)
        x, y, z, w = np.sin(a * y + g * x), np.sin(b * z + g * y), np.sin(c * x + g * z), (w + x) % TWO_PI
    out = np.empty(nwords, np.int64)
    n = 0
    sc = 2.0 ** 47
    while n < nwords:
        g = k * np.cos(w)
        x, y, z, w = np.sin(a * y + g * x), np.sin(b * z + g * y), np.sin(c * x + g * z), (w + x) % TWO_PI
        vx = np.int64((x + 1.0) * sc); vy = np.int64((y + 1.0) * sc); vz = np.int64((z + 1.0) * sc)
        vw = np.int64(w * (2.0 ** 45))
        for v in (vx & M16, (vx >> 16) & M16, vy & M16, (vy >> 16) & M16, vz & M16, (vz >> 16) & M16,
                  (vw ^ (vw >> 16)) & M16):
            if n < nwords:
                out[n] = v
                n += 1
    return out


# ------------------------------------------------------------------ keyed chaotic lifting butterfly
@njit(cache=True, inline="always")
def rotl(v, r):
    r &= 15
    return ((v << r) | (v >> (16 - r))) & M16 if r else v


@njit(cache=True, inline="always")
def pfun(e, kw, m, r):
    """Keyed function of the lifting steps: XOR with a keystream word, multiplication by an odd number
    and rotation. It is a bijection of the 16-bit words, so every input difference gives an output difference,
    and it mixes XOR with modular arithmetic, so it is nonlinear over both."""
    return rotl(((e ^ kw) * m) & M16, r)


@njit(cache=True)
def butterfly_fwd(v, kb, ks, stages=LOGL):
    """v: window of L values (modified in place). kb: 2 words per pair and stage; ks: 4 words per stage.
    Stage l pairs position i (bit l = 0) with j = i + 2^l: d = v_j - P1(v_i), s = v_i + P2(d)."""
    n = v.size; half = n // 2
    for l in range(stages):
        m1 = ks[4 * l] | 1; r1 = 1 + ks[4 * l + 1] % 15; r2 = 1 + ks[4 * l + 2] % 15; m2 = ks[4 * l + 3] | 1
        base = 2 * half * l; h = 1 << l; q = 0
        for g in range(0, n, 2 * h):
            for i in range(g, g + h):
                j = i + h
                d = (v[j] - pfun(v[i], kb[base + 2 * q], m1, r1)) & M16
                v[i] = (v[i] + pfun(d, kb[base + 2 * q + 1], m2, r2)) & M16
                v[j] = d
                q += 1
    return v


@njit(cache=True)
def butterfly_inv(v, kb, ks, stages=LOGL):
    n = v.size; half = n // 2
    for l in range(stages - 1, -1, -1):
        m1 = ks[4 * l] | 1; r1 = 1 + ks[4 * l + 1] % 15; r2 = 1 + ks[4 * l + 2] % 15; m2 = ks[4 * l + 3] | 1
        base = 2 * half * l; h = 1 << l; q = 0
        for g in range(0, n, 2 * h):
            for i in range(g, g + h):
                j = i + h
                d = v[j]
                u = (v[i] - pfun(d, kb[base + 2 * q + 1], m2, r2)) & M16
                v[j] = (d + pfun(u, kb[base + 2 * q], m1, r1)) & M16
                v[i] = u
                q += 1
    return v


@njit(cache=True)
def perm_from(ksp):
    keys = (ksp[0::2] << 16) | ksp[1::2]
    return np.argsort(keys, kind="mergesort")


@njit(cache=True)
def enc_window(v, p, s0, use_perm=True, use_bf=True, use_mask=True):
    ks = keystream(p, s0, NWORDS)
    o = 0
    ksp = ks[o:o + NPERM]; o += NPERM
    kb = ks[o:o + NBF]; o += NBF
    kst = ks[o:o + NSTG]; o += NSTG
    km = ks[o:o + NMASK]
    x = v.copy()
    if use_perm:
        x = x[perm_from(ksp)]
    if use_bf:
        butterfly_fwd(x, kb, kst)
    if use_mask:
        x = (x + km) & M16
    return x


@njit(cache=True)
def dec_window(cw, p, s0, use_perm=True, use_bf=True, use_mask=True):
    ks = keystream(p, s0, NWORDS)
    o = 0
    ksp = ks[o:o + NPERM]; o += NPERM
    kb = ks[o:o + NBF]; o += NBF
    kst = ks[o:o + NSTG]; o += NSTG
    km = ks[o:o + NMASK]
    x = cw.copy()
    if use_mask:
        x = (x - km) & M16
    if use_bf:
        butterfly_inv(x, kb, kst)
    if use_perm:
        y = np.empty_like(x)
        y[perm_from(ksp)] = x
        x = y
    return x


@njit(parallel=True, cache=True)
def enc_many(V, p, S0, use_perm=True, use_bf=True, use_mask=True):
    out = np.empty_like(V)
    for i in prange(V.shape[0]):
        out[i] = enc_window(V[i], p, S0[i], use_perm, use_bf, use_mask)
    return out


@njit(parallel=True, cache=True)
def dec_many(C, p, S0, use_perm=True, use_bf=True, use_mask=True):
    out = np.empty_like(C)
    for i in prange(C.shape[0]):
        out[i] = dec_window(C[i], p, S0[i], use_perm, use_bf, use_mask)
    return out


# ------------------------------------------------------------------ framing and modes
def windows(n):
    """Start indices of the windows. A partial last window is shifted back to end at n (overlap)."""
    if n <= L:
        return [0]
    st = list(range(0, n - L + 1, L))
    if st[-1] + L < n:
        st.append(n - L)
    return st


def _chain(c, prev, cur):
    """Chain value: SHA-256 of the part of the previous cipher window that the current window does not overlap."""
    if prev is None:
        return b""
    seg = c[prev: min(prev + L, cur)]
    return hashlib.sha256(np.ascontiguousarray(seg, np.uint16).tobytes()).digest()


class MSRMCipher:
    """key: 16 x 16-bit words (256 bits); nonce: 8 x 16-bit words (128 bits). Never reuse a nonce."""

    def __init__(self, key, nonce, mode="stream", parts=(True, True, True)):
        self.key = np.asarray(key, np.uint16)
        self.nonce = np.asarray(nonce, np.uint16)
        self.mode = mode
        self.p = key_params(self.key)
        self.parts = parts

    # one pass over the value sequence (chained or not)
    def _pass_enc(self, v, tag, chained):
        n = v.size; st = windows(n); c = v.copy(); prev = None
        if not chained:                                  # independent windows: full windows in parallel
            nf = n // L
            S0 = np.array([window_state(self.key, self.nonce, j, tag) for j in range(len(st))])
            c[:nf * L] = enc_many(c[:nf * L].reshape(nf, L), self.p, S0[:nf], *self.parts).reshape(-1)
            if len(st) > nf:
                s = st[-1]; c[s:s + L] = enc_window(c[s:s + L], self.p, S0[-1], *self.parts)
            return c
        for j, s in enumerate(st):
            s0 = window_state(self.key, self.nonce, j, tag, _chain(c, prev, s) if chained else b"")
            c[s:s + L] = enc_window(c[s:s + L], self.p, s0, *self.parts)
            prev = s
        return c

    def _pass_dec(self, c, tag, chained):
        n = c.size; st = windows(n); v = c.copy()
        if not chained:
            nf = n // L
            S0 = np.array([window_state(self.key, self.nonce, j, tag) for j in range(len(st))])
            if len(st) > nf:
                s = st[-1]; v[s:s + L] = dec_window(v[s:s + L], self.p, S0[-1], *self.parts)
            v[:nf * L] = dec_many(v[:nf * L].reshape(nf, L), self.p, S0[:nf], *self.parts).reshape(-1)
            return v
        for j in range(len(st) - 1, -1, -1):       # reverse order: undo overlaps and chains
            s = st[j]; prev = st[j - 1] if j > 0 else None
            s0 = window_state(self.key, self.nonce, j, tag, _chain(v, prev, s) if chained else b"")
            v[s:s + L] = dec_window(v[s:s + L], self.p, s0, *self.parts)
        return v

    def encrypt_values(self, v):
        v = np.asarray(v, np.int64)
        pad = 0
        if v.size < L:                                   # very short clip: pad to one window
            pad = L - v.size; v = np.concatenate([v, np.zeros(pad, np.int64)])
        if self.mode == "stream":
            c = self._pass_enc(v, b"S", False)
        else:
            c = self._pass_enc(v, b"F", True)
            c = self._pass_enc(c[::-1].copy(), b"B", True)[::-1].copy()
        return c, pad

    def decrypt_values(self, c, pad=0):
        c = np.asarray(c, np.int64)
        if self.mode == "stream":
            v = self._pass_dec(c, b"S", False)
        else:
            v = self._pass_dec(c[::-1].copy(), b"B", True)[::-1].copy()
            v = self._pass_dec(v, b"F", True)
        return v[:v.size - pad] if pad else v

    # audio interface: int16 array (samples, channels), channels interleaved
    def encrypt(self, x):
        x = np.asarray(x)
        v = (x.astype(np.int64) + 32768).reshape(-1)
        c, pad = self.encrypt_values(v)
        return {"c": c, "pad": pad, "shape": x.shape}

    def decrypt(self, ct):
        v = self.decrypt_values(ct["c"], ct["pad"])
        return (v - 32768).astype(np.int16).reshape(ct["shape"])

    @staticmethod
    def to_int16(ct):
        """Cipher values as a playable int16 signal of the original shape (only when no padding)."""
        return (ct["c"][: int(np.prod(ct["shape"]))] - 32768).astype(np.int16).reshape(ct["shape"])

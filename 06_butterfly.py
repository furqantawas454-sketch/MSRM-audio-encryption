# Analysis of the keyed chaotic lifting butterfly: avalanche stage by stage, ablation of the cipher steps,
# and comparison with classic two-pass chained diffusion.
import time
import numpy as np
from numba import njit
from common import *
from cipher import (keystream, butterfly_fwd, butterfly_inv, enc_window, key_params, window_state,
                    L, LOGL, NWORDS, NPERM, NBF, NSTG, M16)

p = key_params(KEY)
rng = np.random.default_rng(3)
T = 300


def parts(s0):
    ks = keystream(p, s0, NWORDS)
    return ks[NPERM:NPERM + NBF], ks[NPERM + NBF:NPERM + NBF + NSTG]


# ---------------- avalanche after each stage
frac = np.zeros((T, LOGL + 1)); bits = np.zeros((T, LOGL + 1))
for t in range(T):
    s0 = window_state(KEY, NONCE, t)
    kb, kst = parts(s0)
    v = rng.integers(0, 65536, L).astype(np.int64)
    v2 = v.copy(); i = rng.integers(L); v2[i] ^= 1 << int(rng.integers(16))
    for st in range(LOGL + 1):
        a = butterfly_fwd(v.copy(), kb, kst, st); b = butterfly_fwd(v2.copy(), kb, kst, st)
        frac[t, st] = (a != b).mean()
        bits[t, st] = np.unpackbits((a ^ b).astype(">u2").view(np.uint8)).mean()
setnum(BfNSCR=100 * frac[:, -1].mean(), BfNSCRmin=100 * frac[:, -1].min(), BfBits=100 * bits[:, -1].mean())
fig, axs = plt.subplots(1, 2, figsize=(W2, 2.2))
stg = np.arange(LOGL + 1)
axs[0].semilogy(stg, 100 * frac.mean(0), color=C1, marker="o", ms=3, lw=1, label="measured")
axs[0].semilogy(stg, 100 * 2.0 ** stg / L, color="k", ls=":", lw=0.8, label="$2^{l}/L$ (bound)")
axs[0].set_xlabel("number of stages $l$"); axs[0].set_ylabel("changed values (%)"); axs[0].legend(frameon=False, fontsize=7)
axs[0].set_title("(a) spread of a one-bit change", fontsize=9)
axs[1].plot(stg, 100 * bits.mean(0), color=C2, marker="s", ms=3, lw=1)
axs[1].axhline(50, color="0.4", ls="--", lw=0.6)
axs[1].set_xlabel("number of stages $l$"); axs[1].set_ylabel("changed bits (%)")
axs[1].set_title("(b) bit change rate", fontsize=9)
for ax in axs:
    ax.set_xticks(stg)
fig.tight_layout(w_pad=1.2)
savefig(fig, "fig_butterfly")

# ---------------- ablation of the steps on one window of real speech and of silence
from cipher import enc_window as ew
x, sr = load("SP1"); vs = (x[:, 0].astype(np.int64) + 32768)[40000:40000 + L]
vz = np.full(L, 32768, np.int64)
variants = [("Masking only", (False, False, True)), ("Permutation + masking", (True, False, True)),
            ("Butterfly + masking", (False, True, True)), ("Permutation + butterfly", (True, True, False)),
            ("Full cipher", (True, True, True))]
rows = []
for name, fl in variants:
    ns, ua = [], []
    for t in range(100):
        s0 = window_state(KEY, NONCE, t)
        a = ew(vs, p, s0, *fl); v2 = vs.copy(); i = rng.integers(L); v2[i] ^= 1
        b = ew(v2, p, s0, *fl)
        ns.append(100 * (a != b).mean()); ua.append(100 * (np.abs(a - b) / 65535).mean())
    s0 = window_state(KEY, NONCE, 0)
    cs = ew(vs, p, s0, *fl).astype(float); cz = ew(vz, p, s0, *fl)
    adj = np.corrcoef(cs[:-1], cs[1:])[0, 1]
    rows.append([name, f"{np.mean(ns):.4f}", f"{np.mean(ua):.4f}", f"{adj:.4f}", f"{len(np.unique(cz)):,}"])
    print(rows[-1])
write_table("t_bf_ablation", "Effect of each cipher step on one window of speech (clip SP1) and of silence.", "tab:bfablation",
            ["Steps used", "NSCR (\\%)", "UACI (\\%)", "Adj. corr.", "Distinct values, silence"], rows,
            note="One window of $L=4096$ values. NSCR and UACI: mean of 100 one-bit changes of the plain window (ideal 99.9985\\% and 33.3338\\%). Last column: distinct values among the 4,096 cipher values of a silent window.")


# ---------------- comparison with classic chained diffusion (forward + backward pass)
@njit(cache=True)
def chain_fwd(v, k):
    c = v.copy(); prev = k[0]
    for i in range(c.size):
        c[i] = (c[i] + prev + k[i]) & M16; prev = c[i]
    prev = k[1]
    for i in range(c.size - 1, -1, -1):
        c[i] = (c[i] + prev + k[c.size + i - 1 if i > 0 else 2]) & M16; prev = c[i]
    return c


@njit(cache=True)
def chain_inv(c, k):
    v = c.copy(); n = v.size
    for i in range(n):
        nxt = c[i + 1] if i + 1 < n else k[1]
        v[i] = (v[i] - nxt - k[n + i - 1 if i > 0 else 2]) & M16
    out = v.copy()
    for i in range(n - 1, -1, -1):
        prev = v[i - 1] if i > 0 else k[0]
        out[i] = (v[i] - prev - k[i]) & M16
    return out


s0 = window_state(KEY, NONCE, 0); kb, kst = parts(s0)
kc = keystream(p, s0, 2 * L)
v = rng.integers(0, 65536, L).astype(np.int64)
assert (chain_inv(chain_fwd(v, kc), kc) == v).all()
assert (butterfly_inv(butterfly_fwd(v.copy(), kb, kst), kb, kst) == v).all()


def timeit(f, reps=2000):
    f(); t = time.perf_counter()
    for _ in range(reps):
        f()
    return 1e6 * (time.perf_counter() - t) / reps


t_bf = timeit(lambda: butterfly_fwd(v.copy(), kb, kst)); t_ch = timeit(lambda: chain_fwd(v, kc))
t_bfi = timeit(lambda: butterfly_inv(v.copy(), kb, kst)); t_chi = timeit(lambda: chain_inv(v, kc))
ns_bf, ns_ch, er_bf, er_ch, lo_ch = [], [], [], [], []
for t in range(T):
    v2 = v.copy(); i = rng.integers(L); v2[i] ^= 1
    ns_bf.append(100 * (butterfly_fwd(v.copy(), kb, kst) != butterfly_fwd(v2.copy(), kb, kst)).mean())
    ns_ch.append(100 * (chain_fwd(v, kc) != chain_fwd(v2, kc)).mean())
    lo_ch.append(i)
c_bf = butterfly_fwd(v.copy(), kb, kst); c_ch = chain_fwd(v, kc)
for t in range(T):
    i = rng.integers(L)
    d = c_bf.copy(); d[i] ^= 1; er_bf.append((butterfly_inv(d, kb, kst) != v).sum())
    d = c_ch.copy(); d[i] ^= 1; er_ch.append((chain_inv(d, kc) != v).sum())
# differential predictability: the same input difference, many random windows and keys
def diff_repeat(f):
    D = []
    for t in range(200):
        s0 = window_state(KEY, NONCE, 1000 + t); kb_, kst_ = parts(s0); kc_ = keystream(p, s0, 2 * L)
        a = rng.integers(0, 65536, L).astype(np.int64); b = a.copy(); b[100] = (b[100] + 1) & M16
        D.append(tuple(((f(b, kb_, kst_, kc_) - f(a, kb_, kst_, kc_)) & M16)[:64]))
    _, cnt = np.unique(np.array(D), axis=0, return_counts=True)
    return 100 * cnt.max() / len(D)


dr_bf = diff_repeat(lambda x, kb_, kst_, kc_: butterfly_fwd(x.copy(), kb_, kst_))
dr_ch = diff_repeat(lambda x, kb_, kst_, kc_: chain_fwd(x, kc_))
setnum(DiffRepBf=dr_bf, DiffRepCh=dr_ch)
rows = [["Lifting butterfly (this work)", f"{LOGL}", f"{t_bf:.1f}", f"{t_bfi:.1f}", f"{np.mean(ns_bf):.4f}", f"{np.min(ns_bf):.4f}", f"{np.mean(er_bf):.0f}", f"{dr_bf:.1f}"],
        ["Two-pass chained diffusion", f"{2 * L:,}", f"{t_ch:.1f}", f"{t_chi:.1f}", f"{np.mean(ns_ch):.4f}", f"{np.min(ns_ch):.4f}", f"{np.mean(er_ch):.1f}", f"{dr_ch:.1f}"]]
write_table("t_bf_compare", "Lifting butterfly against classic two-pass chained diffusion on one window.", "tab:bfcompare",
            ["Diffusion", "Depth", "Enc. ($\\mu$s)", "Dec. ($\\mu$s)", "NSCR (\\%)", "NSCR min. (\\%)", "Error spread", "Same diff. (\\%)"], rows, size="scriptsize",
            note="$L=4096$ values, 300 random one-bit changes. Depth: number of steps that must run one after another. Times: one core, mean of 2,000 runs. Error spread: wrong values after decrypting a window with one flipped cipher bit. Same diff.: share of 200 random windows and keys in which the input difference $+1$ at one position gives the most common output difference (modulo $2^{16}$).")
setnum(BfTime=t_bf, ChTime=t_ch, BfErr=np.mean(er_bf), ChErr=np.mean(er_ch), ChNSCRmin=np.min(ns_ch))
print(rows)

# Complexity of the 4D-MSRM: permutation entropy (PE), spectral entropy (SE) and C0 against each parameter,
# the 0-1 test, and a comparison with classic and recent chaotic maps (LEs, SampEn, PE, SE, C0, K).
import numpy as np
from math import factorial
from numba import njit
from common import *
from msrm import orbit, lyap, DEFAULT, X0

P0 = np.array(DEFAULT); S0 = np.array(X0)


def perm_entropy(s, m=5):
    n = s.size - m + 1
    idx = np.argsort(np.lib.stride_tricks.sliding_window_view(s, m), axis=1)
    codes = (idx * (m ** np.arange(m))).sum(1)
    _, cnt = np.unique(codes, return_counts=True)
    p = cnt / n
    return float(-(p * np.log(p)).sum() / np.log(factorial(m)))


def spectral_entropy(s):
    X = np.abs(np.fft.rfft(s - s.mean()))[1:] ** 2
    p = X / X.sum(); p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(X.size))


def c0(s, r=5.0):
    F = np.fft.fft(s); P = np.abs(F) ** 2
    G = np.where(P > r * P.mean(), F, 0)
    return float(np.sum(np.abs(s - np.real(np.fft.ifft(G))) ** 2) / np.sum(np.abs(s) ** 2))


@njit(cache=True)
def sampen(s, m=2, rr=0.2):
    r = rr * np.std(s); n = s.size
    B = 0; A = 0
    for i in range(n - m):
        for j in range(i + 1, n - m):
            ok = True
            for t in range(m):
                if abs(s[i + t] - s[j + t]) > r:
                    ok = False; break
            if ok:
                B += 1
                if abs(s[i + m] - s[j + m]) <= r:
                    A += 1
    return -np.log(A / B) if A > 0 and B > 0 else np.inf


def zero_one_K(s, nc=100, seed=0):
    """Gottwald-Melbourne 0-1 test (correlation method), median K over random c."""
    g = np.random.default_rng(seed); N = s.size; ncut = N // 10; Ks = []
    jj = np.arange(1, N + 1)
    for c in g.uniform(np.pi / 5, 4 * np.pi / 5, nc):
        p = np.cumsum(s * np.cos(jj * c)); q = np.cumsum(s * np.sin(jj * c))
        n = np.arange(1, ncut + 1)
        M = np.array([np.mean((p[k:] - p[:-k]) ** 2 + (q[k:] - q[:-k]) ** 2) for k in n])
        D = M - (np.mean(s) ** 2) * (1 - np.cos(n * c)) / (1 - np.cos(c))
        Ks.append(np.corrcoef(n, D)[0, 1])
    return float(np.median(Ks))


# ---------------- complexity against each parameter (series of x, 4,000 points)
names = ["a", "b", "c", "k"]; NP = 160
fig, axs = plt.subplots(1, 4, figsize=(W2, 2.0), sharey=True)
for j, pn in enumerate(names):
    v = np.linspace(0, 10, NP); pe, se, cc = [], [], []
    for vv in v:
        P = P0.copy(); P[j] = vv
        s = orbit(P, S0, 4000, 1000)[:, 0]
        if np.std(s) < 1e-12:
            pe.append(0); se.append(0); cc.append(0); continue
        pe.append(perm_entropy(s)); se.append(spectral_entropy(s)); cc.append(c0(s))
    axs[j].plot(v, se, color=C1, lw=0.8, label="SE"); axs[j].plot(v, pe, color=C2, lw=0.8, ls="--", label="PE")
    axs[j].plot(v, cc, color=C3, lw=0.8, ls=":", label="$C_0$")
    axs[j].set_xlabel(f"${pn}$"); axs[j].set_title(f"({'abcd'[j]}) against ${pn}$", fontsize=9)
axs[0].set_ylabel("complexity"); axs[0].legend(frameon=False, fontsize=6.5, loc="lower right")
fig.tight_layout(w_pad=0.4)
savefig(fig, "fig_complexity")

# ---------------- comparison maps
def logistic(v):  return np.array([4 * v[0] * (1 - v[0])])
def sine(v):      return np.array([np.sin(np.pi * v[0])])
def henon(v):     return np.array([1 - 1.4 * v[0] ** 2 + v[1], 0.3 * v[0]])
def slmm(v):      # 2D sine logistic modulation map (Hua et al. 2015), a = 1, b = 3
    x = (np.sin(np.pi * v[1]) + 3) * v[0] * (1 - v[0]); y = (np.sin(np.pi * x) + 3) * v[1] * (1 - v[1]); return np.array([x, y])
def lscm(v):      # 2D logistic-sine coupling map (Hua et al. 2018), r = 0.99
    r = 0.99
    x = np.sin(np.pi * (4 * r * v[0] * (1 - v[0]) + (1 - r) * np.sin(np.pi * v[1])))
    y = np.sin(np.pi * (4 * r * v[1] * (1 - v[1]) + (1 - r) * np.sin(np.pi * x))); return np.array([x, y])
def hyper4(v):    # 4D-MSRM
    a, b, c, k = P0; g = k * np.cos(v[3])
    return np.array([np.sin(a * v[1] + g * v[0]), np.sin(b * v[2] + g * v[1]), np.sin(c * v[0] + g * v[2]), (v[3] + v[0]) % (2 * np.pi)])


def spectrum(f, v0, n=20000, skip=1000, h=1e-7):
    v = np.array(v0, float); d = v.size
    for _ in range(skip):
        v = f(v)
    Q = np.eye(d); s = np.zeros(d); xs = np.empty(n)
    for t in range(n):
        J = np.empty((d, d))
        for i in range(d):
            e = np.zeros(d); e[i] = h
            J[:, i] = (f(v + e) - f(v - e)) / (2 * h)
        v = f(v); xs[t] = v[0]
        Q, R = np.linalg.qr(J @ Q); s += np.log(np.abs(np.diag(R)))
    return np.sort(s / n)[::-1], xs


maps = [("Logistic, $r=4$", logistic, [0.31], "may1976"), ("Sine, $\\mu=1$", sine, [0.31], "hua2015slmm"),
        ("H\\'enon, $(1.4,0.3)$", henon, [0.1, 0.1], "henon1976"), ("2D-SLMM", slmm, [0.3, 0.4], "hua2015slmm"),
        ("2D-LSCM", lscm, [0.3, 0.4], "hua2018lscm"), ("4D-MSRM (this work)", hyper4, list(X0), None)]
rows = []
for name, f, v0, ref in maps:
    le, xs = spectrum(f, v0)
    s = xs[-2000:]
    row = [name + (f" \\cite{{{ref}}}" if ref else ""), str(len(v0)), f"{le[0]:.4f}", str(int((le > 1e-3).sum())),
           f"{sampen(s):.4f}", f"{perm_entropy(xs[-10000:]):.4f}", f"{spectral_entropy(xs[-10000:]):.4f}",
           f"{c0(xs[-10000:]):.4f}", f"{zero_one_K(xs[-5000:]):.4f}"]
    rows.append(row); print(row)
setnum(SampEnOurs=float(rows[-1][4]), KOurs=float(rows[-1][8]))
write_table("t_complexity", "Dynamical and complexity measures of the 4D-MSRM and five well-known chaotic maps.", "tab:complexity",
            ["Map", "Dim.", "$\\lambda_{\\max}$", "PLEs", "SampEn", "PE", "SE", "$C_0$", "$K$"], rows, size="scriptsize",
            note="All values computed here with the same code on the first state variable. PLEs: number of positive Lyapunov exponents. SampEn: $m=2$, $r=0.2\\sigma$, 2,000 points. PE: order 5. $K$: 0--1 test, median over 100 values of $c$ ($K\\approx1$ means chaos).")
print("done")

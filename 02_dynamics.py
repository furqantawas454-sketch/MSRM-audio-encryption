# Basic dynamics of the 4D-MSRM: discrete memristor loops, phase portraits, time series and
# sensitivity, the line of equilibria and its eigenvalues, and the memristor ablation (k = 0).
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from common import *
from msrm import orbit, lyap, DEFAULT, X0

P0 = np.array(DEFAULT); S0 = np.array(X0)
TOL = 0.01

# ---------------- discrete memristor: pinched hysteresis loops and memductance
fig, axs = plt.subplots(1, 3, figsize=(W2, 2.2))
n = np.arange(4000)
for om, col, ls in [(0.05, C1, "-"), (0.15, C2, "--"), (0.5, C3, ":")]:
    i = 1.2 * np.sin(om * n); q = np.zeros(n.size); q[0] = 0.0
    for t in range(1, n.size):
        q[t] = q[t - 1] + i[t - 1]
    v = np.cos(q) * i
    axs[0].plot(i[-800:], v[-800:], color=col, lw=0.8, ls=ls, label=f"$\\omega={om}$")
axs[0].set_xlabel("input $i_n$"); axs[0].set_ylabel("output $v_n$"); axs[0].legend(frameon=False, fontsize=7)
axs[0].set_title("(a) pinched loops, $q_0=0$", fontsize=9)
for q0, col, ls in [(0.0, C1, "-"), (1.0, C2, "--"), (2.0, C3, ":")]:
    i = 1.2 * np.sin(0.1 * n); q = np.zeros(n.size); q[0] = q0
    for t in range(1, n.size):
        q[t] = q[t - 1] + i[t - 1]
    axs[1].plot(i[-800:], (np.cos(q) * i)[-800:], color=col, lw=0.8, ls=ls, label=f"$q_0={q0:g}$")
axs[1].set_xlabel("input $i_n$"); axs[1].legend(frameon=False, fontsize=7)
axs[1].set_title("(b) effect of the initial charge", fontsize=9)
qq = np.linspace(0, 2 * np.pi, 400)
axs[2].plot(qq, np.cos(qq), color=C1, lw=1)
axs[2].axhline(0, color="0.6", lw=0.5)
axs[2].set_xlabel("charge $q$"); axs[2].set_ylabel("memductance $W(q)=\\cos q$")
axs[2].set_xticks([0, np.pi, 2 * np.pi]); axs[2].set_xticklabels(["0", "$\\pi$", "$2\\pi$"])
axs[2].set_title("(c) memductance", fontsize=9)
fig.tight_layout(w_pad=1.0)
savefig(fig, "fig_memristor")

# ---------------- phase portraits: route from chaos to hyperchaos as the ring gains grow
SETS = [(1.5, 1.6, 1.7, 1.0), (2.0, 2.2, 2.4, 1.0), DEFAULT]
fig = plt.figure(figsize=(W2, 4.7))
for k, p in enumerate(SETS):
    P = np.array(p); o = orbit(P, S0, 50000, 3000); x, y, z, w = o.T
    le = np.sort(lyap(P, S0, 20000, 2000))[::-1]
    npos = int((le > TOL).sum())
    ax = fig.add_subplot(2, 3, k + 1, projection="3d")
    ax.scatter(x, y, z, s=0.05, c=w, cmap="viridis", lw=0, rasterized=True)
    ax.set_xlabel("$x$", labelpad=-6); ax.set_ylabel("$y$", labelpad=-6); ax.set_zlabel("$z$", labelpad=-7)
    ax.tick_params(labelsize=6, pad=-2); ax.view_init(22, -55)
    ax.set_title(f"({'abc'[k]}) $(a,b,c,k)=({p[0]:g},{p[1]:g},{p[2]:g},{p[3]:g})$\n{npos} positive LE" + ("s" if npos > 1 else ""), fontsize=8, pad=-2)
    ax = fig.add_subplot(2, 3, k + 4)
    ax.scatter(x, w, s=0.05, color=[C1, C2, C3][k], lw=0, rasterized=True)
    ax.set_xlabel("$x$"); ax.set_ylabel("$w$", labelpad=0); ax.set_ylim(0, 2 * np.pi)
    ax.set_title(f"({'def'[k]}) $x$–$w$ plane", fontsize=9)
    setnum(**{f"PhaseLE{'ABC'[k]}{'xyzw'[i]}": le[i] for i in range(4)})
fig.tight_layout(h_pad=0.8, w_pad=0.8)
savefig(fig, "fig_phase")

# ---------------- time series and sensitivity to the initial state
o1 = orbit(P0, S0, 120, 0)
S1 = S0.copy(); S1[0] += 1e-10
o2 = orbit(P0, S1, 120, 0)
fig, axs = plt.subplots(1, 3, figsize=(W2, 2.0))
axs[0].plot(np.arange(120), o1[:, 0], color=C1, lw=0.8, marker="o", ms=1.5)
axs[0].set_xlabel("iteration $n$"); axs[0].set_ylabel("$x_n$"); axs[0].set_title("(a) time series of $x$", fontsize=9)
axs[1].plot(np.arange(120), o1[:, 0], color=C1, lw=0.8, label="$x_0=0.1$")
axs[1].plot(np.arange(120), o2[:, 0], color=C2, lw=0.8, ls="--", label="$x_0=0.1+10^{-10}$")
axs[1].set_xlabel("iteration $n$"); axs[1].legend(frameon=False, fontsize=6.5, loc="lower left")
axs[1].set_title("(b) two nearby orbits", fontsize=9)
d = np.abs(o1 - o2).max(1)
axs[2].semilogy(np.arange(120), d + 1e-18, color=C4, lw=0.8)
lam1 = lyap(P0, S0, 20000, 1000)[0]
nn = np.arange(0, 25)
axs[2].semilogy(nn, 1e-10 * np.exp(lam1 * nn), color="k", lw=0.6, ls=":", label=f"slope $\\lambda_x={lam1:.2f}$")
axs[2].set_xlabel("iteration $n$"); axs[2].set_ylabel("max. distance"); axs[2].legend(frameon=False, fontsize=6.5)
axs[2].set_title("(c) separation", fontsize=9)
fig.tight_layout(w_pad=0.8)
savefig(fig, "fig_timeseries")
nsep = int(np.argmax(d > 0.1))
setnum(SepIter=nsep)

# ---------------- line of equilibria E_w = (0,0,0,w): eigenvalues of the Jacobian
a, b, c, k = P0
r = (a * b * c) ** (1 / 3)
ww = np.linspace(0, 2 * np.pi, 400)
mods = []
for wv in ww:
    g = k * np.cos(wv)
    J = np.array([[g, a, 0, 0], [0, g, b, 0], [c, 0, g, 0], [1, 0, 0, 1.0]])
    mods.append(np.sort(np.abs(np.linalg.eigvals(J))))
mods = np.array(mods)
fig, ax = plt.subplots(figsize=(W1, 2.1))
for j, (col, ls) in enumerate([(C3, ":"), (C2, "--"), (C1, "-"), (C4, "-.")]):
    ax.plot(ww, mods[:, j], color=col, lw=1, ls=ls)
ax.axhline(1, color="0.5", lw=0.5)
ax.set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi]); ax.set_xticklabels(["0", "$\\pi/2$", "$\\pi$", "$3\\pi/2$", "$2\\pi$"])
ax.set_xlabel("position $w$ on the line $E$"); ax.set_ylabel("$|\\mu|$")
fig.tight_layout()
savefig(fig, "fig_equilibria")
setnum(EqMinMod=mods[:, 1].min(), EqMaxMod=mods[:, 3].max(), EqR=r)

# ---------------- memristor ablation: k = 0 against the default k
fig = plt.figure(figsize=(W2, 2.4))
for j, kk in enumerate([0.0, 3.0, 8.0]):
    P = P0.copy(); P[3] = kk
    o = orbit(P, S0, 40000, 2000)
    ax = fig.add_subplot(1, 3, j + 1, projection="3d")
    ax.scatter(o[:, 0], o[:, 1], o[:, 3], s=0.05, c=o[:, 3], cmap="viridis", lw=0, rasterized=True)
    ax.set_xlabel("$x$", labelpad=-6); ax.set_ylabel("$y$", labelpad=-6); ax.set_zlabel("$w$", labelpad=-7)
    ax.tick_params(labelsize=6, pad=-2); ax.view_init(22, -55)
    ax.set_title(f"({'abc'[j]}) $k={kk:g}$", fontsize=9, pad=-2)
fig.tight_layout(w_pad=0.5)
savefig(fig, "fig_ablation")
print("done")

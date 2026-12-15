# Bifurcation analysis in 3D: every state variable (x, y, z, w) over two parameter planes (a-b and c-k),
# so that all four parameters are covered, at the default point and near the onset of chaos.
import numpy as np
from common import *
from msrm import bif_sweep, lyap_sweep, DEFAULT, X0
from mpl_toolkits.mplot3d import Axes3D  # noqa
from matplotlib.lines import Line2D

P0 = np.array(DEFAULT); S0 = np.array(X0)
names = ["a", "b", "c", "k"]; var = ["x", "y", "z", "w"]; L = "abcdefgh"
planes = [(0, 1), (2, 3)]
TOL = 0.01


def grid(base, p, q, rp, rq, G):
    u = np.linspace(*rp, G); v = np.linspace(*rq, G); U, V = np.meshgrid(u, v)
    P = np.tile(base, (G * G, 1)); P[:, p] = U.ravel(); P[:, q] = V.ravel()
    return U, V, P


def panel(fig, r, i, p, q, X, Y, Zv, **kw):
    ax = fig.add_subplot(2, 4, 4 * r + i + 1, projection="3d")
    ax.scatter(X, Y, Zv, s=0.12, lw=0, depthshade=False, rasterized=True, **kw)
    style3d(ax, f"${names[p]}$", f"${names[q]}$", f"${var[i]}$")
    ax.set_zlim((0, 2 * np.pi) if i == 3 else (-1, 1)); ax.view_init(22, -55)
    ax.set_title(f"({L[4 * r + i]}) ${var[i]}$ over the ${names[p]}$–${names[q]}$ plane", fontsize=7.5, pad=-4)


# ---------------- Fig. bif: default point, gains in [0, 30], k in [0, 10]
RANGE = {"a": (0, 30), "b": (0, 30), "c": (0, 30), "k": (0, 10)}
G, KEEP = 90, 10
fig = plt.figure(figsize=(W2, 4.3))
for r, (p, q) in enumerate(planes):
    U, V, P = grid(P0, p, q, RANGE[names[p]], RANGE[names[q]], G)
    B = bif_sweep(P, S0, KEEP, 1500)
    X = np.repeat(U.ravel(), KEEP); Y = np.repeat(V.ravel(), KEEP)
    for i in range(4):
        Zv = B[:, :, i].ravel()
        panel(fig, r, i, p, q, X, Y, Zv, c=Zv, cmap="viridis" if i < 3 else "plasma", alpha=1.0)
fig.subplots_adjust(left=0.0, right=0.98, bottom=0.03, top=0.95, wspace=0.12, hspace=0.18)
savefig(fig, "fig_bif")
print("done")

# ---------------- Fig. bif_zoom: onset of chaos from the low-gain point (2, 2.2, 2.4, 1), coloured by number of positive LEs
PB = np.array([2.0, 2.2, 2.4, 1.0]); G, KEEP = 80, 12
cols = np.array(["#555555", "#56B4E9", "#E69F00", "#D55E00"])
fig = plt.figure(figsize=(W2, 4.6))
for r, (p, q) in enumerate(planes):
    U, V, P = grid(PB, p, q, (0, 4), (0, 4), G)
    B = bif_sweep(P, S0, KEEP, 3000)
    npos = (lyap_sweep(P, S0, 3000, 500) > TOL).sum(1)
    print("plane", names[p], names[q], "share 0/1/2/3 PLE:", [round(100 * (npos == m).mean(), 1) for m in range(4)])
    npos = np.repeat(npos, KEEP)
    X = np.repeat(U.ravel(), KEEP); Y = np.repeat(V.ravel(), KEEP)
    for i in range(4):
        panel(fig, r, i, p, q, X, Y, B[:, :, i].ravel(), c=cols[npos], alpha=0.9)
fig.legend([Line2D([], [], marker="s", ls="", color=c, ms=5) for c in cols],
           ["periodic or quasi-periodic (0 PLE)", "chaotic (1 PLE)", "hyperchaotic (2 PLEs)", "hyperchaotic (3 PLEs)"],
           loc="upper center", ncol=4, frameon=False, fontsize=7.5)
fig.subplots_adjust(left=0.0, right=0.98, bottom=0.03, top=0.90, wspace=0.12, hspace=0.18)
savefig(fig, "fig_bif_zoom")
print("zoom done")

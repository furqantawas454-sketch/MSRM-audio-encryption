# Lyapunov exponents: all four exponents against each parameter (3D ribbons), 3D surfaces of lambda_z
# on six parameter planes, the whole key domain, dependence on the initial state, and ablation.
import numpy as np
from common import *
from msrm import lyap, lyap_sweep, DEFAULT, X0

P0 = np.array(DEFAULT); S0 = np.array(X0)
names = ["a", "b", "c", "k"]
TOL = 0.01   # an exponent counts as positive above this numerical tolerance
lab = ["$\\lambda_x$", "$\\lambda_y$", "$\\lambda_z$", "$\\lambda_w$"]
RANGE = {"a": (0, 30), "b": (0, 30), "c": (0, 30), "k": (0, 10)}

le0 = np.sort(lyap(P0, S0, 100000, 2000))[::-1]
setnum(LEx=le0[0], LEy=le0[1], LEz=le0[2], LEw=le0[3], LEsum=le0.sum())
print("default LE", le0)

# ---------------- 3D ribbons: the four exponents against each parameter (one panel per parameter)
from mpl_toolkits.mplot3d import Axes3D  # noqa
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
NP = 400
fig = plt.figure(figsize=(W2, 5.2))
onset = {}
for j, pn in enumerate(names):
    v = np.linspace(*RANGE[pn], NP)
    P = np.tile(P0, (NP, 1)); P[:, j] = v
    LE = np.sort(lyap_sweep(P, S0, 4000, 500), axis=1)[:, ::-1]
    npos = (LE > TOL).sum(1)
    onset[pn] = v[np.argmax(npos == 3)] if (npos == 3).any() else np.nan
    ax = fig.add_subplot(2, 2, j + 1, projection="3d")
    for i in range(4):
        c = [C1, C2, C3, C4][i]; yy = 3 - i            # lambda_x at the back, lambda_w in front
        verts = [list(zip(v, np.full(NP, yy), LE[:, i])) + [(v[-1], yy, 0), (v[0], yy, 0)]]
        ax.add_collection3d(Poly3DCollection(verts, facecolor=c, alpha=0.45, edgecolor="none"))
        ax.plot(v, np.full(NP, yy), LE[:, i], color=c, lw=0.9)
    ax.set_xlim(*RANGE[pn]); ax.set_ylim(-0.3, 3.3); ax.set_zlim(min(-0.5, LE.min()), LE.max() * 1.05)
    ax.set_yticks(range(4)); ax.set_yticklabels(lab[::-1])
    style3d(ax, f"${pn}$", "", "exponent", fs=9); ax.tick_params(axis="y", labelsize=7, pad=-2)
    ax.view_init(18, -70)
    ax.set_title(f"({'abcd'[j]}) exponents against ${pn}$", fontsize=8.5, pad=-2)
fig.subplots_adjust(left=0.0, right=1.0, bottom=0.02, top=0.96, wspace=0.05, hspace=0.12)
savefig(fig, "fig_le")
setnum(**{f"Onset{p.upper()}": onset[p] for p in names})
print("onset of three positive LEs", onset)

# ---------------- 3D surfaces of the third exponent lambda_z on six parameter planes (gains up to the top of the key domain)
import os, matplotlib as mpl
CM9 = os.environ.get("CM9", "cividis")
planes = [(0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3)]
PR = {"a": (2, 100), "b": (2, 100), "c": (2, 100), "k": (0, 10)}
KD = {"a": (10, 100), "b": (10, 100), "c": (10, 100), "k": (0.5, 10)}
G = 110; VMIN, VMAX = 0.3, 2.8
fig = plt.figure(figsize=(W2, 5.0))
share = []
for n_, (p, q) in enumerate(planes):
    u = np.linspace(*PR[names[p]], G); v = np.linspace(*PR[names[q]], G)
    U, V = np.meshgrid(u, v)
    P = np.tile(P0, (G * G, 1)); P[:, p] = U.ravel(); P[:, q] = V.ravel()
    LE = np.sort(lyap_sweep(P, S0, 2000, 300), axis=1)[:, ::-1]
    share.append(100 * ((LE > TOL).sum(1) == 3).mean())
    lz = np.maximum(-1, LE[:, 2]).reshape(G, G)
    ax = fig.add_subplot(2, 3, n_ + 1, projection="3d")
    ax.plot_surface(U, V, lz, cmap=CM9, vmin=VMIN, vmax=VMAX, rstride=1, cstride=1, lw=0, antialiased=False, rasterized=True)
    ax.contourf(U, V, lz, levels=np.linspace(-1, 3, 17), zdir="z", offset=-1, cmap=CM9, vmin=VMIN, vmax=VMAX)
    x0, x1 = KD[names[p]]; y0, y1 = KD[names[q]]
    ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], -1, color="k", ls="--", lw=0.9, zorder=10)
    ax.set_zlim(-1, 3); style3d(ax, f"${names[p]}$", f"${names[q]}$", "$\\lambda_z$"); ax.view_init(28, -130)
    ax.set_title(f"({'abcdef'[n_]}) ${names[p]}$–${names[q]}$ plane", fontsize=8, pad=-2)
fig.subplots_adjust(left=0.0, right=0.92, bottom=0.03, top=0.95, wspace=0.05, hspace=0.12)
cb = fig.colorbar(mpl.cm.ScalarMappable(mpl.colors.Normalize(VMIN, VMAX), CM9), cax=fig.add_axes([0.935, 0.25, 0.013, 0.5]))
cb.set_label("$\\lambda_z$"); cb.ax.tick_params(labelsize=7)
savefig(fig, "fig_le2d")
setnum(PlaneShareMin=min(share), PlaneShareMax=max(share))
print("share of 3 positive per plane", share)

# ---------------- the key domain a, b, c in [10, 100], k in [0.5, 10], and the low-gain bands below it
rng = np.random.default_rng(7)
S1 = np.array([-0.7, 0.45, 0.05, 4.0])            # a second initial state, to catch coexisting attractors


def band(lo, hi, N, low_bias=True):
    P = np.column_stack([rng.uniform(lo, hi, N), rng.uniform(lo, hi, N), rng.uniform(lo, hi, N), rng.uniform(0.5, 10, N)])
    if low_bias:                                   # half of the points near the lower edge, where windows are likeliest
        P[:N // 2, :3] = rng.uniform(lo, min(hi, lo + 6), (N // 2, 3))
    out = []
    for s in (S0, S1):
        out.append(np.sort(lyap_sweep(P, s, 2000, 300), axis=1)[:, ::-1])
    return P, out


rows_b = []
for lo, hi, N in [(3, 6, 20000), (6, 8, 20000), (8, 10, 20000), (10, 100, 60000)]:
    P, out = band(lo, hi, N)
    b0, b1 = [(LE > TOL).sum(1) < 3 for LE in out]
    bad = np.concatenate([b0, b1])                 # counted per run (two runs per parameter point)
    mixed = int((b0 ^ b1).sum())                   # regular from one initial state, chaotic from the other
    rows_b.append([f"$[{lo},{hi}]$", f"{2 * N:,}", f"{bad.sum():,}", f"{100 * bad.mean():.3f}", f"{mixed:,}", f"{min(LE[:, 2].min() for LE in out):.3f}"])
    if lo == 10:
        LEdom = np.vstack(out); setnum(DomainN=2 * N, DomainBad=int(bad.sum()), DomainMinLz=LEdom[:, 2].min())
    print(rows_b[-1])
write_table("t_bands", "Points without three positive Lyapunov exponents for several ranges of the ring gains.", "tab:bands",
            ["$a,b,c$ range", "Runs", "Runs with fewer than 3 PLEs", "Share (\\%)", "Mixed points", "Min.\\ $\\lambda_z$"], rows_b,
            note="$k\\in[0.5,10]$; each parameter point is run from two initial states, half of the points lie in the lowest 6 units of the range, 2,000 iterations. Mixed points: parameter points that are regular from one initial state and hyperchaotic from the other. The key domain is $a,b,c\\in[10,100]$ (last row).")
rows = []
corner = np.sort(lyap(np.array([10.0, 10.0, 10.0, 0.5]), S0, 50000, 2000))[::-1]
corner2 = np.sort(lyap(np.array([10.0, 10.0, 10.0, 10.0]), S0, 50000, 2000))[::-1]
for i in range(4):
    rows.append([lab[i], f"{LEdom[:, i].min():.4f}", f"{LEdom[:, i].mean():.4f}", f"{LEdom[:, i].max():.4f}", f"{corner[i]:.4f}", f"{corner2[i]:.4f}"])
write_table("t_domain", "Lyapunov exponents over the key domain of the 4D-MSRM.", "tab:domain",
            ["Exponent", "Min.", "Mean", "Max.", "$(10,10,10,0.5)$", "$(10,10,10,10)$"], rows,
            note="Key domain $a,b,c\\in[10,100]$, $k\\in[0.5,10]$: the 120,000 runs of the last row of Table~\\ref{tab:bands}. The last two columns are the two corners with the smallest ring gains (50,000 iterations).")

# ---------------- dependence on the initial state: w0 and x0
NW = 160
fig, axs = plt.subplots(1, 2, figsize=(W2, 2.1), sharey=True)
for j, (idx, rngv, xl) in enumerate([(3, (0, 2 * np.pi), "$w_0$"), (0, (-1, 1), "$x_0$")]):
    v = np.linspace(*rngv, NW); out = []
    for vv in v:
        s = S0.copy(); s[idx] = vv
        out.append(np.sort(lyap(P0, s, 4000, 500))[::-1])
    out = np.array(out)
    for i in range(4):
        axs[j].plot(v, out[:, i], color=[C1, C2, C3, C4][i], lw=0.8, label=lab[i])
    axs[j].axhline(0, color="0.4", lw=0.5, ls="--"); axs[j].set_xlabel(xl)
    axs[j].set_title(f"({'ab'[j]}) exponents against {xl}", fontsize=9)
    setnum(**{f"InitSpread{'WX'[j]}": float((out[:, :3].max(0) - out[:, :3].min(0)).max())})
axs[0].set_ylabel("Lyapunov exponent"); axs[0].legend(frameon=False, fontsize=7, ncol=4, loc="center")
fig.tight_layout(w_pad=0.6)
savefig(fig, "fig_le_init")

# ---------------- memristor ablation table: k = 0 and growing k
rows = []
for kk in [0, 0.5, 1, 2, 3, 5, 8]:
    P = P0.copy(); P[3] = kk
    l = np.sort(lyap(P, S0, 50000, 2000))[::-1]
    rows.append([f"{kk:g}"] + [f"{t:.4f}" for t in l] + [f"{l[0] - l[2]:.4f}"])
    if kk == 0:
        setnum(KzeroX=l[0], KzeroZ=l[2])
write_table("t_ablation", "Lyapunov exponents of the 4D-MSRM for several memristor strengths $k$.", "tab:ablation",
            ["$k$", "$\\lambda_x$", "$\\lambda_y$", "$\\lambda_z$", "$\\lambda_w$", "$\\lambda_x-\\lambda_z$"], rows,
            note=f"$a={P0[0]:g}$, $b={P0[1]:g}$, $c={P0[2]:g}$, 50,000 iterations. $k=0$ removes the memristor; the last column is the spread of the three positive exponents.")
print("done")

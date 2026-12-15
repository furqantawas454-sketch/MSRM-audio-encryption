# Explanatory figures for the Preliminaries: one integer lifting step and a lifting butterfly network on 8 values.
import numpy as np
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
from common import *


def arrow(ax, p, q, col="k", lw=0.8, style="-|>", ms=7):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=col, lw=lw, shrinkA=0, shrinkB=0))


def box(ax, x, y, txt, w=0.9, h=0.5, fc="#E8F1FA", ec=C1):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02", fc=fc, ec=ec, lw=0.9))
    ax.text(x, y, txt, ha="center", va="center", fontsize=9)


def node(ax, x, y, txt):
    ax.add_patch(Circle((x, y), 0.17, fc="white", ec="k", lw=0.8))
    ax.text(x, y - 0.01, txt, ha="center", va="center", fontsize=11, fontfamily="DejaVu Sans")


fig = plt.figure(figsize=(W2, 2.8))
# ---------------- (a) one lifting step pair
ax = fig.add_axes([0.0, 0.0, 0.46, 0.92]); ax.set_xlim(0, 7.6); ax.set_ylim(0, 3.2); ax.set_aspect("equal"); ax.axis("off")
ax.set_title("(a) one lifting butterfly", fontsize=9)
yu, yv = 2.5, 0.7
ax.text(0.15, yu, "$u$", fontsize=11, va="center"); ax.text(0.15, yv, "$v$", fontsize=11, va="center")
ax.plot([0.4, 5.6], [yu, yu], color="k", lw=0.8); ax.plot([0.4, 5.6], [yv, yv], color="k", lw=0.8)
node(ax, 2.0, yv, "−"); box(ax, 1.2, 1.6, "$P_1$")
arrow(ax, (1.2, yu), (1.2, 1.85)); arrow(ax, (1.2, 1.35), (1.83, yv + 0.1))
node(ax, 4.0, yu, "+"); box(ax, 3.2, 1.6, "$P_2$")
arrow(ax, (3.2, yv), (3.2, 1.35)); arrow(ax, (3.2, 1.85), (3.83, yu - 0.1))
arrow(ax, (5.3, yu), (5.6, yu)); arrow(ax, (5.3, yv), (5.6, yv))
ax.text(5.75, yu, "$s=u+P_2(d)$", fontsize=9, va="center"); ax.text(5.75, yv, "$d=v-P_1(u)$", fontsize=9, va="center")
ax.text(3.0, 0.15, "all arithmetic modulo $2^{16}$", fontsize=7.5, ha="center", color="0.3")

# ---------------- (b) butterfly network on L = 8 values, 3 stages
ax = fig.add_axes([0.5, 0.0, 0.5, 0.92]); ax.set_xlim(-0.6, 3.6); ax.set_ylim(-1.4, 7.6); ax.axis("off")
ax.set_title("(b) lifting butterfly network, $L=8$", fontsize=9)
cols = [C1, C2, C3]
for i in range(8):
    ax.plot([0, 3], [7 - i, 7 - i], color="0.75", lw=0.6)
    ax.text(-0.15, 7 - i, f"$x_{i}$", ha="right", va="center", fontsize=8)
    ax.text(3.15, 7 - i, f"$y_{i}$", ha="left", va="center", fontsize=8)
for l in range(3):
    xs = 0.5 + l
    for i in range(8):
        if (i >> l) & 1 == 0:
            j = i + (1 << l); off = 0.12 * ((i % (1 << l)) - 0.5 * ((1 << l) - 1)) if l else 0
            ax.plot([xs + off, xs + off], [7 - i, 7 - j], color=cols[l], lw=1.1)
            ax.plot(xs + off, 7 - i, "o", color=cols[l], ms=3); ax.plot(xs + off, 7 - j, "o", color=cols[l], ms=3)
    ax.text(xs, -0.85, f"stage {l + 1}\n$h={1 << l}$", ha="center", va="center", fontsize=7.5, color=cols[l])
savefig(fig, "fig_lifting")
print("done")

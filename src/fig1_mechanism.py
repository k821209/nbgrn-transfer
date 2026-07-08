"""Figure 1 (explicit mechanism), cleanly aligned on two horizontal lanes.
Row 1: train GRN-FM by masked-expression reconstruction -> explicit weight tensor W (= the network).
Row 2: read a target's regulators from W's column -> transfer to tobacco via orthologs -> score the
       selected regulators with a tobacco ridge that predicts held-out-STUDY expression (no gold)."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import numpy as np
rng = np.random.RandomState(3)

OUT = "/home/k821209/works/dokfoumo/data/fig1_mechanism.png"
plt.rcParams.update({"font.size": 9.5})
fig, ax = plt.subplots(figsize=(13.2, 7.4)); ax.set_xlim(0, 13.2); ax.set_ylim(0, 7.4); ax.axis("off")
Y1, Y2 = 5.55, 2.05          # lane centres
BH = 1.02                     # uniform box height


def box(xc, yc, w, text, fc, ec="#333", fs=8.6, bold=False, h=BH):
    ax.add_patch(FancyBboxPatch((xc-w/2, yc-h/2), w, h, boxstyle="round,pad=0.03,rounding_size=0.1",
                                lw=1.1, edgecolor=ec, facecolor=fc))
    ax.text(xc, yc, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")


def harrow(x1, x2, yc, c="#333", lw=1.9, label=None, lc=None):
    ax.add_patch(FancyArrowPatch((x1, yc), (x2, yc), arrowstyle="-|>", mutation_scale=15,
                                 lw=lw, color=c, shrinkA=1, shrinkB=1))
    if label: ax.text((x1+x2)/2, yc+0.62, label, ha="center", fontsize=8.2, color=lc or c, fontweight="bold")


def gridc(xleft, yc, cell, mat, hl_col=None, masked=None, cmap="Greys", hl="#c0392b"):
    nr, nc = mat.shape; top = yc + nr*cell/2; cm = plt.get_cmap(cmap)
    for i in range(nr):
        for j in range(nc):
            ax.add_patch(Rectangle((xleft+j*cell, top-(i+1)*cell), cell, cell,
                                    facecolor=cm(mat[i, j]), edgecolor="#bbb", lw=0.4))
            if masked is not None and masked[i, j]:
                ax.add_patch(Rectangle((xleft+j*cell, top-(i+1)*cell), cell, cell, facecolor="none",
                                        edgecolor="#e67e22", lw=1.7, hatch="///"))
    if hl_col is not None:
        ax.add_patch(Rectangle((xleft+hl_col*cell, top-nr*cell), cell, nr*cell, facecolor="none",
                                edgecolor=hl, lw=2.3))
    return xleft + nc*cell      # right edge


# ================= ROW 1 =================
ax.text(0.25, 7.05, "1   Train the GRN-FM in a data-rich source species (self-supervised)",
        fontsize=11.5, fontweight="bold", color="#1a237e")
E = rng.rand(6, 7)*0.8+0.12; mask = np.zeros_like(E, bool); mask[1, 3] = mask[4, 5] = mask[2, 1] = True
r = gridc(0.45, Y1, 0.26, E, masked=mask, cmap="Greys")
ax.text(0.45+7*0.26/2, Y1+6*0.26/2+0.18, "expression atlas", ha="center", fontsize=8.4)
ax.text(0.45+7*0.26/2, Y1-6*0.26/2-0.2, "genes × samples\n(mask 25%)", ha="center", va="top", fontsize=7.8)
harrow(r+0.1, r+0.75, Y1)
box(r+1.62, Y1, 1.6, "TF activities\nA (unmasked TFs)", "#dbeafe", fs=8.2)
harrow(r+2.42, r+3.05, Y1, c="#00838f", label="ψ", lc="#00838f")
box(r+3.72, Y1, 1.3, "ψ(A)\ndose–response", "#b9dee1", fs=8.0)
xw = r+4.55
harrow(xw, xw+0.6, Y1, c="#b35900", label="× W", lc="#b35900")
W = rng.rand(5, 6); rw = gridc(xw+0.75, Y1, 0.28, W, cmap="RdBu")
ax.text(xw+0.75+6*0.28/2, Y1+5*0.28/2+0.18, "weight tensor  W  (TF × target)", ha="center", fontsize=8.4,
        color="#b35900", fontweight="bold")
ax.text(xw+0.75+6*0.28/2, Y1-5*0.28/2-0.16, "the only reg→target path", ha="center", va="top", fontsize=7.6, style="italic")
harrow(rw+0.1, rw+0.7, Y1)
box(rw+1.7, Y1, 2.0, "reconstruct\nmasked genes  x̂\n→ minimize loss", "#eef2ff", fs=8.0)
ax.text(0.45, Y1-1.55, "⇒  the trained tensor  W  IS that species' regulatory network (explicit, signed).",
        fontsize=9.3, color="#b35900", fontweight="bold")

ax.plot([0.25, 12.95], [3.55, 3.55], color="#ddd", lw=1)

# ================= ROW 2 =================
ax.text(0.25, 3.32, "2   Select a target's regulators from W   →   transfer to tobacco   →   score on tobacco's own expression",
        fontsize=11.5, fontweight="bold", color="#1a237e")
W2 = rng.rand(5, 6); r2 = gridc(0.45, Y2, 0.28, W2, hl_col=3, cmap="RdBu")
ax.text(0.45+6*0.28/2, Y2+5*0.28/2+0.18, "one column of W = one target gene g", ha="center", fontsize=8.0)
harrow(r2+0.1, r2+0.75, Y2, c="#c0392b", label="top-|W|", lc="#c0392b")
box(r2+1.75, Y2, 2.0, "regulators of g\n(top-k TFs, signed)\n= EDGE selection", "#fdecea", ec="#c0392b", fs=8.0)
x = r2+2.75
harrow(x, x+0.65, Y2, c="#546e7a", label="ortholog", lc="#546e7a")
box(x+1.35, Y2, 1.4, "ortholog\nbridge (RBH)", "#eceff1", ec="#546e7a", fs=8.0, bold=True)
x2 = x+2.05
harrow(x2, x2+0.65, Y2, c="#2e7d32", label="zero-shot", lc="#2e7d32")
box(x2+1.7, Y2, 2.0, "tobacco g's\nregulators\n(tobacco TFs)", "#e2f0e3", ec="#2e7d32", fs=8.0)
x3 = x2+2.7
harrow(x3, x3+0.65, Y2, c="#2e7d32")
box(x3+2.35, Y2, 3.4, "SCORE (no gold needed):\ntobacco ridge  ŷ = Σβ·(regulator expression),\nβ fit on train studies → predict g in a\nHELD-OUT study → Pearson r  vs floor / null",
    "#f5f9f5", ec="#2e7d32", fs=7.9, h=1.5)

ax.text(0.45, 0.55, "Note: the source FM only CHOOSES the regulators (the edges); the ridge weights β are re-learned in tobacco — "
        "so transfer, within-species, null and floor are all compared through the identical tobacco readout.",
        fontsize=8.3, color="#555", va="center",
        bbox=dict(boxstyle="round,pad=0.35", fc="#fffef0", ec="#ccc"))

fig.savefig(OUT, dpi=200, bbox_inches="tight")
print("wrote", OUT)

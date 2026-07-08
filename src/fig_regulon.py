"""Example transferred regulon with prediction-success edges highlighted.
The zero-shot Arabidopsis->tobacco regulon of one TF (AT3G23130 / SUPERMAN); edges that are
INDEPENDENTLY confirmed by tobacco's own within-species network are drawn as solid green
(success), transfer-only edges as faint grey dashed. Targets labeled by Arabidopsis ortholog."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd

d = pd.read_csv("/home/k821209/works/dokfoumo/data/regulon_example.tsv", sep="\t")
meta = open("/home/k821209/works/dokfoumo/data/regulon_example.meta").read().split("\t")
TF_at, GO = meta[1], meta[2]
conf = d[d.confirmed == 1].reset_index(drop=True)
other = d[d.confirmed == 0].reset_index(drop=True)

fig, ax = plt.subplots(figsize=(8.2, 7.6)); ax.set_aspect("equal"); ax.axis("off")
ax.set_xlim(-1.7, 1.7); ax.set_ylim(-1.55, 1.7)

def place(df, a0, a1, R=1.0):
    ang = np.linspace(np.radians(a0), np.radians(a1), len(df))
    return R*np.cos(ang), R*np.sin(ang)

# confirmed on the top arc, transfer-only on the bottom arc
cx, cy = place(conf, 8, 172)
ox, oy = place(other, 188, 352)

# edges
for x, y in zip(ox, oy):
    ax.plot([0, x], [0, y], color="#cfcfcf", lw=0.7, ls=(0, (3, 3)), zorder=1)
for x, y in zip(cx, cy):
    ax.plot([0, x], [0, y], color="#1a9850", lw=1.9, zorder=2)

# nodes
ax.scatter(ox, oy, s=60, c="#e0e0e0", edgecolors="#999", linewidths=0.8, zorder=3)
sh = conf.go_shared.values.astype(bool)
ax.scatter(cx[~sh], cy[~sh], s=130, c="#66bd63", edgecolors="#145a32", linewidths=1.0, zorder=4)
ax.scatter(cx[sh], cy[sh], s=175, c="#f5b700", edgecolors="#145a32", linewidths=1.3, zorder=5)  # share GO

# hub
ax.scatter([0], [0], s=1700, c="#2c3e50", edgecolors="black", linewidths=1.4, zorder=6)
ax.text(0, 0, f"TF\n{TF_at}\n(SUP)", ha="center", va="center", color="white", fontsize=9.5, fontweight="bold", zorder=7)

# labels for confirmed targets (At ortholog)
for x, y, lab in zip(cx, cy, conf.target_at):
    ha = "left" if x >= 0 else "right"
    ax.text(x*1.13, y*1.13, lab, ha=ha, va="center", fontsize=7.6, color="#145a32")

ax.set_title(f"Example transferred regulon (AT3G23130 / SUPERMAN):\nzero-shot Arabidopsis→tobacco edges confirmed by tobacco's own network",
             fontsize=11.5, fontweight="bold")
# legend
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
leg = [Line2D([0],[0], color="#1a9850", lw=2, label="confirmed edge (in both transferred & within-species)"),
       Line2D([0],[0], color="#cfcfcf", lw=1.2, ls="--", label="transfer-only edge (not confirmed)"),
       Patch(facecolor="#f5b700", edgecolor="#145a32", label=f"confirmed target sharing {GO} (DNA binding)"),
       Patch(facecolor="#66bd63", edgecolor="#145a32", label="confirmed target"),
       Patch(facecolor="#e0e0e0", edgecolor="#999", label="transfer-only target")]
ax.legend(handles=leg, loc="lower center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8, frameon=False)
ax.text(0, -1.33, f"{len(conf)} of {len(d)} zero-shot transferred edges independently confirmed within-species",
        ha="center", fontsize=9.5, fontweight="bold", color="#145a32")

fig.savefig("/home/k821209/works/dokfoumo/data/fig_regulon.png", dpi=200, bbox_inches="tight")
print("wrote fig_regulon.png")

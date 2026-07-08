"""Cross-species GRN transfer results figure (tobacco target), redesigned for readability.
(A) per-source-crop transfer accuracy: leave-study-out r for each source species, shown between the
within-species ceiling and the random/orthology-null floor, with % of the achievable gap recovered.
(B) data-efficiency curve of within-species inference with the zero-shot transfer levels overlaid.
"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "/home/k821209/works/dokfoumo/data/fig_transfer_results.png"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

CEIL = 0.842      # within-species FM (upper bound)
FLOOR = 0.603     # orthology-null ≈ random-TF floor

fig, (axA, axB) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.05, 1]})

# ---- Panel A: per-source-crop transfer accuracy ----
crops  = ["Arabidopsis\n→ tobacco", "Soybean\n→ tobacco", "Arabidopsis + Soybean\n(combined)",
          "Arabidopsis\nsequence-based\n(no ortholog)"]
vals   = [0.750, 0.722, 0.755, 0.722]
colors = ["#1a9850", "#a6d96a", "#4d9221", "#6a3d9a"]
x = np.arange(len(crops))
# shaded achievable band between floor and ceiling
axA.axhspan(FLOOR, CEIL, color="#f0f0f0", zorder=0)
axA.axhline(CEIL, ls="--", c="#2c3e50", lw=1.6)
axA.axhline(FLOOR, ls="--", c="#999999", lw=1.6)
axA.text(3.55, CEIL, "  within-species\n  ceiling (0.842)", va="center", ha="left", fontsize=8.0, color="#2c3e50")
axA.text(3.55, FLOOR, "  null / random\n  floor (0.60)", va="center", ha="left", fontsize=8.0, color="#777")
axA.bar(x, vals, color=colors, edgecolor="black", linewidth=0.7, width=0.6, zorder=3)
for xi, v in zip(x, vals):
    pct = 100 * (v - FLOOR) / (CEIL - FLOOR)
    axA.text(xi, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    axA.text(xi, (v + FLOOR) / 2, f"{pct:.0f}% of\ngap\nrecovered", ha="center", va="center",
             fontsize=8, color="white", fontweight="bold")
axA.set_xticks(x); axA.set_xticklabels(crops, fontsize=9)
axA.set_ylabel("tobacco leave-study-out prediction (median r)")
axA.set_ylim(0.5, 0.90); axA.set_xlim(-0.6, 5.0)
axA.set_title("A  Per-source-crop transfer accuracy to tobacco", loc="left", fontweight="bold", fontsize=11.5)

# ---- Panel B: data-efficiency curve (3 seeds: mean + [min,max] band) ----
N = np.array([3, 6, 12, 25, 50, 100, 153])
S = np.array([[0.458, 0.484, 0.411, 0.422, 0.559, 0.733, 0.671],
              [0.369, 0.500, 0.315, 0.480, 0.606, 0.583, 0.724],
              [0.551, 0.227, 0.508, 0.609, 0.720, 0.736, 0.732]])
mean = S.mean(0); lo = S.min(0); hi = S.max(0)
axB.fill_between(N, lo, hi, color="#2c3e50", alpha=0.15, lw=0)
axB.plot(N, mean, "-o", color="#2c3e50", lw=2, ms=6, label="within-species model\n(mean of 3 study draws)")
axB.axhline(0.750, ls="--", c="#1a9850", lw=1.8, label="Arabidopsis → tobacco (zero-shot)")
axB.axhline(0.722, ls="--", c="#a6d96a", lw=1.8, label="Soybean → tobacco (zero-shot)")
axB.set_xscale("log"); axB.set_xticks(N); axB.set_xticklabels([str(n) for n in N])
axB.set_xlabel("number of tobacco training studies")
axB.set_ylabel("tobacco leave-study-out prediction (median r)")
axB.set_ylim(0.33, 0.82)
axB.set_title("B  Zero-shot transfer ≈ 100+ tobacco studies of data", loc="left", fontweight="bold", fontsize=11.5)
axB.legend(fontsize=8.0, loc="lower right", frameon=False)

fig.tight_layout()
fig.savefig(OUT, dpi=200, bbox_inches="tight")
print("wrote", OUT)

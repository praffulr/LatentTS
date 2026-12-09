"""Critical review (not on a slide yet): is the gain larger where the baseline is weak?

Source: paper Tab. 1, MSE averaged over the 4 horizons; one point per dataset x backbone (36 points).
x = how far the Original is above the best Original on that dataset (%); y = MSE reduction with LatentTSF (%).
Prints Spearman's rho over the 36 points.
Output: figures/generated/review_1_gain_vs_baseline_weakness.pdf
"""
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from _paper_tables import TAB1_AVG_MSE
from _style import BACKBONES, DATASETS, INK, LATENT, SIDE_H, SIDE_W, reduction, save

LABELLED = {("Traffic", "TimeXer"): (-8, 8), ("Electricity", "PatchTST"): (-8, 6)}   # point: text offset (pt)


def main() -> None:
    xs, ys, points = [], [], []
    for d in DATASETS:
        best = min(TAB1_AVG_MSE[d][b][0] for b in BACKBONES)
        for b in BACKBONES:
            original, latent = TAB1_AVG_MSE[d][b]
            xs.append(100 * (original - best) / best)
            ys.append(reduction(original, latent))
            points.append((d, b))
    rho, p = spearmanr(xs, ys)
    print(f"   Spearman rho = {rho:.3f}, p = {p:.2g}")

    fig, ax = plt.subplots(figsize=(SIDE_W, SIDE_H))
    ax.scatter(xs, ys, s=28, color=LATENT, edgecolor="white", lw=0.5, zorder=3)
    for (d, b), x, y in zip(points, xs, ys):
        if (d, b) in LABELLED:
            ax.annotate(f"{b} / {d}", (x, y), xytext=LABELLED[(d, b)], textcoords="offset points", ha="right",
                        fontsize=8.5, color=INK)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set(xlabel="Baseline MSE above best baseline (%)", ylabel="MSE reduction (%)")
    save(fig)


if __name__ == "__main__":
    main()

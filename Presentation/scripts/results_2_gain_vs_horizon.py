"""Slide "The gain grows with the horizon on only one benchmark" (sections/04_results.tex).

Source: paper Tab. 7, MSE per horizon T = 96, 192, 336, 720.
Value:  MSE reduction (%) = (Original - w/ LatentTSF) / Original, per dataset x backbone x horizon.
Panel:  one dataset. At each horizon there are 6 values (one per backbone):
        line = their median, band = their interquartile range (25th-75th percentile).
Shared y-axis (-2 to 32 %), so the panels compare directly.
Output: figures/generated/results_2_gain_vs_horizon.pdf
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from _paper_tables import TAB7_MSE
from _style import BACKBONES, CM, DATASETS, FULL_W, HORIZONS, INK, LATENT, ds_label, legend_above, reduction, save


def main() -> None:
    fig, axes = plt.subplots(2, 3, figsize=(FULL_W, 4.75 * CM), sharex=True, sharey=True)
    for ax, d in zip(axes.flat, DATASETS):
        R = np.array([[reduction(*TAB7_MSE[d][b][h]) for h in range(len(HORIZONS))] for b in BACKBONES])
        q1, med, q3 = np.percentile(R, [25, 50, 75], axis=0)
        ax.fill_between(HORIZONS, q1, q3, color=LATENT, alpha=0.22, lw=0)
        ax.plot(HORIZONS, med, "-", marker="o", ms=3.5, lw=2, color=LATENT)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_title(ds_label(d), pad=3)
        ax.set_xscale("log", base=2)
        ax.set_xticks(HORIZONS, [str(h) for h in HORIZONS])
        ax.minorticks_off()
        ax.set_ylim(-2, 32)
        ax.set_yticks([0, 10, 20, 30])
    axes[1, 1].set_xlabel("forecast horizon T")
    handles = [mpl.lines.Line2D([], [], color=LATENT, lw=2, marker="o", ms=3.5),
               mpl.patches.Patch(color=LATENT, alpha=0.22)]
    fig.tight_layout(h_pad=0.4, w_pad=0.8, rect=(0.03, 0, 1, 1))
    fig.supylabel("MSE reduction (%)", fontsize=9, x=0.01)
    legend_above(fig, handles, ["median over 6 backbones", "middle 50 % of backbones"])
    save(fig)


if __name__ == "__main__":
    main()

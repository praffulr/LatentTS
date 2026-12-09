"""Slide "LatentTSF lowers the average MSE in 35 of 36 settings" (sections/04_results.tex).

Source: paper Tab. 1, MSE averaged over T = 96, 192, 336, 720 (lookback L = 720).
Cell:   MSE reduction (%) = (Original - w/ LatentTSF) / Original, per dataset x backbone (> 0 = LatentTSF better);
        the same measure as results_2 and results_3.
Rows sorted by channel count; white line separates the 7-channel ETT datasets from Electricity / Traffic.
Colour: viridis (yellow = largest reduction = best), as the paper's Fig. 4. Only the bottom-right cell is
printed, as a reading anchor. Cells with no reduction (MSE not lower with LatentTSF: only DLinear / Traffic)
are left white and show their value.
Output: figures/generated/results_1_avg_mse_heatmap.pdf
"""
import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np

from _paper_tables import TAB1_AVG_MSE
from _style import BACKBONES, DATASETS, FULL_H, FULL_W, INK, ds_label, reduction, save


def main() -> None:
    red = np.array([[reduction(*TAB1_AVG_MSE[d][b]) for b in BACKBONES] for d in DATASETS])
    print(f"   settings with MSE reduction > 0: {(red > 0).sum()} / {red.size}")

    fig, ax = plt.subplots(figsize=(FULL_W, FULL_H))
    cmap = mpl.colormaps["viridis"].copy()
    cmap.set_bad("white")                                          # cells with no reduction stay white
    im = ax.imshow(np.ma.masked_where(red <= 0, red), cmap=cmap, norm=mpl.colors.Normalize(-5, 50), aspect="auto")
    ax.set_xticks(range(len(BACKBONES)), BACKBONES)
    ax.set_yticks(range(len(DATASETS)), [ds_label(d) for d in DATASETS])
    ax.set(xlabel="backbone", ylabel="dataset (channels)")
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.axhline(3.5, color="white", lw=3)
    i, j = red.shape[0] - 1, red.shape[1] - 1                      # reading anchor: bottom-right cell
    ax.text(j, i, f"{red[i, j]:.0f} %", ha="center", va="center", fontsize=10, fontweight="bold", color=INK,
            path_effects=[pe.withStroke(linewidth=2.5, foreground="white")])
    for r, c in zip(*np.nonzero(red <= 0)):                        # value of each white (no-reduction) cell
        ax.text(c, r, f"{red[r, c]:.0f} %".replace("-", "\u2212"), ha="center", va="center", fontsize=10,
                fontweight="bold", color=INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, ticks=[0, 10, 20, 30, 40, 50])
    cb.set_label("MSE reduction (%)")
    cb.outline.set_visible(False)
    save(fig)


if __name__ == "__main__":
    main()

"""Slide "Prediction x alignment loss: a broad optimum" (sections/04_results.tex).

Source: paper Fig. 4 (values read from the heatmap colours, +-0.001, see notes/paper_results_full.md,
section 5): MAE over the grid of loss weights Pred in {0, 5, 10} x Align in {0, 5, 10, 15}.
Rows = datasets (one colour scale per row, as in the paper), columns = backbones.
Colour: reversed viridis (yellow = lowest MAE). Star = best cell as marked in the paper.
White cell = Pred 0, Align 0 (not run).
Output: figures/generated/results_9_pred_align_grid.pdf
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from _sensitivity import BACKBONE_STYLE, DATASETS
from _style import CM, CMAP_BEST_YELLOW, FULL_W, INK, ds_label, save

NAN = float("nan")
MAE = {  # (dataset, backbone): rows Pred 0 / 5 / 10, columns Align 0 / 5 / 10 / 15
    ("ETTh1", "iTransformer"): [[NAN, .463, .463, .463], [.464, .460, .459, .457], [.464, .462, .460, .459]],
    ("ETTh1", "CMoS"): [[NAN, .427, .427, .427], [.420, .420, .421, .422], [.420, .420, .420, .421]],
    ("ETTh1", "DLinear"): [[NAN, .478, .478, .478], [.434, .430, .428, .427], [.434, .431, .430, .428]],
    ("ETTm1", "iTransformer"): [[NAN, .394, .394, .394], [.404, .397, .395, .393], [.404, .400, .397, .396]],
    ("ETTm1", "CMoS"): [[NAN, .378, .378, .378], [.379, .376, .375, .376], [.379, .378, .376, .376]],
    ("ETTm1", "DLinear"): [[NAN, .406, .406, .406], [.379, .375, .375, .374], [.379, .377, .375, .375]],
    ("Electricity", "iTransformer"): [[NAN, .324, .322, .322], [.307, .302, .299, .301], [.307, .304, .302, .300]],
    ("Electricity", "CMoS"): [[NAN, .282, .282, .281], [.284, .284, .284, .284], [.284, .284, .284, .284]],
    ("Electricity", "DLinear"): [[NAN, .555, .555, .555], [.286, .284, .284, .284], [.286, .284, .284, .284]],
}
BEST = {  # (dataset, backbone): (row, column) of the star in the paper's Fig. 4
    ("ETTh1", "iTransformer"): (1, 3), ("ETTh1", "CMoS"): (2, 1), ("ETTh1", "DLinear"): (1, 3),
    ("ETTm1", "iTransformer"): (1, 3), ("ETTm1", "CMoS"): (1, 2), ("ETTm1", "DLinear"): (1, 3),
    ("Electricity", "iTransformer"): (1, 2), ("Electricity", "CMoS"): (0, 3), ("Electricity", "DLinear"): (1, 2),
}


def main() -> None:
    cmap = CMAP_BEST_YELLOW.copy()
    cmap.set_bad("white")
    fig, axes = plt.subplots(3, 3, figsize=(FULL_W, 5.0 * CM), sharex=True, sharey=True)
    for r, d in enumerate(DATASETS):
        row_vals = np.array([MAE[(d, b)] for b in BACKBONE_STYLE])
        norm = mpl.colors.Normalize(np.nanmin(row_vals), np.nanmax(row_vals))
        for c, b in enumerate(BACKBONE_STYLE):
            ax = axes[r, c]
            im = ax.imshow(np.ma.masked_invalid(MAE[(d, b)]), cmap=cmap, norm=norm, aspect="auto")
            i, j = BEST[(d, b)]
            ax.plot(j, i, marker="*", ms=7, color="white", mec=INK, mew=0.6)
            ax.tick_params(length=0, labelsize=7.5)
            ax.spines[:].set_visible(False)
            if r == 0:
                ax.set_title(b, pad=3)
            if c == 0:
                ax.text(-0.42, 0.5, ds_label(d).replace(" (", "\n("), transform=ax.transAxes,
                        ha="right", va="center", fontsize=8.5)
        cb = fig.colorbar(im, ax=axes[r, :].tolist(), fraction=0.03, pad=0.015)
        cb.ax.tick_params(labelsize=7)
        cb.locator = mpl.ticker.MaxNLocator(3)
        cb.update_ticks()
        cb.outline.set_visible(False)
    axes[0, 0].set_xticks(range(4), ["0", "5", "10", "15"])
    axes[0, 0].set_yticks(range(3), ["0", "5", "10"])
    for ax in axes[2]:
        ax.set_xlabel("Align weight", fontsize=8)
    axes[1, 0].set_ylabel("Pred weight", fontsize=8.5)
    save(fig)


if __name__ == "__main__":
    main()

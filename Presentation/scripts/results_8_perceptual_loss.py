"""Slide "Adding an observation-space loss does not help" (sections/04_results.tex).

Source: paper Fig. 3, left column (values decoded from the PDF's vector paths, see
notes/paper_results_full.md, section 4): MAE vs. the weight of L_Perc = ||D(Z_Y_hat) - Y||^2,
3 datasets x 3 backbones. Weight 0 = L_Perc off (the paper's default).
Output: figures/generated/results_8_perceptual_loss.pdf
"""
import matplotlib as mpl
import matplotlib.pyplot as plt

from _style import CM, FULL_W, ds_label, legend_above, save
from _sensitivity import BACKBONE_STYLE, DATASETS

WEIGHTS = [0, 1, 5, 10]
MAE = {  # dataset: backbone: MAE at L_Perc weight 0 / 1 / 5 / 10
    "ETTh1": {"iTransformer": [.421, .441, .430, .441], "CMoS": [.393, .407, .397, .407], "DLinear": [.404, .419, .400, .419]},
    "ETTm1": {"iTransformer": [.363, .384, .370, .384], "CMoS": [.348, .365, .359, .365], "DLinear": [.360, .375, .350, .375]},
    "Electricity": {"iTransformer": [.268, .314, .271, .314], "CMoS": [.255, .295, .258, .295], "DLinear": [.336, .372, .262, .372]},
}


def main() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 4.6 * CM))
    for ax, d in zip(axes, DATASETS):
        for b, (colour, marker, ls) in BACKBONE_STYLE.items():
            ax.plot(WEIGHTS, MAE[d][b], ls, marker=marker, ms=4.5, lw=2, color=colour, label=b)
        ax.set_title(ds_label(d), pad=3)
        ax.set_xticks(WEIGHTS)
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
    axes[0].set_ylabel("MAE")
    axes[1].set_xlabel("weight of $\\mathcal{L}_{Perc}^{\\ast}$ (0 = off, the default)")
    fig.tight_layout(w_pad=1.0)
    legend_above(fig, *axes[0].get_legend_handles_labels(), handlelength=2.2)
    save(fig)


if __name__ == "__main__":
    main()

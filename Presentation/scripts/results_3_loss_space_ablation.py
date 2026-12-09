"""Slide "Ablation: moving to latent space does most of the work" (sections/04_results.tex).

Source: paper Tab. 12, DLinear, MSE averaged over the 4 horizons. Four rows per dataset:
  (a) LatentTSF: latent space, L_Pred + L_Align   (b) latent space, L_Pred only
  (c) observation space, DLinear + L_Align         (d) plain DLinear (reference)
Bar:    MSE reduction (%) of (c), (b), (a) vs. (d), as in results_1 and results_2; positive = lower MSE than plain DLinear.
Output: figures/generated/results_3_loss_space_ablation.pdf
"""
import matplotlib.pyplot as plt
import numpy as np

from _style import FULL_H, FULL_W, INK, LATENT, LATENT_LIGHT, OBS, ds_label, legend_above, reduction, save

TAB12 = {  # dataset: (a, b, c, d)
    "ETTm1": (.3543, .3562, .3548, .3578),
    "ETTm2": (.2582, .2634, .2595, .2661),
    "ETTh1": (.4197, .4222, .4274, .4275),
    "ETTh2": (.4225, .4311, .5063, .5004),
    "Electricity": (.1820, .1830, .1960, .2006),
}
BARS = [  # (row index in TAB12, colour, legend label), left to right
    (2, OBS, "observation space, $\\mathcal{L}_{Align}$"),
    (1, LATENT_LIGHT, "latent space, $\\mathcal{L}_{Pred}$"),
    (0, LATENT, "latent space, $\\mathcal{L}_{Pred} + \\mathcal{L}_{Align}$ (LatentTSF)"),
]


def main() -> None:
    ds = list(TAB12)
    x, w = np.arange(len(ds)), 0.26
    fig, ax = plt.subplots(figsize=(FULL_W, FULL_H))
    for k, (row, colour, label) in enumerate(BARS):
        vals = [reduction(TAB12[d][3], TAB12[d][row]) for d in ds]
        ax.bar(x + (k - 1) * w, vals, w, color=colour, label=label, edgecolor="white", linewidth=0.8)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x, [ds_label(d) for d in ds])
    ax.tick_params(axis="x", length=0)
    ax.set(xlabel="dataset (channels), DLinear backbone", ylabel="MSE reduction vs. DLinear (%)", ylim=(-3, 17))
    legend_above(fig, *ax.get_legend_handles_labels(), handlelength=1.0)
    fig.tight_layout()
    save(fig)


if __name__ == "__main__":
    main()

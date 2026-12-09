"""Slide "Latent states are not a relabelled copy of the observations" (sections/04_results.tex).

Source: paper Tab. 3 (= Tab. 11): effective rank and temporal transition consistency (TTC, mean cosine
similarity of consecutive states) of the raw observations vs. the LatentTSF latent states.
(CKA is only reported for the latents, so it is given in the slide notes, not plotted.)
Output: figures/generated/results_5_latent_structure.pdf
"""
import matplotlib.pyplot as plt
import numpy as np

from _style import CM, LATENT, OBS, ds_label, legend_above, save

DATASETS = ["ETTh1", "Electricity"]
EFFECTIVE_RANK = {"ETTh1": (2.86, 3.36), "Electricity": (7.89, 34.90)}   # (observations, latent states)
TTC = {"ETTh1": (0.913, 0.983), "Electricity": (0.894, 0.967)}


def main() -> None:
    x, w = np.arange(len(DATASETS)), 0.38
    fig, axes = plt.subplots(1, 2, figsize=(15.2 * CM, 4.85 * CM))
    for ax, vals, ylabel, top in [(axes[0], EFFECTIVE_RANK, "effective rank", 40), (axes[1], TTC, "TTC (cosine)", 1.0)]:
        for k, (colour, label) in enumerate([(OBS, "observations"), (LATENT, "latent states")]):
            ax.bar(x + (k - 0.5) * w, [vals[d][k] for d in DATASETS], w, color=colour, label=label,
                   edgecolor="white", linewidth=0.8)
        ax.set_xticks(x, [ds_label(d) for d in DATASETS])
        ax.tick_params(axis="x", length=0)
        ax.set(ylim=(0, top), ylabel=ylabel, xlabel="dataset (channels)")
    fig.tight_layout(w_pad=1.0)
    legend_above(fig, *axes[0].get_legend_handles_labels())
    save(fig)


if __name__ == "__main__":
    main()

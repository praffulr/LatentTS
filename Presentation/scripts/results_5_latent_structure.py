"""Slide "Latent states are not a relabelled copy of the observations" (sections/04_results.tex).

Source: paper Tab. 3 (= Tab. 11):
  CKA between the raw observations and the LatentTSF latent states (one value per dataset; 1 = identity copy),
  effective rank and temporal transition consistency (TTC, mean cosine similarity of consecutive states)
  of the observations vs. the latent states.
Layout: CKA as numbers (no plot) | effective rank | TTC.
Output: figures/generated/results_5_latent_structure.pdf
"""
import matplotlib.pyplot as plt
import numpy as np

from _style import CM, INK, LATENT, OBS, ds_label, save

DATASETS = ["ETTh1", "Electricity"]
CKA = {"ETTh1": 0.015, "Electricity": 0.023}                              # observations vs. latent states
EFFECTIVE_RANK = {"ETTh1": (2.86, 3.36), "Electricity": (7.89, 34.90)}   # (observations, latent states)
TTC = {"ETTh1": (0.913, 0.983), "Electricity": (0.894, 0.967)}


def main() -> None:
    x, w = np.arange(len(DATASETS)), 0.38
    # CKA (numbers only) | effective rank | TTC
    fig, (ax_cka, ax_rank, ax_ttc) = plt.subplots(1, 3, figsize=(15.2 * CM, 4.85 * CM),
                                                  gridspec_kw=dict(width_ratios=[1.0, 1, 1]))

    for ax, vals, ylabel, top in [(ax_rank, EFFECTIVE_RANK, "effective rank", 40), (ax_ttc, TTC, "TTC (cosine)", 1.0)]:
        for k, (colour, label) in enumerate([(OBS, "observations"), (LATENT, "latent states")]):
            ax.bar(x + (k - 0.5) * w, [vals[d][k] for d in DATASETS], w, color=colour, label=label,
                   edgecolor="white", linewidth=0.8)
        ax.set(ylim=(0, top), ylabel=ylabel)
        ax.set_xticks(x, [ds_label(d).replace(" (", "\n(") for d in DATASETS])   # channels on a second line
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.6, len(DATASETS) - 0.4)

    # CKA: one value per dataset (latent states vs. observations), written as numbers
    ax_cka.axis("off")
    ax_cka.text(0.5, 0.86, "CKA with observations", ha="center", va="center", color=INK, fontsize=11, weight="bold")
    for y, d in zip([0.55, 0.25], DATASETS):   # dataset name -> value
        ax_cka.text(0.46, y, ds_label(d), ha="right", va="center", color=INK, fontsize=10)
        ax_cka.annotate("", xy=(0.62, y), xytext=(0.49, y),
                        arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0, mutation_scale=9))
        ax_cka.text(0.65, y, f"{CKA[d]:.3f}", ha="left", va="center", color=LATENT, fontsize=14, weight="bold")

    fig.tight_layout(w_pad=1.6)
    # legend centred over the two bar plots only
    centre = (ax_rank.get_position().x0 + ax_ttc.get_position().x1) / 2
    fig.legend(*ax_rank.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(centre, 1.0), ncol=2,
               handlelength=1.4, columnspacing=1.6)
    save(fig)


if __name__ == "__main__":
    main()

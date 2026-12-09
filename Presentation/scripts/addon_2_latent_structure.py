"""Slide "Add-on 3: are VAE and VRNN states better structured?" (sections/06_addon.tex).

Effective rank (Roy & Vetterli 2007) and TTC (mean cosine of consecutive states) of the observations vs.
the states of the paper's AE, our VAE and our VRNN; same layout as results_5_latent_structure.py.
Fill RESULTS ONLY with numbers from our own runs, computed with one script for every encoder.
Panels with no numbers say "results pending".
Output: figures/generated/addon_2_latent_structure.pdf
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from _style import CM, FOURTH, INK, LATENT, OBS, THIRD, save

DATASETS = ["ETTh1", "Electricity"]
ENCODERS = [("observations", OBS), ("AE (paper)", LATENT), ("VAE", THIRD), ("VRNN", FOURTH)]
RESULTS: dict = {  # (dataset, encoder): (effective rank, TTC)
    # ("ETTh1", "observations"): (..., ...),
}


def main() -> None:
    x, w = np.arange(len(DATASETS)), 0.2
    fig, axes = plt.subplots(1, 2, figsize=(15.2 * CM, 4.85 * CM))
    for j, (ax, ylabel) in enumerate([(axes[0], "effective rank"), (axes[1], "TTC (cosine)")]):
        any_bar = False
        for k, (enc, colour) in enumerate(ENCODERS):
            vals = [RESULTS.get((d, enc), (np.nan, np.nan))[j] for d in DATASETS]
            any_bar |= not np.all(np.isnan(vals))
            ax.bar(x + (k - 1.5) * w, vals, w, color=colour, edgecolor="white", linewidth=0.8)
        ax.set_xticks(x, DATASETS)
        ax.set_xlim(-0.6, len(DATASETS) - 0.4)
        ax.tick_params(axis="x", length=0)
        ax.set(ylabel=ylabel, xlabel="dataset")
        if j == 1:
            ax.set_ylim(0, 1.0)
        if not any_bar:
            ax.set_yticks([])
            ax.text(0.5, 0.55, "results pending", transform=ax.transAxes, ha="center", va="center",
                    color=INK, fontsize=10, fontweight="bold")
    handles = [mpl.patches.Patch(color=c, label=e) for e, c in ENCODERS]
    fig.tight_layout(w_pad=1.0)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4)
    save(fig)


if __name__ == "__main__":
    main()

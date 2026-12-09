"""Slide "More robust to corrupted inputs" (sections/04_results.tex).

Source: paper Tab. 14, ETTh1, MSE averaged over the 4 horizons, with corrupted inputs:
Gaussian noise (std sigma) or randomly missing values (%). Grid: rows = backbone, columns = corruption.
Output: figures/generated/results_7_robustness.pdf
"""
import matplotlib.pyplot as plt

from _style import CM, FULL_W, LATENT, OBS, legend_above, save

CORRUPTIONS = [("noise", [0, 0.1, 0.2, 0.5], "noise std $\\sigma$"),
               ("missing", [0, 10, 20, 30], "missing values (%)")]
TAB14 = {  # (corruption, backbone): (MSE Original, MSE w/ LatentTSF), one value per corruption level
    ("noise", "DLinear"): ([.4275, .4279, .4291, .4379], [.4197, .4202, .4218, .4323]),
    ("noise", "PatchTST"): ([.4366, .4374, .4401, .4624], [.4174, .4171, .4170, .4266]),
    ("missing", "DLinear"): ([.4275, .4453, .4713, .5125], [.4197, .4369, .4635, .5057]),
    ("missing", "PatchTST"): ([.4366, .4490, .4698, .5044], [.4174, .4261, .4443, .4761]),
}
BACKBONES = [("DLinear", "o"), ("PatchTST", "s")]


def main() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(FULL_W, 5.7 * CM), sharex="col", sharey="col")
    for r, (backbone, marker) in enumerate(BACKBONES):
        for c, (corruption, levels, xlabel) in enumerate(CORRUPTIONS):
            ax = axes[r, c]
            original, latent = TAB14[(corruption, backbone)]
            ax.plot(levels, original, "-", marker=marker, ms=4.5, color=OBS, lw=2.3, label="backbone")
            ax.plot(levels, latent, "-", marker=marker, ms=4, color=LATENT, lw=1.8, label="backbone + LatentTSF")
            ax.set_xticks(levels)
            ax.text(0.03, 0.93, backbone, transform=ax.transAxes, ha="left", va="top", fontweight="bold")
            if r == 1:
                ax.set_xlabel(xlabel)
            if c == 0:
                ax.set_ylabel("MSE")
    axes[0, 0].set_yticks([0.42, 0.44, 0.46])
    axes[0, 1].set_yticks([0.42, 0.46, 0.50])
    fig.tight_layout(h_pad=0.4, w_pad=1.0)
    legend_above(fig, *axes[0, 0].get_legend_handles_labels(), handlelength=1.8)
    save(fig)


if __name__ == "__main__":
    main()

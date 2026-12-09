"""Slide "Latent dimension: compressing Traffic still helps" (sections/04_results.tex).

Source: paper Tab. 15, Traffic (862 channels), PatchTST, MSE averaged over the 4 horizons.
Only two latent dimensions D are reported (D > 862 ran out of GPU memory), so bars, not a curve.
Note: the paper reports a different PatchTST baseline in each row (0.982 vs. 1.297).
Output: figures/generated/results_6_latent_dim.pdf
"""
import matplotlib.pyplot as plt
import numpy as np

from _style import CM, FULL_W, LATENT, OBS, legend_above, save

GROUPS = ["D = 512\n(compression, D < 862)", "D = 862\n(D = number of channels)"]
BASELINE = [0.982, 1.297]
LATENTTSF = [0.786, 1.084]


def main() -> None:
    x, w = np.arange(len(GROUPS)), 0.32
    fig, ax = plt.subplots(figsize=(FULL_W, 4.5 * CM))
    ax.bar(x - w / 2, BASELINE, w, color=OBS, label="PatchTST (observation space)", edgecolor="white", linewidth=0.8)
    ax.bar(x + w / 2, LATENTTSF, w, color=LATENT, label="PatchTST + LatentTSF", edgecolor="white", linewidth=0.8)
    ax.set_xticks(x, GROUPS)
    ax.tick_params(axis="x", length=0)
    ax.set(xlim=(-0.7, 1.7), ylim=(0, 1.4), xlabel="latent dimension D, Traffic (862)",
           ylabel="MSE (avg. over T)")
    fig.tight_layout()
    legend_above(fig, *ax.get_legend_handles_labels(), handlelength=1.0)
    save(fig)


if __name__ == "__main__":
    main()

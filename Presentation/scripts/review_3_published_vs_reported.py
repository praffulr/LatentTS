"""Critical review (not on a slide yet): the paper's 'Original' baselines vs. the backbone authors' own numbers.

MSE averaged over T = 96, 192, 336, 720. Published numbers each use their own lookback L:
  iTransformer (Liu et al., 2024, L = 96):   Electricity 0.178, Traffic 0.428
  PatchTST/64  (Nie et al., 2023, L = 512):  Electricity 0.159, Traffic 0.391
  DLinear      (Zeng et al., 2023, L = 336): Electricity 0.166, Traffic 0.434
'Original' and '+ LatentTSF': paper Tab. 1 (L = 720).
Output: figures/generated/review_3_published_vs_reported.pdf
"""
import matplotlib.pyplot as plt
import numpy as np

from _style import CM, LATENT, OBS, THIRD, save

BACKBONES = ["iTransformer", "PatchTST", "DLinear"]
SERIES = [  # (MSE: per backbone Electricity, Traffic; colour; legend label), left to right
    ([.178, .428, .159, .391, .166, .434], THIRD, "published"),
    ([.268, .798, .389, .982, .201, .525], OBS, "'Original' in paper"),
    ([.194, .672, .207, .719, .182, .552], LATENT, "+ LatentTSF"),
]


def main() -> None:
    x, w = np.array([0, 1, 2.6, 3.6, 5.2, 6.2]), 0.27
    fig, ax = plt.subplots(figsize=(11.0 * CM, 4.6 * CM))
    for k, (vals, colour, label) in enumerate(SERIES):
        ax.bar(x + (k - 1) * w, vals, w, color=colour, label=label, edgecolor="white", linewidth=0.8)
    ax.set_xticks(x, ["Electricity", "Traffic"] * 3, fontsize=8)
    ax.tick_params(axis="x", length=0)
    for k, b in enumerate(BACKBONES):
        ax.text(x[2 * k] + 0.5, -0.13, b, ha="center", va="top", fontweight="bold", transform=ax.get_xaxis_transform())
    ax.set(ylabel="MSE", ylim=(0, 1.05))
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, handlelength=1.0, columnspacing=1.0)
    save(fig)


if __name__ == "__main__":
    main()

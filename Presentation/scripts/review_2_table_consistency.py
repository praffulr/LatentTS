"""Critical review (not on a slide yet): the same configuration gets different numbers in different tables.

Source: paper Tab. 1, 12, 13, 14; MSE w/ LatentTSF averaged over the 4 horizons (points), and the
plain backbone in the same table (dashed line).
Output: figures/generated/review_2_table_consistency.pdf
"""
import matplotlib as mpl
import matplotlib.pyplot as plt

from _style import CM, LATENT, OBS, save

ROWS = [  # (setting, baseline MSE, {table: MSE w/ LatentTSF})
    ("DLinear / ETTh1", .4275, {"Tab. 1": .411, "Tab. 12": .4197, "Tab. 13": .4216, "Tab. 14": .4197}),
    ("DLinear / ETTh2", .5004, {"Tab. 1": .363, "Tab. 12": .4225, "Tab. 13": .3989}),
    ("DLinear / Electricity", .2006, {"Tab. 1": .182, "Tab. 12": .1820, "Tab. 13": .1951}),
    ("PatchTST / ETTh1", .4366, {"Tab. 1": .409, "Tab. 14": .4174}),
]
MARKERS = {"Tab. 1": "o", "Tab. 12": "s", "Tab. 13": "D", "Tab. 14": "^"}


def main() -> None:
    fig, axes = plt.subplots(1, len(ROWS), figsize=(14.6 * CM, 4.6 * CM))
    for ax, (setting, base, by_table) in zip(axes, ROWS):
        for i, (table, v) in enumerate(by_table.items()):
            ax.scatter(i, v, marker=MARKERS[table], s=36, color=LATENT, zorder=3)
        ax.axhline(base, color=OBS, ls="--", lw=2.4)
        ax.set_xticks(range(len(by_table)), [t.removeprefix("Tab. ") for t in by_table])
        ax.set_xlim(-0.6, len(by_table) - 0.4)
        lo, hi = min(*by_table.values(), base), max(*by_table.values(), base)
        pad = (hi - lo) * 0.2 + 1e-3
        ax.set_ylim(lo - pad, hi + pad)
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
        ax.set_title(setting, fontsize=8.5)
    axes[0].set_ylabel("MSE + LatentTSF")
    fig.supxlabel("table in the paper", fontsize=8.5, y=0.02)
    fig.tight_layout(w_pad=0.5)
    baseline = mpl.lines.Line2D([], [], ls="--", color=OBS, lw=2.4, label="baseline (same table)")
    fig.legend(handles=[baseline], loc="upper center", bbox_to_anchor=(0.5, 0.0))
    save(fig)


if __name__ == "__main__":
    main()

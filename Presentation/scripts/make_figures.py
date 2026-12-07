"""Generate every data figure used in the slides.

All numbers are transcribed by hand from Yang et al. (2026), arXiv:2602.00297v2
("From Observations to States: Latent Time Series Forecasting"); the table each
block comes from is named next to it. Published-baseline numbers come from the
original backbone papers (cited next to the block). Re-run after any change:

    conda activate latentts_env
    python Presentation/scripts/make_figures.py

Style rules (shared with the Beamer theme, see Omar C.'s "every plot needs"):
  * LatentTSF = UniFR blue, observation-space baseline = orange (colour-blind safe)
  * axis labels + legend on every plot, vector PDF output, 7-8 pt text so the
    figure text matches slide body text.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

OUT = Path(__file__).resolve().parents[1] / "figures" / "generated"
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- style -----
# Every comparison colour is a fixed sample of matplotlib's viridis map, and heatmaps use
# viridis itself, so all plots in the deck share one perceptually uniform, colour-blind-safe scale.
# The yellow end is avoided for lines and bars (it disappears on white). Meaning is fixed across slides:
#   viridis(0.30) LATENT, viridis(0.80) OBS, viridis(0.55) THIRD, viridis(0.00) FOURTH.
# Validator (dataviz skill, light mode, all pairs): colour-blind separation passes (worst deutan dE 17.4);
# its lightness/chroma bands flag viridis's dark and light ends by design, and the light green
# (OBS) is below 3:1 on white, so every plot using it also has a legend, markers or line styles.
LATENT = "#355F8D"    # LatentTSF / latent space
OBS = "#7AD151"       # observation space (baseline training, raw observations)
THIRD = "#1E9C89"     # third series (e.g. an extra loss term, a third variant)
FOURTH = "#440154"    # fourth series
VIRIDIS = "viridis"   # colour map for heatmaps
GREY = "#1A1A1A"      # reference lines: ink, not grey (grey disappears on a projector)
LIGHT = "#EDF1F8"
INK = "#1A1A1A"
CM = 1 / 2.54

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "Nimbus Sans", "DejaVu Sans"],
    "font.size": 7.5,
    "axes.titlesize": 8,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,       # no gridlines: they are grey and unreadable when projected
    "grid.color": "#E3E6EC",
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

DATASETS = ["ETTm1", "ETTm2", "ETTh1", "ETTh2", "Traffic", "Electricity"]
CHANNELS = {"ETTm1": 7, "ETTm2": 7, "ETTh1": 7, "ETTh2": 7, "Electricity": 321, "Traffic": 862}
BY_CHANNELS = ["ETTm1", "ETTm2", "ETTh1", "ETTh2", "Electricity", "Traffic"]  # ascending channel count


def ds_label(d: str, sep: str = " ") -> str:
    """Dataset name with its channel count, e.g. 'Electricity (321)'."""
    return f"{d}{sep}({CHANNELS[d]})"
BACKBONES = ["CMoS", "DLinear", "PatchTST", "TimeBase", "TimeXer", "iTransformer"]
HORIZONS = [96, 192, 336, 720]

# ------------------------------------------------ Table 7 (MSE only) --------
# T7[dataset][backbone] = list of (original, latentTSF) for T = 96,192,336,720
T7 = {
    "ETTm1": {
        "CMoS": [(.316, .302), (.344, .334), (.381, .364), (.429, .417)],
        "DLinear": [(.307, .298), (.339, .329), (.367, .359), (.417, .408)],
        "PatchTST": [(.295, .294), (.345, .344), (.370, .367), (.419, .416)],
        "TimeBase": [(.336, .327), (.351, .345), (.374, .369), (.419, .415)],
        "TimeXer": [(.323, .313), (.356, .338), (.384, .368), (.450, .425)],
        "iTransformer": [(.309, .313), (.346, .341), (.385, .374), (.453, .433)],
    },
    "ETTm2": {
        "CMoS": [(.181, .164), (.249, .217), (.296, .273), (.375, .356)],
        "DLinear": [(.163, .161), (.217, .215), (.293, .268), (.392, .362)],
        "PatchTST": [(.168, .158), (.242, .214), (.281, .265), (.352, .351)],
        "TimeBase": [(.184, .181), (.233, .230), (.280, .278), (.357, .358)],
        "TimeXer": [(.186, .168), (.244, .221), (.296, .275), (.380, .354)],
        "iTransformer": [(.183, .173), (.240, .231), (.295, .284), (.373, .365)],
    },
    "ETTh1": {
        "CMoS": [(.412, .400), (.421, .419), (.437, .438), (.463, .428)],
        "DLinear": [(.375, .366), (.412, .405), (.440, .435), (.483, .436)],
        "PatchTST": [(.372, .370), (.435, .403), (.456, .421), (.483, .441)],
        "TimeBase": [(.367, .363), (.414, .410), (.447, .439), (.451, .429)],
        "TimeXer": [(.417, .391), (.444, .418), (.507, .451), (.572, .470)],
        "iTransformer": [(.397, .392), (.438, .420), (.503, .450), (.602, .501)],
    },
    "ETTh2": {
        "CMoS": [(.319, .293), (.375, .352), (.367, .364), (.409, .387)],
        "DLinear": [(.294, .275), (.408, .349), (.496, .411), (.803, .417)],
        "PatchTST": [(.285, .273), (.360, .345), (.385, .367), (.414, .405)],
        "TimeBase": [(.367, .353), (.360, .356), (.428, .416), (.402, .390)],
        "TimeXer": [(.296, .289), (.352, .365), (.381, .388), (.451, .406)],
        "iTransformer": [(.310, .293), (.407, .368), (.436, .388), (.473, .408)],
    },
    "Traffic": {
        "CMoS": [(.551, .497), (.545, .499), (.546, .506), (.592, .538)],
        "DLinear": [(.497, .528), (.508, .537), (.522, .549), (.572, .593)],
        "PatchTST": [(.894, .662), (1.030, .723), (.984, .668), (1.020, .821)],
        "TimeBase": [(.516, .490), (.556, .518), (.599, .543), (.692, .605)],
        "TimeXer": [(.677, .582), (1.414, .615), (1.388, .639), (1.599, .707)],
        "iTransformer": [(.993, .601), (.676, .638), (.744, .691), (.778, .757)],
    },
    "Electricity": {
        "CMoS": [(.217, .157), (.228, .176), (.246, .196), (.263, .220)],
        "DLinear": [(.184, .157), (.191, .168), (.208, .185), (.219, .218)],
        "PatchTST": [(.330, .164), (.214, .187), (.370, .209), (.644, .268)],
        "TimeBase": [(.198, .169), (.235, .196), (.238, .208), (.268, .241)],
        "TimeXer": [(.197, .172), (.215, .178), (.220, .206), (.337, .256)],
        "iTransformer": [(.202, .153), (.230, .173), (.277, .202), (.365, .250)],
    },
}

# ------------------------------------------------ Table 1 (avg MSE) ---------
T1 = {
    "ETTm1": {"CMoS": (.368, .354), "DLinear": (.358, .349), "PatchTST": (.357, .355),
              "TimeBase": (.370, .364), "TimeXer": (.378, .361), "iTransformer": (.373, .365)},
    "ETTm2": {"CMoS": (.275, .253), "DLinear": (.266, .251), "PatchTST": (.261, .247),
              "TimeBase": (.264, .262), "TimeXer": (.277, .254), "iTransformer": (.273, .263)},
    "ETTh1": {"CMoS": (.433, .421), "DLinear": (.428, .411), "PatchTST": (.437, .409),
              "TimeBase": (.420, .410), "TimeXer": (.485, .432), "iTransformer": (.485, .441)},
    "ETTh2": {"CMoS": (.367, .349), "DLinear": (.500, .363), "PatchTST": (.361, .348),
              "TimeBase": (.389, .379), "TimeXer": (.370, .362), "iTransformer": (.406, .364)},
    "Traffic": {"CMoS": (.559, .510), "DLinear": (.525, .552), "PatchTST": (.982, .719),
                "TimeBase": (.591, .539), "TimeXer": (1.270, .636), "iTransformer": (.798, .672)},
    "Electricity": {"CMoS": (.239, .187), "DLinear": (.201, .182), "PatchTST": (.389, .207),
                    "TimeBase": (.235, .203), "TimeXer": (.242, .203), "iTransformer": (.268, .194)},
}


def pct(new: float, old: float) -> float:
    return 100.0 * (new - old) / old


def reduction(old: float, new: float) -> float:
    """Error reduction in % (positive = LatentTSF / the variant is better)."""
    return 100.0 * (old - new) / old


def save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


# ------------------------------------------------ results-slide figures -----
# The results slides show each plot at 100 % (no scaling in LaTeX), next to one or two big
# numbers. These figures therefore use larger text and as few labels as possible.
RESULTS_RC = {"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
              "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
              "axes.grid": False}
RES_W, RES_H = 9.6 * CM, 5.8 * CM   # plot column next to text (review slides)
FULL_W, FULL_H = 14.3 * CM, 5.4 * CM  # results slides: plot over the whole slide width, caption below


def slide_text(fn):
    """Decorator: draw the figure with the large slide text sizes (RESULTS_RC), no gridlines."""
    def wrapped():
        with mpl.rc_context(RESULTS_RC):
            fn()
    wrapped.__name__ = fn.__name__
    wrapped.__doc__ = fn.__doc__
    return wrapped


# =========================================================== figure 1 =======
def fig_gain_heatmap() -> None:
    """Table 1: relative MSE (+LatentTSF / original) per dataset x backbone; below 1 = better.
    Rows sorted by channel count (brackets). Reversed viridis, as the paper's Fig. 4: yellow = lowest = best.
    No numbers in the cells except the bottom-right one, as a reading anchor (style of the paper's Fig. 4)."""
    import matplotlib.patheffects as pe
    with mpl.rc_context(RESULTS_RC):
        M = np.array([[T1[d][b][1] / T1[d][b][0] for b in BACKBONES] for d in BY_CHANNELS])
        cmap = mpl.colormaps[VIRIDIS].reversed()   # as the paper's Fig. 4: low (better) = yellow
        norm = mpl.colors.Normalize(vmin=0.5, vmax=1.05)
        fig, ax = plt.subplots(figsize=(FULL_W, FULL_H))
        im = ax.imshow(M, cmap=cmap, norm=norm, aspect="auto")
        ax.set_xticks(range(len(BACKBONES)), BACKBONES)
        ax.set_xlabel("backbone")
        ax.set_ylabel("dataset (channels)")
        ax.set_yticks(range(len(BY_CHANNELS)), [ds_label(d) for d in BY_CHANNELS])
        ax.tick_params(length=0)
        i, j = M.shape[0] - 1, M.shape[1] - 1
        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=10, fontweight="bold",
                color=INK, path_effects=[pe.withStroke(linewidth=2.5, foreground="white")])
        ax.axhline(3.5, color="white", lw=3)   # gap between 7-channel ETT and high-dim rows
        for sp in ax.spines.values():
            sp.set_visible(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, ticks=[0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        cb.set_label("relative MSE")
        cb.outline.set_visible(False)
        save(fig, "gain_heatmap")


# =========================================================== figure 2 =======
def fig_gain_vs_horizon() -> None:
    """Table 7: MSE reduction (%) vs. forecast horizon, one panel per benchmark (rows sorted by channels).
    Line = median over the 6 backbones, band = interquartile range over the 6 backbones.
    Shared y-axis, so the panels can be compared directly."""
    with mpl.rc_context(RESULTS_RC):
        fig, axes = plt.subplots(2, 3, figsize=(FULL_W, 4.75 * CM), sharex=True, sharey=True)
        for ax, d in zip(axes.flat, BY_CHANNELS):
            R = np.array([[reduction(*T7[d][b][h]) for h in range(4)] for b in BACKBONES])
            q1, med, q3 = np.percentile(R, [25, 50, 75], axis=0)
            ax.fill_between(HORIZONS, q1, q3, color=LATENT, alpha=0.22, lw=0)
            ax.plot(HORIZONS, med, "-", marker="o", ms=3.5, lw=2, color=LATENT)
            ax.axhline(0, color=INK, lw=0.8)
            ax.set_title(ds_label(d), fontsize=9, pad=3)
            ax.set_xscale("log", base=2)
            ax.set_xticks(HORIZONS, [str(h) for h in HORIZONS])
            ax.minorticks_off()
            ax.set_ylim(-2, 32)
            ax.set_yticks([0, 10, 20, 30])
        axes[1, 1].set_xlabel("forecast horizon T")
        handles = [mpl.lines.Line2D([], [], color=LATENT, lw=2, marker="o", ms=3.5, label="median over 6 backbones"),
                   mpl.patches.Patch(color=LATENT, alpha=0.22, label="middle 50 % of backbones")]
        fig.tight_layout(h_pad=0.4, w_pad=0.8, rect=(0.03, 0, 1, 1))
        fig.supylabel("MSE reduction (%)", fontsize=9, x=0.01)
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2)
        save(fig, "gain_vs_horizon")


# =========================================================== figure 3 =======
@slide_text
def fig_gain_vs_baseline_weakness() -> None:
    """MSE reduction with LatentTSF vs. how far the baseline is from the best baseline on that dataset."""
    xs, ys, labels = [], [], []
    for d in DATASETS:
        best = min(T1[d][b][0] for b in BACKBONES)
        for b in BACKBONES:
            o, l = T1[d][b]
            xs.append(pct(o, best))
            ys.append(reduction(o, l))
            labels.append((d, b))
    rho, p = spearmanr(xs, ys)
    fig, ax = plt.subplots(figsize=(RES_W, RES_H))
    ax.scatter(xs, ys, s=28, color=LATENT, edgecolor="white", lw=0.5, zorder=3)
    callouts = {("TimeXer", "Traffic"): (-8, 8, "right"), ("PatchTST", "Electricity"): (-8, 6, "right")}
    for (d, b), x, y in zip(labels, xs, ys):
        if (b, d) in callouts:
            dx, dy, ha = callouts[(b, d)]
            ax.annotate(f"{b} / {d}", (x, y), xytext=(dx, dy), ha=ha, textcoords="offset points",
                        fontsize=8.5, color=INK)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlabel("Baseline MSE above best baseline (%)")
    ax.set_ylabel("MSE reduction (%)")
    save(fig, "gain_vs_baseline_weakness")
    print(f"   spearman rho={rho:.3f} p={p:.2g}")


# =========================================================== figure 4 =======
def fig_decoupling() -> None:
    """Table 12 (DLinear, MSE averaged over 4 horizons) as bars of -dMSE (%) vs. plain DLinear (d):
    positive = lower MSE than DLinear, negative = higher. Left bar: full LatentTSF (a), split into latent
    space with L_Pred only (b vs d) and what L_Align adds (a vs b). Right bar: L_Align on the observation
    space (c vs d), drawn below zero where it is worse than DLinear."""
    ds = ["ETTm1", "ETTm2", "ETTh1", "ETTh2", "Electricity"]
    t12 = {  # dataset: (a) full, (b) w/o L_Align, (c) DLinear + L_Align on obs., (d) DLinear
        "ETTh1": (.4197, .4222, .4274, .4275), "ETTh2": (.4225, .4311, .5063, .5004),
        "ETTm1": (.3543, .3562, .3548, .3578), "ETTm2": (.2582, .2634, .2595, .2661),
        "Electricity": (.1820, .1830, .1960, .2006),
    }
    latent = [reduction(t12[d][3], t12[d][1]) for d in ds]
    align = [reduction(t12[d][3], t12[d][0]) - l for d, l in zip(ds, latent)]
    obs = [reduction(t12[d][3], t12[d][2]) for d in ds]
    x = np.arange(len(ds))
    w = 0.36
    with mpl.rc_context(RESULTS_RC):
        fig, ax = plt.subplots(figsize=(16.9 * CM, FULL_H))
        kw = dict(edgecolor="white", linewidth=0.8)
        ax.bar(x - w / 2, latent, w, color=LATENT, label="latent space, $\\mathcal{L}_{Pred}$", **kw)
        ax.bar(x - w / 2, align, w, bottom=latent, color=THIRD, label="+ $\\mathcal{L}_{Align}$", **kw)
        ax.bar(x + w / 2, obs, w, color=OBS, label="$\\mathcal{L}_{Align}$ on observations", **kw)
        ax.axhline(0, color=INK, lw=0.8)
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles, labels, loc="upper left", handlelength=1.0)
        ax.set_xticks(x, [ds_label(d) for d in ds])
        ax.set_xlabel("dataset (channels), DLinear backbone")
        ax.tick_params(axis="x", length=0)
        ax.set_ylim(-3, 17)
        ax.set_ylabel("$-\\Delta$MSE vs. DLinear (%)")
        save(fig, "decoupling")


def fig_latent_dim() -> None:
    """Table 15 (Traffic, PatchTST, MSE averaged over 4 horizons): the only latent-dimension result.
    Two settings only (D > 862 ran out of GPU memory), so grouped bars, not a curve. Note the paper
    reports a different baseline in each row (0.982 vs. 1.297)."""
    groups = ["D = 512\n(compression, D < C)", "D = 862\n(D = C)"]
    base, lat = [0.982, 1.297], [0.786, 1.084]
    x = np.arange(2)
    w = 0.32
    with mpl.rc_context(RESULTS_RC):
        fig, ax = plt.subplots(figsize=(FULL_W, 4.5 * CM))
        kw = dict(edgecolor="white", linewidth=0.8)
        ax.bar(x - w / 2, base, w, color=OBS, label="PatchTST (observation space)", **kw)
        ax.bar(x + w / 2, lat, w, color=LATENT, label="PatchTST + LatentTSF", **kw)
        ax.set_xticks(x, groups)
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.7, 1.7)
        ax.set_ylim(0, 1.4)
        ax.set_xlabel("latent dimension D (Traffic, C = 862 channels)")
        ax.set_ylabel("MSE (avg. over T)")
        ax.legend(loc="upper left", handlelength=1.0)
        save(fig, "latent_dim")


# Loss-weight studies (paper Fig. 3 and Fig. 4). Values from notes/paper_results_full.md, sections 4 and 5:
# Fig. 3 decoded exactly from the PDF's vector paths, Fig. 4 read from the heatmap colours (+-0.001).
SENS_DATASETS = ["ETTh1", "ETTm1", "Electricity"]
SENS_BACKBONES = [("iTransformer", FOURTH, "o", "-"), ("CMoS", LATENT, "s", "--"), ("DLinear", THIRD, "^", ":")]
PERC_W = [0, 1, 5, 10]
PERC_MAE = {  # dataset: backbone: MAE at perceptual weight 0 / 1 / 5 / 10 (Fig. 3, left column)
    "ETTh1": {"iTransformer": [.421, .441, .430, .441], "CMoS": [.393, .407, .397, .407], "DLinear": [.404, .419, .400, .419]},
    "ETTm1": {"iTransformer": [.363, .384, .370, .384], "CMoS": [.348, .365, .359, .365], "DLinear": [.360, .375, .350, .375]},
    "Electricity": {"iTransformer": [.268, .314, .271, .314], "CMoS": [.255, .295, .258, .295], "DLinear": [.336, .372, .262, .372]},
}
NAN = float("nan")
PRED_ALIGN_MAE = {  # (dataset, backbone): rows Pred 0/5/10, cols Align 0/5/10/15 (Fig. 4); NaN = not run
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
PRED_ALIGN_BEST = {  # cell marked best (star) in the paper's Fig. 4: (pred index, align index)
    ("ETTh1", "iTransformer"): (1, 3), ("ETTh1", "CMoS"): (2, 1), ("ETTh1", "DLinear"): (1, 3),
    ("ETTm1", "iTransformer"): (1, 3), ("ETTm1", "CMoS"): (1, 2), ("ETTm1", "DLinear"): (1, 3),
    ("Electricity", "iTransformer"): (1, 2), ("Electricity", "CMoS"): (0, 3), ("Electricity", "DLinear"): (1, 2),
}


def fig_perceptual_sensitivity() -> None:
    """Fig. 3 (left column): MAE vs. weight of the observation-space loss L_Perc, 3 datasets x 3 backbones."""
    with mpl.rc_context(RESULTS_RC):
        fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 4.6 * CM))
        for ax, d in zip(axes, SENS_DATASETS):
            for b, col, mk, ls in SENS_BACKBONES:
                ax.plot(PERC_W, PERC_MAE[d][b], ls, marker=mk, ms=4.5, lw=2, color=col, label=b)
            ax.set_title(d, fontsize=9, pad=3)
            ax.set_xticks(PERC_W)
            ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
        axes[0].set_ylabel("MAE")
        axes[1].set_xlabel("weight of $\\mathcal{L}_{Perc}$ (0 = off, the default)")
        fig.tight_layout(w_pad=1.0)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3)
        save(fig, "perceptual_sensitivity")


def fig_pred_align() -> None:
    """Fig. 4: MAE over the Pred x Align weight grid; rows = datasets (shared colour scale per row, as in the
    paper), columns = backbones. Reversed viridis: yellow = lowest MAE. Star = best cell marked in the paper."""
    with mpl.rc_context(RESULTS_RC):
        fig, axes = plt.subplots(3, 3, figsize=(FULL_W, 5.0 * CM), sharex=True, sharey=True)
        cmap = mpl.colormaps[VIRIDIS].reversed().copy()
        cmap.set_bad("white")
        for r, d in enumerate(SENS_DATASETS):
            vals = [v for b, *_ in SENS_BACKBONES for row in PRED_ALIGN_MAE[(d, b)] for v in row if v == v]
            norm = mpl.colors.Normalize(min(vals), max(vals))
            for c, (b, *_) in enumerate(SENS_BACKBONES):
                ax = axes[r, c]
                M = np.ma.masked_invalid(np.array(PRED_ALIGN_MAE[(d, b)]))
                im = ax.imshow(M, cmap=cmap, norm=norm, aspect="auto")
                i, j = PRED_ALIGN_BEST[(d, b)]
                ax.plot(j, i, marker="*", ms=7, color="white", mec=INK, mew=0.6)
                ax.tick_params(length=0, labelsize=7.5)
                for sp in ax.spines.values():
                    sp.set_visible(False)
                if r == 0:
                    ax.set_title(b, fontsize=9, pad=3)
                if c == 0:
                    ax.set_ylabel(d, fontsize=8.5)
            cb = fig.colorbar(im, ax=axes[r, :].tolist(), fraction=0.03, pad=0.015)
            cb.ax.tick_params(labelsize=7)
            cb.locator = mpl.ticker.MaxNLocator(3); cb.update_ticks()
            cb.outline.set_visible(False)
        axes[0, 0].set_xticks(range(4), ["0", "5", "10", "15"])
        axes[0, 0].set_yticks(range(3), ["0", "5", "10"])
        for ax in axes[2]:
            ax.set_xlabel("Align weight", fontsize=8)
        fig.text(0.005, 0.5, "Pred weight", rotation=90, va="center", fontsize=8.5)
        save(fig, "pred_align")


# =========================================================== figure 5 =======
def fig_robustness() -> None:
    """Table 14: ETTh1, MSE averaged over horizons, under input corruption.
    2 x 2 grid: rows = backbone, columns = noise / missing values; colour = training space."""
    noise = [0, 0.1, 0.2, 0.5]
    miss = [0, 10, 20, 30]
    data = {
        "noise": {"DLinear": ([.4275, .4279, .4291, .4379], [.4197, .4202, .4218, .4323]),
                  "PatchTST": ([.4366, .4374, .4401, .4624], [.4174, .4171, .4170, .4266])},
        "miss": {"DLinear": ([.4275, .4453, .4713, .5125], [.4197, .4369, .4635, .5057]),
                 "PatchTST": ([.4366, .4490, .4698, .5044], [.4174, .4261, .4443, .4761])},
    }
    # 2 x 2: rows = backbone, columns = corruption type; each panel compares the backbone trained
    # in observation space with the same backbone + LatentTSF. Columns share x and y.
    with mpl.rc_context(RESULTS_RC):
        fig, axes = plt.subplots(2, 2, figsize=(FULL_W, 5.7 * CM), sharex="col", sharey="col")
        cols = [("noise", noise, "noise std $\\sigma$"), ("miss", miss, "missing values (%)")]
        for r, (bb, mk) in enumerate([("DLinear", "o"), ("PatchTST", "s")]):
            for c, (key, xv, xl) in enumerate(cols):
                ax = axes[r, c]
                o, l = data[key][bb]
                ax.plot(xv, o, "-", marker=mk, ms=4.5, color=OBS, lw=2.3, label="backbone")
                ax.plot(xv, l, "-", marker=mk, ms=4, color=LATENT, lw=1.8, label="backbone + LatentTSF")
                ax.set_xticks(xv)
                ax.text(0.03, 0.93, bb, transform=ax.transAxes, ha="left", va="top", fontweight="bold")
                if r == 1:
                    ax.set_xlabel(xl)
                if c == 0:
                    ax.set_ylabel("MSE")
        axes[0, 0].set_yticks([0.42, 0.44, 0.46])
        axes[0, 1].set_yticks([0.42, 0.46, 0.50])
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.tight_layout(h_pad=0.4, w_pad=1.0)
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
                   handlelength=1.8, columnspacing=1.6, frameon=False)
        save(fig, "robustness")


# =========================================================== figure 6 =======
def fig_ae_ablation() -> None:
    """Tables 2, 8, 9, 10: avg. MSE of the AutoEncoder variants of Sec. 5.4.
    'Fine-tuned' = top half of each table (load the pre-trained AE and fine-tune it together with
    L_Perc); 'Untrained' = bottom half (two randomly initialised 2-layer MLPs, no pre-training).
    Both: best MSE cell of the 5 x 5 grid (rows 'AE Dec LR', columns 'Enc LR'). For 'fine-tuned' only
    cells with at least one non-zero learning rate count (the Enc LR = 0 / Dec LR = 0 cell is a frozen
    AE + L_Perc, not a fine-tuned one). Cells used (MSE / MAE):
      Tab. 2  iTransformer Electricity: Dec 1e-5, Enc 5e-5  0.297 / 0.397
      Tab. 8  iTransformer ETTh1:       Dec 0,    Enc 1e-5  0.660 / 0.580  (Dec 0, Enc 0 ties)
      Tab. 9  DLinear Electricity:      Dec 5e-5, Enc 5e-5  0.265 / 0.365  (Enc 1e-4 ties)
      Tab. 10 DLinear ETTh1:            Dec 0,    Enc 1e-5  0.624 / 0.596  (Dec 0, Enc 0: 0.623)"""
    settings = ["iTransformer\nElectricity", "iTransformer\nETTh1", "DLinear\nElectricity", "DLinear\nETTh1"]
    original = [.268, .485, .201, .428]            # Table 1 'Original': no AE, observation space
    frozen = [.194, .441, .182, .411]              # LatentTSF default: pre-trained AE, frozen
    finetuned = [.297, .660, .265, .624]           # top half, best cell with an LR > 0 (see above)
    untrained = [.351, .832, .325, .700]           # bottom half, best cell
    x = np.arange(len(settings))
    w = 0.2
    with mpl.rc_context(RESULTS_RC):
        fig, ax = plt.subplots(figsize=(12.6 * CM, FULL_H))
        kw = dict(edgecolor="white", linewidth=0.8)
        series = [(original, OBS, "no AE"),
                  (frozen, LATENT, "frozen pre-trained AE"),
                  (finetuned, THIRD, "fine-tuned AE + $\\mathcal{L}_{Perc}$"),
                  (untrained, FOURTH, "untrained AE + $\\mathcal{L}_{Perc}$")]
        for k, (vals, col, lab) in enumerate(series):
            ax.bar(x + (k - 1.5) * w, vals, w, color=col, label=lab, **kw)
        ax.set_xticks(x, settings)
        ax.tick_params(axis="x", length=0)
        ax.set_ylabel("MSE (avg. over T)")
        ax.set_xlabel("backbone / dataset")
        ax.set_ylim(0, 0.9)
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), ncol=1, handlelength=1.0)
        save(fig, "ae_ablation")


# =========================================================== figure 7 =======
@slide_text
def fig_table_consistency() -> None:
    """Same configuration, different tables (all avg MSE over 4 horizons)."""
    rows = [
        # label, baseline, {table: value}
        ("DLinear / ETTh1", .4275, {"Tab. 1": .411, "Tab. 12": .4197, "Tab. 13": .4216, "Tab. 14": .4197}),
        ("DLinear / ETTh2", .5004, {"Tab. 1": .363, "Tab. 12": .4225, "Tab. 13": .3989}),
        ("DLinear / Electricity", .2006, {"Tab. 1": .182, "Tab. 12": .1820, "Tab. 13": .1951}),
        ("PatchTST / ETTh1", .4366, {"Tab. 1": .409, "Tab. 14": .4174}),
    ]
    marks = {"Tab. 1": "o", "Tab. 12": "s", "Tab. 13": "D", "Tab. 14": "^"}
    fig, axes = plt.subplots(1, len(rows), figsize=(14.6 * CM, 4.6 * CM))
    for ax, (lab, base, vals) in zip(axes, rows):
        for i, (t, v) in enumerate(vals.items()):
            ax.scatter(i, v, marker=marks[t], s=36, color=LATENT, zorder=3)
        ax.axhline(base, color=OBS, ls="--", lw=2.4)
        ax.set_xticks(range(len(vals)), [t.replace("Tab. ", "") for t in vals])
        ax.set_xlim(-0.6, len(vals) - 0.4)
        lo = min(list(vals.values()) + [base]); hi = max(list(vals.values()) + [base])
        pad = (hi - lo) * 0.2 + 1e-3
        ax.set_ylim(lo - pad, hi + pad)
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
        ax.set_title(lab, fontsize=8.5)
    axes[0].set_ylabel("MSE + LatentTSF")
    fig.supxlabel("table in the paper", fontsize=8.5, y=0.02)
    handle = mpl.lines.Line2D([], [], ls="--", color=OBS, lw=2.4, label="baseline (same table)")
    fig.tight_layout(w_pad=0.5)
    fig.legend(handles=[handle], loc="upper center", bbox_to_anchor=(0.5, 0.0))
    save(fig, "table_consistency")


# =========================================================== figure 8 =======
@slide_text
def fig_published_vs_reported() -> None:
    """Paper's 'Original' baselines vs. numbers published by the backbone authors.

    Published (avg MSE over T in {96,192,336,720}, each with its own lookback):
      iTransformer (Liu et al., 2024, L=96):   ECL 0.178, Traffic 0.428
      PatchTST/64 (Nie et al., 2023, L=512):   ECL 0.159, Traffic 0.391
      DLinear (Zeng et al., 2023, L=336):      ECL 0.166, Traffic 0.434
    LatentTSF paper (Table 1, L=720): Original vs. w/ LatentTSF.
    """
    backbones = ["iTransformer", "PatchTST", "DLinear"]
    published = [.178, .428, .159, .391, .166, .434]
    original = [.268, .798, .389, .982, .201, .525]
    latent = [.194, .672, .207, .719, .182, .552]
    x = np.array([0, 1, 2.6, 3.6, 5.2, 6.2])
    w = 0.27
    fig, ax = plt.subplots(figsize=(11.0 * CM, 4.6 * CM))
    kw = dict(edgecolor="white", linewidth=0.8)
    ax.bar(x - w, published, w, color=THIRD, label="published", **kw)
    ax.bar(x, original, w, color=OBS, label="'Original' in paper", **kw)
    ax.bar(x + w, latent, w, color=LATENT, label="+ LatentTSF", **kw)
    ax.set_xticks(x, ["Electricity", "Traffic"] * 3, fontsize=8)
    ax.tick_params(axis="x", length=0)
    for k, b in enumerate(backbones):
        ax.text(x[2 * k] + 0.5, -0.13, b, ha="center", va="top", fontsize=9, fontweight="bold",
                transform=ax.get_xaxis_transform())
    ax.set_ylabel("MSE")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, handlelength=1.0, columnspacing=1.0)
    save(fig, "published_vs_reported")


# =========================================================== figure 9 =======
def fig_latent_structure() -> None:
    """Table 3 (= Table 11): effective rank and temporal transition consistency (TTC) of the raw
    observations vs. the LatentTSF latent states. CKA (latent only) is shown on the slide as text."""
    ds = ["ETTh1", "Electricity"]
    eff = {"ETTh1": (2.86, 3.36), "Electricity": (7.89, 34.90)}
    ttc = {"ETTh1": (0.913, 0.983), "Electricity": (0.894, 0.967)}
    x = np.arange(len(ds))
    w = 0.38
    with mpl.rc_context(RESULTS_RC):
        fig, axes = plt.subplots(1, 2, figsize=(15.2 * CM, 4.85 * CM))
        kw = dict(edgecolor="white", linewidth=0.8)
        for ax, vals, title, top in [(axes[0], eff, "effective rank", 40),
                                     (axes[1], ttc, "TTC (cosine)", 1.0)]:
            ax.bar(x - w / 2, [vals[d][0] for d in ds], w, color=OBS, label="observations", **kw)
            ax.bar(x + w / 2, [vals[d][1] for d in ds], w, color=LATENT, label="latent states", **kw)
            ax.set_xticks(x, ds)
            ax.tick_params(axis="x", length=0)
            ax.set_ylim(0, top)
            ax.set_ylabel(title)
            ax.set_xlabel("dataset")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.tight_layout(w_pad=1.0)
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2)
        save(fig, "latent_structure")


# ------------------------------------------------------------- motivation ---
# Illustrations with synthetic signals (not paper data) for the two "Why Latent Chaos?" slides.

def fig_system_view() -> None:
    """Two different hidden state trajectories (a circle and a figure-eight) share the first
    coordinate, so they project to the SAME observation x_t = h(s_t) + eps with h(s) = s_1:
    fitting x cannot identify the state dynamics."""
    rng = np.random.default_rng(0)
    t = np.arange(240)
    r = 1 + 0.25 * np.sin(2 * np.pi * t / 240)
    ang = 2 * np.pi * t / 24
    s_a = np.stack([r * np.cos(ang), r * np.sin(ang)])
    s_b = np.stack([r * np.cos(ang), 0.6 * np.sin(2 * ang)])
    x = s_a[0] + 0.08 * rng.standard_normal(t.size)

    fig, (a0, a1) = plt.subplots(1, 2, figsize=(13.0 * CM, 4.6 * CM),
                                 gridspec_kw={"width_ratios": [1, 1.9], "wspace": 0.45})
    n = 25  # one cycle keeps the direction readable
    for s, c, lab in ((s_a, LATENT, "state path A"), (s_b, OBS, "state path B")):
        a0.plot(s[0, :n], s[1, :n], color=c, lw=1.4, label=lab)
        for k in (2, 9, 16):
            a0.annotate("", xy=(s[0, k + 1], s[1, k + 1]), xytext=(s[0, k], s[1, k]),
                        arrowprops=dict(arrowstyle="-|>", color=c, lw=1.2, mutation_scale=9))
    a0.set_aspect("equal")
    a0.set_xlabel("$s_1$"); a0.set_ylabel("$s_2$")
    a0.set_title("hidden state $s_t$ (unobserved)")
    a0.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=1)
    a0.set_xticks([-1, 0, 1]); a0.set_yticks([-1, 0, 1])

    a1.plot(t[:120], x[:120], color=INK, lw=0.9, label="observed $x_t$")
    a1.plot(t[:120], s_a[0, :120], color=LATENT, lw=1.6, ls="-", label="$h(s_t)$, path A")
    a1.plot(t[:120], s_b[0, :120], color=OBS, lw=1.8, ls=(0, (3, 2)), label="$h(s_t)$, path B")
    a1.set_xlabel("time step $t$"); a1.set_ylabel("$x_t$")
    a1.set_title("observation $x_t = h(s_t) + \\varepsilon_t$, identical for A and B")
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3)
    save(fig, "motivation_system_view")


def fig_optimisation_view() -> None:
    """A forecast with coherent dynamics and the SAME errors shuffled in time:
    identical MSE (same multiset of errors), very different temporal structure."""
    rng = np.random.default_rng(1)
    t = np.arange(96)
    y = np.sin(2 * np.pi * t / 24) + 0.35 * np.sin(2 * np.pi * t / 8 + 0.6)
    err = 0.35 * np.sin(2 * np.pi * (t + 3) / 24) + 0.12          # smooth, structured error
    pred_a = y + err
    pred_b = y + rng.permutation(err)                               # same errors, shuffled in time
    mse = lambda p: float(np.mean((p - y) ** 2))
    assert abs(mse(pred_a) - mse(pred_b)) < 1e-12

    fig, ax = plt.subplots(figsize=(13.0 * CM, 4.6 * CM))
    ax.plot(t, y, color=INK, lw=1.2, label="target $x_t$")
    ax.plot(t, pred_a, color=LATENT, lw=1.6, label=f"forecast A: coherent dynamics (MSE {mse(pred_a):.3f})")
    ax.plot(t, pred_b, color=OBS, lw=1.8, label=f"forecast B: same errors, shuffled in time (MSE {mse(pred_b):.3f})")
    ax.set_xlabel("forecast step $t$"); ax.set_ylabel("value")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=1)
    save(fig, "motivation_optimisation_view")


# Real-data versions (ETTh1, z-scored with train statistics as in the authors' loader:
# train = first 12 x 30 x 24 hours, test starts after 16 months).
ETTH1 = Path(__file__).resolve().parents[2] / "Experiments" / "data" / "ETT-small" / "ETTh1.csv"


def _etth1():
    import pandas as pd
    df = pd.read_csv(ETTH1, parse_dates=["date"])
    n_tr = 12 * 30 * 24
    x = df.iloc[:, 1:].to_numpy(float)
    z = (x - x[:n_tr].mean(0)) / x[:n_tr].std(0)
    return df, z, n_tr


# Shared layout of the two real-data motivation figures (slides "Why Latent Chaos?"): same size, two equal panels.
REAL_FIGSIZE = (14.3 * CM, 5.0 * CM)
REAL_GRID = {"width_ratios": [1, 1], "wspace": 0.28}
REAL_MARGINS = dict(left=0.08, right=0.99, bottom=0.38, top=0.88)


@slide_text
def fig_system_view_real() -> None:
    """ETTh1: two days whose observed oil temperature (OT) curves nearly coincide while the six
    load channels (a proxy for the rest of the system state) differ strongly. The pair is found
    by search over all training-set days: OT RMSE < 0.12, maximal load RMSE / OT RMSE."""
    df, z, n_tr = _etth1()
    starts = [i for i in range(n_tr - 24) if df.date[i].hour == 0]
    ot = np.stack([z[i:i + 24, 6] for i in starts])
    load = np.stack([z[i:i + 24, :6] for i in starts])
    best = None
    for a in range(len(starts)):
        d_ot = np.sqrt(((ot - ot[a]) ** 2).mean(1))
        d_ld = np.sqrt(((load - load[a]) ** 2).mean((1, 2)))
        for b in range(a + 1, len(starts)):
            if d_ot[b] < 0.12 and (best is None or d_ld[b] / d_ot[b] > best[0]):
                best = (d_ld[b] / d_ot[b], a, b, d_ot[b], d_ld[b])
    _, a, b, d_ot, d_ld = best
    ia, ib = starts[a], starts[b]
    # PCA of the six load channels (fit on the training split) for a 2-D view of the "state"
    L = z[:n_tr, :6]
    _, _, vt = np.linalg.svd(L - L.mean(0), full_matrices=False)
    proj = lambda i: (z[i:i + 24, :6] - L.mean(0)) @ vt[:2].T
    la, lb = df.date[ia].strftime("%d %b %Y"), df.date[ib].strftime("%d %b %Y")

    fig, (a0, a1) = plt.subplots(1, 2, figsize=REAL_FIGSIZE, gridspec_kw=REAL_GRID)
    for i, c, lab in ((ia, LATENT, la), (ib, OBS, lb)):
        q = proj(i)
        a0.plot(q[:, 0], q[:, 1], color=c, lw=1.4, marker="o", ms=1.8, label=lab)
        a0.plot(q[0, 0], q[0, 1], marker="s", color=c, ms=4)
    a0.set_xlabel("load PC 1"); a0.set_ylabel("load PC 2")
    a0.set_title(f"state: 6 loads (PCA), RMSE {d_ld:.2f}")
    h = np.arange(24)
    a1.plot(h, z[ia:ia + 24, 6], color=LATENT, lw=1.6, label=la)
    a1.plot(h, z[ib:ib + 24, 6], color=OBS, lw=1.8, ls=(0, (3, 2)), label=lb)
    a1.set_xlabel("hour of day"); a1.set_ylabel("OT (z-score)")
    a1.set_title(f"observed OT, RMSE {d_ot:.2f}")
    a1.legend(loc="upper center", bbox_to_anchor=(-0.14, -0.3), ncol=2, frameon=False, columnspacing=1.5)
    fig.subplots_adjust(**REAL_MARGINS)
    save(fig, "motivation_system_view_real")


@slide_text
def fig_optimisation_view_real() -> None:
    """ETTh1 test split, OT, 96 h: forecast A = seasonal naive (value 24 h earlier);
    forecast B = the same errors, permuted in time -> identical MSE."""
    df, z, n_tr = _etth1()
    t0 = n_tr + 4 * 30 * 24
    while df.date[t0].hour != 0:
        t0 += 1
    y = z[t0:t0 + 96, 6]
    pred_a = z[t0 - 24:t0 + 72, 6]
    err = pred_a - y
    pred_b = y + np.random.default_rng(1).permutation(err)
    mse = lambda p: float(np.mean((p - y) ** 2))
    assert abs(mse(pred_a) - mse(pred_b)) < 1e-12
    t = np.arange(96)
    fig, (a0, a1) = plt.subplots(1, 2, figsize=REAL_FIGSIZE, gridspec_kw=REAL_GRID)
    # left: the per-step errors of A and B (same values, different order -> same MSE)
    a0.axhline(0, color=INK, lw=0.6)
    a0.plot(t, pred_a - y, color=LATENT, lw=1.4, label="A")
    a0.plot(t, pred_b - y, color=OBS, lw=1.6, label="B")
    a0.set_xlabel("forecast step $t$ (hours)"); a0.set_ylabel("error $\\hat{x}_t - x_t$")
    a0.set_title(f"errors, MSE {mse(pred_a):.3f} each")
    # right: target and both forecasts
    a1.plot(t, y, color=INK, lw=1.3, label="target (OT)")
    a1.plot(t, pred_a, color=LATENT, lw=1.6, label="A: seasonal naive")
    a1.plot(t, pred_b, color=OBS, lw=1.8, label="B: A's errors shuffled")
    a1.set_xlabel("forecast step $t$ (hours)"); a1.set_ylabel("OT (z-score)")
    a1.set_title("forecasts")
    a1.legend(loc="upper center", bbox_to_anchor=(-0.14, -0.3), ncol=3, frameon=False, columnspacing=1.5, handlelength=1.4)
    fig.subplots_adjust(**REAL_MARGINS)
    save(fig, "motivation_optimisation_view_real")


# ============================================================ add-on =======
# Our own runs (not the paper): Experiments/addon_vae_exp2/results/<data>_stage2_mse_mae.csv,
# seed 42, paper protocol; written by Experiments/addon_vae_exp2/summarize.py.
ADDON_RESULTS = Path(__file__).resolve().parents[2] / "Experiments" / "addon_vae_exp2" / "results"


def _addon_avg_mse(dataset: str) -> dict:
    """{(variant, model): MSE averaged over horizons}; a variant missing a horizon is left out."""
    import csv
    rows = list(csv.DictReader(open(ADDON_RESULTS / f"{dataset}_stage2_mse_mae.csv")))
    horizons = {(r["model"]): set() for r in rows}
    for r in rows:
        if r["variant"] == "Original":
            horizons[r["model"]].add(r["T"])
    out = {}
    for v in {r["variant"] for r in rows}:
        for m in horizons:
            vals = {r["T"]: float(r["mse"]) for r in rows if r["variant"] == v and r["model"] == m}
            if vals and set(vals) == horizons[m]:
                out[(v, m)] = float(np.mean(list(vals.values())))
    return out


@slide_text
def fig_vae_addon() -> None:
    """-dMSE (%) vs. the observation-space original, per dataset x backbone (MSE averaged over the
    horizons run): frozen AE of the paper, VAE with encode = posterior mean (exp1) and VAE with
    encode = posterior sample (exp2). Missing bar = variant not run there."""
    datasets = [("ETTh1", "ETTh1"), ("electricity", "Electricity"), ("traffic", "Traffic")]
    models = ["DLinear", "iTransformer"]
    variants = [("Frozen AE", "frozen AE (paper)", LATENT),
                ("VAE exp1", "VAE, posterior mean", THIRD),
                ("VAE exp2", "VAE, posterior sample", FOURTH)]
    groups, vals = [], {v: [] for v, _, _ in variants}
    for key, name in datasets:
        avg = _addon_avg_mse(key)
        for m in models:
            groups.append(f"{name}\n{m}")
            base = avg[("Original", m)]
            for v, _, _ in variants:
                vals[v].append(reduction(base, avg[(v, m)]) if (v, m) in avg else np.nan)
    x = np.arange(len(groups))
    w = 0.26
    fig, ax = plt.subplots(figsize=(FULL_W, FULL_H))
    for k, (v, lab, c) in enumerate(variants):
        ax.bar(x + (k - 1) * w, vals[v], w, color=c, label=lab, edgecolor="white", linewidth=0.8)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x, groups)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("$-\\Delta$MSE vs. original (%)")
    ax.legend(loc="upper left", handlelength=1.0, ncol=3, frameon=False)
    lo = np.nanmin([np.nanmin(vals[v]) for v, _, _ in variants])
    hi = np.nanmax([np.nanmax(vals[v]) for v, _, _ in variants])
    ax.set_ylim(min(-5, np.floor(lo / 5) * 5), np.ceil(hi / 5) * 5 + 8)
    save(fig, "vae_addon")


if __name__ == "__main__":
    fig_gain_heatmap()
    fig_gain_vs_horizon()
    fig_gain_vs_baseline_weakness()
    fig_decoupling()
    fig_robustness()
    fig_ae_ablation()
    fig_table_consistency()
    fig_published_vs_reported()
    fig_latent_structure()
    fig_latent_dim()
    fig_perceptual_sensitivity()
    fig_pred_align()
    fig_system_view()
    fig_optimisation_view()
    fig_system_view_real()
    fig_optimisation_view_real()
    fig_vae_addon()

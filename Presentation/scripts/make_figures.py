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
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import spearmanr

OUT = Path(__file__).resolve().parents[1] / "figures" / "generated"
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- style -----
BLUE = "#334A9B"      # UniFR blue (sampled from the template wordmark)
ORANGE = "#D2632B"    # accent used for observation-space baselines
GREY = "#8A8F98"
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
    "axes.edgecolor": "#B8BCC4",
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#E3E6EC",
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

DATASETS = ["ETTm1", "ETTm2", "ETTh1", "ETTh2", "Traffic", "Electricity"]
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


def save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


# =========================================================== figure 1 =======
def fig_gain_heatmap() -> None:
    """% MSE change (LatentTSF vs. original) per dataset x backbone, Table 1."""
    M = np.array([[pct(T1[d][b][1], T1[d][b][0]) for b in BACKBONES] for d in DATASETS])
    cmap = LinearSegmentedColormap.from_list("bwo", [BLUE, "#FFFFFF", ORANGE])
    lim = 50
    fig, ax = plt.subplots(figsize=(8.6 * CM, 5.6 * CM))
    ax.grid(False)
    im = ax.imshow(M, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(len(BACKBONES)), BACKBONES, rotation=30, ha="right")
    ax.set_yticks(range(len(DATASETS)), DATASETS)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            ax.text(j, i, f"{v:+.0f}", ha="center", va="center", fontsize=6.8,
                    color="white" if abs(v) > 25 else INK)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("MSE change (%)  (blue = better)")
    cb.outline.set_visible(False)
    save(fig, "gain_heatmap")


# =========================================================== figure 2 =======
def fig_gain_vs_horizon() -> None:
    """Median % MSE change across the six backbones, per horizon, Table 7."""
    fig, ax = plt.subplots(figsize=(6.6 * CM, 5.0 * CM))
    styles = {"ETTm1": ":", "ETTm2": ":", "ETTh1": "--", "ETTh2": "--",
              "Traffic": "-", "Electricity": "-"}
    shades = {"ETTm1": "#9AA6CF", "ETTm2": "#6F7FBE", "ETTh1": "#9AA6CF",
              "ETTh2": "#6F7FBE", "Traffic": ORANGE, "Electricity": BLUE}
    for d in DATASETS:
        med = [np.median([pct(T7[d][b][h][1], T7[d][b][h][0]) for b in BACKBONES])
               for h in range(4)]
        ax.plot(HORIZONS, med, styles[d], marker="o", ms=3, lw=1.4,
                color=shades[d], label=d)
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_xscale("log", base=2)
    ax.set_xticks(HORIZONS, [str(h) for h in HORIZONS])
    ax.minorticks_off()
    ax.set_xlabel("Forecast horizon T")
    ax.set_ylabel("Median MSE change (%)")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.24), handlelength=1.8, columnspacing=0.8)
    save(fig, "gain_vs_horizon")


# =========================================================== figure 3 =======
def fig_gain_vs_baseline_weakness() -> None:
    """Gain vs. how far the baseline is from the best baseline on that dataset."""
    xs, ys, labels = [], [], []
    for d in DATASETS:
        best = min(T1[d][b][0] for b in BACKBONES)
        for b in BACKBONES:
            o, l = T1[d][b]
            xs.append(pct(o, best))
            ys.append(pct(l, o))
            labels.append((d, b))
    rho, p = spearmanr(xs, ys)
    fig, ax = plt.subplots(figsize=(7.0 * CM, 5.0 * CM))
    ax.scatter(xs, ys, s=14, color=BLUE, alpha=0.85, edgecolor="white", lw=0.4, zorder=3)
    callouts = {("TimeXer", "Traffic"): (-30, 18), ("PatchTST", "Electricity"): (-62, 2),
                ("PatchTST", "Traffic"): (-30, 9), ("iTransformer", "Traffic"): (5, 3)}
    for (d, b), x, y in zip(labels, xs, ys):
        if (b, d) in callouts:
            ax.annotate(f"{b} / {d}", (x, y), xytext=callouts[(b, d)], ha="right" if callouts[(b, d)][0] < -40 else "left",
                        textcoords="offset points", fontsize=6, color=INK,
                        arrowprops=dict(arrowstyle="-", color=GREY, lw=0.5, shrinkA=1, shrinkB=2))
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_xlabel("Baseline MSE above best baseline (%)")
    ax.set_ylabel("MSE change with LatentTSF (%)")
    ax.set_title(f"Spearman $\\rho$ = {rho:.2f} (n = {len(xs)})", loc="left", color=INK)
    save(fig, "gain_vs_baseline_weakness")
    print(f"   spearman rho={rho:.3f} p={p:.2g}")


# =========================================================== figure 4 =======
def fig_decoupling() -> None:
    """Table 12: DLinear, MSE averaged over 4 horizons, relative to baseline (d)."""
    ds = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Electricity"]
    a = [.4197, .4225, .3543, .2582, .1820]   # (a) full LatentTSF
    b = [.4222, .4311, .3562, .2634, .1830]   # (b) w/o L_Align
    c = [.4274, .5063, .3548, .2595, .1960]   # (c) DLinear + L_Align on observations
    d = [.4275, .5004, .3578, .2661, .2006]   # (d) DLinear baseline
    rel = lambda v: [pct(x, y) for x, y in zip(v, d)]
    x = np.arange(len(ds))
    w = 0.26
    fig, ax = plt.subplots(figsize=(8.0 * CM, 4.8 * CM))
    ax.bar(x - w, rel(a), w, color=BLUE, label="(a) latent: Pred + Align")
    ax.bar(x, rel(b), w, color="#8E9BCF", label="(b) latent: Pred only")
    ax.bar(x + w, rel(c), w, color=ORANGE, label="(c) observation: + Align")
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_xticks(x, ds)
    ax.set_ylabel("MSE vs. DLinear (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    save(fig, "decoupling")


# =========================================================== figure 5 =======
def fig_robustness() -> None:
    """Table 14: ETTh1, MSE averaged over horizons, under input corruption."""
    noise = [0, 0.1, 0.2, 0.5]
    miss = [0, 10, 20, 30]
    data = {
        "noise": {"DLinear": ([.4275, .4279, .4291, .4379], [.4197, .4202, .4218, .4323]),
                  "PatchTST": ([.4366, .4374, .4401, .4624], [.4174, .4171, .4170, .4266])},
        "miss": {"DLinear": ([.4275, .4453, .4713, .5125], [.4197, .4369, .4635, .5057]),
                 "PatchTST": ([.4366, .4490, .4698, .5044], [.4174, .4261, .4443, .4761])},
    }
    fig, axes = plt.subplots(1, 2, figsize=(13.0 * CM, 4.6 * CM), sharey=True)
    for ax, key, xv, xl in [(axes[0], "noise", noise, "Gaussian noise std $\\sigma$"),
                            (axes[1], "miss", miss, "Missing values (%)")]:
        for bb, mk in [("DLinear", "o"), ("PatchTST", "s")]:
            o, l = data[key][bb]
            ax.plot(xv, o, "--", marker=mk, ms=3.2, color=ORANGE, lw=1.3, label=f"{bb} original")
            ax.plot(xv, l, "-", marker=mk, ms=3.2, color=BLUE, lw=1.3, label=f"{bb} + LatentTSF")
        ax.set_xlabel(xl)
    axes[0].set_ylabel("ETTh1 MSE (avg. over T)")
    axes[1].legend(loc="upper left", ncol=1, fontsize=6.5)
    save(fig, "robustness")


# =========================================================== figure 6 =======
def fig_ae_ablation() -> None:
    """Tables 2, 8, 9, 10: avg MSE for AE variants (best cell of each grid)."""
    settings = ["iTransformer\nElectricity", "iTransformer\nETTh1",
                "DLinear\nElectricity", "DLinear\nETTh1"]
    original = [.268, .485, .201, .428]            # Table 1 'Original'
    default = [.194, .441, .182, .411]             # frozen AE, latent losses only
    best_ft = [.297, .660, .265, .623]             # pre-trained AE + L_Perc, best LR cell
    best_scratch = [.351, .832, .325, .700]        # 2-layer MLP from scratch, best cell
    x = np.arange(len(settings))
    w = 0.2
    fig, ax = plt.subplots(figsize=(10.5 * CM, 4.9 * CM))
    ax.bar(x - 1.5 * w, original, w, color=ORANGE, label="Original (observation space)")
    ax.bar(x - 0.5 * w, default, w, color=BLUE, label="LatentTSF: frozen AE (default)")
    ax.bar(x + 0.5 * w, best_ft, w, color="#8E9BCF", label="+ $\\mathcal{L}_{Perc}$, pre-trained AE (best LR cell)")
    ax.bar(x + 1.5 * w, best_scratch, w, color="#C9CEDD", label="+ $\\mathcal{L}_{Perc}$, AE from scratch (best LR cell)")
    ax.set_xticks(x, settings)
    ax.set_ylabel("MSE (avg. over T)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=6.3, ncol=2)
    ax.set_ylim(0, 0.9)
    save(fig, "ae_ablation")


# =========================================================== figure 7 =======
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
    fig, axes = plt.subplots(1, len(rows), figsize=(13.6 * CM, 4.4 * CM))
    for ax, (lab, base, vals) in zip(axes, rows):
        for i, (t, v) in enumerate(vals.items()):
            ax.scatter(i, v, marker=marks[t], s=22, color=BLUE, zorder=3)
            ax.annotate(f"{v:.3f}", (i, v), xytext=(0, 5), textcoords="offset points",
                        ha="center", fontsize=6)
        ax.axhline(base, color=ORANGE, ls="--", lw=1.1)
        ax.set_xticks(range(len(vals)), list(vals.keys()), rotation=35, ha="right")
        ax.set_xlim(-0.6, len(vals) - 0.4)
        lo = min(list(vals.values()) + [base]); hi = max(list(vals.values()) + [base])
        pad = (hi - lo) * 0.25 + 1e-3
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(lab, fontsize=7)
    axes[0].set_ylabel("MSE w/ LatentTSF")
    handle = mpl.lines.Line2D([], [], ls="--", color=ORANGE, label="observation-space baseline (same table)")
    fig.legend(handles=[handle], loc="lower center", bbox_to_anchor=(0.5, -0.08), fontsize=6.5)
    fig.tight_layout(w_pad=0.6)
    save(fig, "table_consistency")


# =========================================================== figure 8 =======
def fig_published_vs_reported() -> None:
    """Paper's 'Original' baselines vs. numbers published by the backbone authors.

    Published (avg MSE over T in {96,192,336,720}, each with its own lookback):
      iTransformer (Liu et al., 2024, L=96):   ECL 0.178, Traffic 0.428
      PatchTST/64 (Nie et al., 2023, L=512):   ECL 0.159, Traffic 0.391
      DLinear (Zeng et al., 2023, L=336):      ECL 0.166, Traffic 0.434
    LatentTSF paper (Table 1, L=720): Original vs. w/ LatentTSF.
    """
    labels = ["iTransformer\nElectricity", "iTransformer\nTraffic", "PatchTST\nElectricity",
              "PatchTST\nTraffic", "DLinear\nElectricity", "DLinear\nTraffic"]
    published = [.178, .428, .159, .391, .166, .434]
    original = [.268, .798, .389, .982, .201, .525]
    latent = [.194, .672, .207, .719, .182, .552]
    x = np.arange(len(labels))
    w = 0.27
    fig, ax = plt.subplots(figsize=(13.4 * CM, 4.7 * CM))
    ax.bar(x - w, published, w, color=GREY, label="Published by backbone authors")
    ax.bar(x, original, w, color=ORANGE, label="'Original' in LatentTSF paper")
    ax.bar(x + w, latent, w, color=BLUE, label="w/ LatentTSF")
    ax.set_xticks(x, labels)
    ax.set_ylabel("MSE (avg. over T)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3)
    ax.set_ylim(0, 1.05)
    save(fig, "published_vs_reported")


if __name__ == "__main__":
    fig_gain_heatmap()
    fig_gain_vs_horizon()
    fig_gain_vs_baseline_weakness()
    fig_decoupling()
    fig_robustness()
    fig_ae_ablation()
    fig_table_consistency()
    fig_published_vs_reported()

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
    for s, c, lab in ((s_a, BLUE, "state path A"), (s_b, ORANGE, "state path B")):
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
    a1.plot(t[:120], s_a[0, :120], color=BLUE, lw=1.6, ls="-", label="$h(s_t)$, path A")
    a1.plot(t[:120], s_b[0, :120], color=ORANGE, lw=1.2, ls=(0, (3, 2)), label="$h(s_t)$, path B")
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
    ax.plot(t, pred_a, color=BLUE, lw=1.6, label=f"forecast A: coherent dynamics (MSE {mse(pred_a):.3f})")
    ax.plot(t, pred_b, color=ORANGE, lw=1.1, label=f"forecast B: same errors, shuffled in time (MSE {mse(pred_b):.3f})")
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
REAL_FIGSIZE = (16.0 * CM, 4.6 * CM)
REAL_GRID = {"width_ratios": [1, 1], "wspace": 0.28}
REAL_MARGINS = dict(left=0.07, right=0.99, bottom=0.33, top=0.9)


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
    for i, c, lab in ((ia, BLUE, la), (ib, ORANGE, lb)):
        q = proj(i)
        a0.plot(q[:, 0], q[:, 1], color=c, lw=1.4, marker="o", ms=1.8, label=lab)
        a0.plot(q[0, 0], q[0, 1], marker="s", color=c, ms=4)
    a0.set_xlabel("load PC 1"); a0.set_ylabel("load PC 2")
    a0.set_title(f"6 load channels (PCA), RMSE {d_ld:.2f}")
    h = np.arange(24)
    a1.plot(h, z[ia:ia + 24, 6], color=BLUE, lw=1.6, label=la)
    a1.plot(h, z[ib:ib + 24, 6], color=ORANGE, lw=1.2, ls=(0, (3, 2)), label=lb)
    a1.set_xlabel("hour of day"); a1.set_ylabel("OT (z-score)")
    a1.set_title(f"observed oil temperature OT, RMSE {d_ot:.2f}")
    a1.legend(loc="upper center", bbox_to_anchor=(-0.14, -0.3), ncol=2, frameon=False, columnspacing=1.5)
    fig.subplots_adjust(**REAL_MARGINS)
    save(fig, "motivation_system_view_real")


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
    a0.plot(t, pred_a - y, color=BLUE, lw=1.4, label="A")
    a0.plot(t, pred_b - y, color=ORANGE, lw=1.0, label="B")
    a0.set_xlabel("forecast step $t$ (hours)"); a0.set_ylabel("error $\\hat{x}_t - x_t$")
    a0.set_title(f"errors: same values, MSE {mse(pred_a):.3f} each")
    # right: target and both forecasts
    a1.plot(t, y, color=INK, lw=1.3, label="target (OT)")
    a1.plot(t, pred_a, color=BLUE, lw=1.6, label="A: seasonal naive (24 h earlier)")
    a1.plot(t, pred_b, color=ORANGE, lw=1.1, label="B: errors of A, shuffled in time")
    a1.set_xlabel("forecast step $t$ (hours)"); a1.set_ylabel("OT (z-score)")
    a1.set_title(f"ETTh1 test split, from {df.date[t0]:%d %b %Y}")
    a1.legend(loc="upper center", bbox_to_anchor=(-0.14, -0.3), ncol=3, frameon=False, columnspacing=1.5, handlelength=1.4)
    fig.subplots_adjust(**REAL_MARGINS)
    save(fig, "motivation_optimisation_view_real")


if __name__ == "__main__":
    fig_gain_heatmap()
    fig_gain_vs_horizon()
    fig_gain_vs_baseline_weakness()
    fig_decoupling()
    fig_robustness()
    fig_ae_ablation()
    fig_table_consistency()
    fig_published_vs_reported()
    fig_system_view()
    fig_optimisation_view()
    fig_system_view_real()
    fig_optimisation_view_real()

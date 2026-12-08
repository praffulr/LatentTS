"""Charts for the two "Why Latent Chaos?" slides (sections/01_motivation.tex).

    motivation_system_view_real.pdf        system view       (used on the slide, ETTh1)
    motivation_optimisation_view_real.pdf  optimisation view (used on the slide, ETTh1)
    motivation_system_view.pdf             synthetic version of the system view (not on a slide)
    motivation_optimisation_view.pdf       synthetic version of the optimisation view (not on a slide)

Data: Presentation/data/ETTh1.csv (unchanged copy of ETDataset, see data/README.md), so the
Presentation folder is self-contained. Deterministic (fixed seeds), output in figures/generated/.
Shares the plot style (viridis colours, fonts, sizes) with make_figures.py. Run from Presentation/:

    conda activate latentts_env          # numpy, matplotlib, pandas
    python scripts/make_motivation_figures.py      # or: make motivation-figures
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from make_figures import CM, INK, LATENT, OBS, save, slide_text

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
ETTH1 = Path(__file__).resolve().parents[1] / "data" / "ETTh1.csv"   # Presentation/data/ETTh1.csv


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


def main() -> None:
    fig_system_view()
    fig_optimisation_view()
    fig_system_view_real()
    fig_optimisation_view_real()


if __name__ == "__main__":
    main()

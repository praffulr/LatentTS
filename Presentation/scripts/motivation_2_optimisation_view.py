"""Two "Optimisation view" slides (sections/01_motivation.tex). Our own analysis of ETTh1, not a paper result.

Claim: a point-wise loss (MSE) does not see the order of the errors in time.
Target:       OT over 96 hours of the test split, starting at the first midnight 4 months into it.
Prediction A: seasonal naive (the value 24 h earlier).
Prediction B: target + A's errors in a random order (seed 1), so A and B have exactly the same MSE.
Each figure: Prediction A (top), Prediction B (bottom), same size and margins as the system-view figure.
Output: figures/generated/motivation_2_optimisation_view_errors.pdf     per-step errors (first slide)
        figures/generated/motivation_2_optimisation_view_forecasts.pdf  target with each prediction (second slide)
"""
import matplotlib.pyplot as plt
import numpy as np

import _etth1
from _style import CM, INK, LATENT, OBS, save

HORIZON = 96


def main() -> None:
    dates, z = _etth1.load()
    t0 = _etth1.N_TRAIN + 4 * 30 * 24          # 16 months in = 4 months into the test split
    while dates[t0].hour != 0:
        t0 += 1
    target = z[t0:t0 + HORIZON, _etth1.OT]
    err_a = z[t0 - 24:t0 + HORIZON - 24, _etth1.OT] - target
    err_b = np.random.default_rng(1).permutation(err_a)
    mse = float(np.mean(err_a ** 2))
    assert np.isclose(mse, np.mean(err_b ** 2))

    t = np.arange(HORIZON)
    rows = [("Prediction A", err_a, LATENT), ("Prediction B (errors of A, shuffled)", err_b, OBS)]

    fig, axes = two_rows()
    for ax, (name, err, colour) in zip(axes, rows):
        ax.axhline(0, color=INK, lw=0.6)
        ax.plot(t, err, color=colour, lw=1.5)
        ax.set(title=f"{name}: errors (MSE {mse:.3f})", ylabel="error")
    save(fig, "_errors")

    fig, axes = two_rows()
    for ax, (name, err, colour) in zip(axes, rows):
        ax.plot(t, target, color=INK, lw=1.3)
        ax.plot(t, target + err, color=colour, lw=1.6)
        ax.set(title=f"target (black) vs. {name}", ylabel="OT (z-score)")
    save(fig, "_forecasts")


def two_rows():
    """Prediction A above Prediction B, shared axes, same width and margins as the system-view figure."""
    fig, axes = plt.subplots(2, 1, figsize=(_etth1.FIGSIZE[0], 5.6 * CM), sharex=True, sharey=True)
    fig.subplots_adjust(left=_etth1.MARGINS["left"], right=_etth1.MARGINS["right"], hspace=0.45, bottom=0.15, top=0.92)
    axes[1].set_xlabel("forecast step $t$ (hours)")
    return fig, axes

if __name__ == "__main__":
    main()

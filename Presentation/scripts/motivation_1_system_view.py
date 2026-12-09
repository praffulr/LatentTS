"""Slide "System view" (sections/01_motivation.tex). Our own analysis of ETTh1, not a paper result.

Claim: the same observation can come from very different system states.
Search: over all pairs of training-set days (00:00-23:00), keep pairs whose observed oil temperature (OT)
curves are close (RMSE < 0.12 in z-score units); pick the pair with the largest ratio
load RMSE / OT RMSE. The six load channels stand in for the rest of the system state.
Left panel:  the two days' OT curves (what is observed), labelled Obs A / Obs B.
Right panel: the two days' load trajectories, projected on the first two principal components
             of the six loads (PCA fitted on the training split); square = 00:00.
Output: figures/generated/motivation_1_system_view.pdf
"""
import matplotlib.pyplot as plt
import numpy as np

import _etth1
from _style import LATENT, OBS, save

OT_MAX_RMSE = 0.12


def find_day_pair(dates, z):
    """Returns (start_a, start_b, ot_rmse, load_rmse) of the selected pair of days."""
    starts = [i for i in range(_etth1.N_TRAIN - 24) if dates[i].hour == 0]
    ot = np.stack([z[i:i + 24, _etth1.OT] for i in starts])
    load = np.stack([z[i:i + 24, :6] for i in starts])
    best = None   # (ratio, a, b, ot_rmse, load_rmse)
    for a in range(len(starts)):
        ot_rmse = np.sqrt(((ot - ot[a]) ** 2).mean(1))
        load_rmse = np.sqrt(((load - load[a]) ** 2).mean((1, 2)))
        for b in range(a + 1, len(starts)):
            if ot_rmse[b] < OT_MAX_RMSE and (best is None or load_rmse[b] / ot_rmse[b] > best[0]):
                best = (load_rmse[b] / ot_rmse[b], a, b, ot_rmse[b], load_rmse[b])
    _, a, b, ot_rmse, load_rmse = best
    return starts[a], starts[b], ot_rmse, load_rmse


def main() -> None:
    dates, z = _etth1.load()
    ia, ib, ot_rmse, load_rmse = find_day_pair(dates, z)
    train_loads = z[:_etth1.N_TRAIN, :6]
    mean = train_loads.mean(0)
    _, _, vt = np.linalg.svd(train_loads - mean, full_matrices=False)
    pcs = lambda i: (z[i:i + 24, :6] - mean) @ vt[:2].T

    fig, (right, left) = plt.subplots(1, 2, figsize=_etth1.FIGSIZE, gridspec_kw=_etth1.GRID)
    hours = np.arange(24)
    for i, colour, lw, ls, label in ((ia, LATENT, 1.6, "-", "Obs A"), (ib, OBS, 1.8, (0, (3, 2)), "Obs B")):
        q = pcs(i)
        left.plot(q[:, 0], q[:, 1], color=colour, lw=1.4, marker="o", ms=1.8)
        left.plot(q[0, 0], q[0, 1], marker="s", color=colour, ms=4)
        right.plot(hours, z[i:i + 24, _etth1.OT], color=colour, lw=lw, ls=ls, label=label)
    left.set(xlabel="load PC 1", ylabel="load PC 2", title=f"state: 6 loads (PCA), RMSE {load_rmse:.2f}")
    right.set(xlabel="hour of day", ylabel="OT (z-score)", title=f"observed OT, RMSE {ot_rmse:.2f}")
    right.legend(loc="upper center", bbox_to_anchor=(1.14, -0.3), ncol=2, columnspacing=1.5)
    fig.subplots_adjust(**_etth1.MARGINS)
    save(fig)


if __name__ == "__main__":
    main()

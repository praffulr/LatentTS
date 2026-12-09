"""Fourth "System view" slide (sections/01_motivation.tex). Our own analysis of ETTh1, not a paper result.

Claim: the same observation can come from very different system states. Unlike motivation_1_system_view.py
(1 observed channel vs. the 6 others), the observation here is a part of the state: 3 observed channels vs. all 7,
the observed ones included, both measured with the same RMSE per value (z-score units).
Observed:  OBSERVED = OT, HUFL, MUFL. Among the 3-channel subsets that contain OT, this one gives the clearest pair;
           the 2-channel subsets OT + HUFL and OT + MUFL select the same two days.
Search:    over all pairs of training-set days (00:00-23:00), keep pairs whose observed channels are close
           (RMSE < OBS_MAX_RMSE); pick the pair with the largest ratio RMSE(all 7) / RMSE(observed).
           Result: 2016-10-10 (A) and 2016-11-13 (B); most of the 7-channel distance comes from HULL and LULL,
           which sit at a different level on the two days.
Left panel:  the observed channels of both days, one trace per channel (shifted apart; same z-score scale).
Right panel: both days in all 7 channels, projected on the first two principal components of the 48 hourly states of
             the two days (one dot per hour, shaded convex hull per day);
             day A blue, day B green in both panels, as Prediction A / B on the optimisation-view slides. Fitted on the two days, not on the
             training split: a training-split PCA keeps the year's main variation (daily cycle, season) and kept only
             38 % of the A-B distance; this one keeps 99 %. An orthogonal projection can only shrink distances, so the
             gap seen is a lower bound on the 7-channel gap. PC 1 here is mostly LULL, then HULL and LUFL.
Same size, margins and legend place as the other system-view figures.
Output: figures/generated/motivation_1d_system_view_subset.pdf
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import _etth1
from _style import LATENT, LATENT_LIGHT, OBS, OBS_LIGHT, save

CHANNELS = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]   # column order of _etth1.load()
OBSERVED = ["OT", "MUFL", "HUFL"]                                    # bottom to top in the left panel
OBS_MAX_RMSE = 0.15
TRACE_GAP = 1.6                                                       # vertical shift between traces (z-score units)
STYLES = (("Day A", "-", LATENT, LATENT_LIGHT), ("Day B", "-", OBS, OBS_LIGHT))   # as Prediction A / B (motivation_2_*)


def convex_hull(p):
    """Corners of the convex hull of 2-D points p, in order (monotone chain)."""
    p = sorted(map(tuple, p))
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    def half(points):
        h = []
        for q in points:
            while len(h) >= 2 and cross(h[-2], h[-1], q) <= 0:
                h.pop()
            h.append(q)
        return h[:-1]
    return np.array(half(p) + half(p[::-1]))


def find_day_pair(dates, z, cols):
    """Returns (start_a, start_b, obs_rmse, all_rmse) of the selected pair of days."""
    starts = [i for i in range(_etth1.N_TRAIN - 24) if dates[i].hour == 0]
    days = np.stack([z[i:i + 24] for i in starts])                  # (days, 24 hours, 7 channels)
    obs = days[:, :, cols]
    best = None   # (ratio, a, b, obs_rmse, all_rmse)
    for a in range(len(starts)):
        obs_rmse = np.sqrt(((obs - obs[a]) ** 2).mean((1, 2)))
        all_rmse = np.sqrt(((days - days[a]) ** 2).mean((1, 2)))
        b = np.where((obs_rmse < OBS_MAX_RMSE) & (obs_rmse > 0) & (np.arange(len(starts)) > a))[0]
        if len(b):
            j = b[np.argmax(all_rmse[b] / obs_rmse[b])]
            if best is None or all_rmse[j] / obs_rmse[j] > best[0]:
                best = (all_rmse[j] / obs_rmse[j], a, j, obs_rmse[j], all_rmse[j])
    _, a, b, obs_rmse, all_rmse = best
    return starts[a], starts[b], obs_rmse, all_rmse


def main() -> None:
    dates, z = _etth1.load()
    cols = [CHANNELS.index(c) for c in OBSERVED]
    ia, ib, obs_rmse, all_rmse = find_day_pair(dates, z, cols)
    both = np.vstack([z[ia:ia + 24], z[ib:ib + 24]])                # the 48 hourly 7-channel states
    mean = both.mean(0)
    _, sv, vt = np.linalg.svd(both - mean, full_matrices=False)
    pcs = lambda i: (z[i:i + 24] - mean) @ vt[:2].T
    gap = z[ia:ia + 24] - z[ib:ib + 24]
    kept = np.linalg.norm(gap @ vt[:2].T, axis=1).mean() / np.linalg.norm(gap, axis=1).mean()

    fig, (obs, state) = plt.subplots(1, 2, figsize=_etth1.FIGSIZE, gridspec_kw=_etth1.GRID)
    hours = np.arange(24)
    for i, (_, ls, colour, light) in zip((ia, ib), STYLES):
        for k, c in enumerate(cols):
            obs.plot(hours, z[i:i + 24, c] + k * TRACE_GAP, color=colour, lw=1.6, ls=ls)
        q = pcs(i)
        hull = convex_hull(q)
        state.fill(hull[:, 0], hull[:, 1], facecolor=light, edgecolor=colour, lw=1.2, ls=ls, zorder=1)
        state.plot(q[:, 0], q[:, 1], "o", color=colour, ms=3, zorder=2)
    # shown as 'Channel 1-3' (top to bottom = HUFL, MUFL, OT)
    obs.set_yticks([k * TRACE_GAP for k in range(len(cols))], [f"Channel {len(cols) - k}" for k in range(len(cols))])
    obs.set(xlabel="hour of day", title=f"observed: {len(cols)} channels, RMSE {obs_rmse:.2f}")
    state.set(xlabel="PC 1", ylabel="PC 2", title=f"state: all 7 channels (PCA), RMSE {all_rmse:.2f}")

    handles = [Line2D([], [], color=colour, lw=1.6, ls=ls) for _, ls, colour, _ in STYLES]
    obs.legend(handles, [s[0] for s in STYLES], loc="upper center", bbox_to_anchor=(1.14, -0.3), ncol=2, columnspacing=1.5)
    fig.subplots_adjust(**_etth1.MARGINS)
    save(fig)
    print(f"A {dates[ia].date()}  B {dates[ib].date()}  observed RMSE {obs_rmse:.3f}  all-7 RMSE {all_rmse:.3f}  "
          f"PC 1+2: {100 * (sv[:2] ** 2).sum() / (sv ** 2).sum():.0f} % of the two days' variance, "
          f"{100 * kept:.0f} % of the A-B distance")


if __name__ == "__main__":
    main()

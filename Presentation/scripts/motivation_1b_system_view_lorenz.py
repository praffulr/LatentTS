"""Second "System view" slide (sections/01_motivation.tex). Our own illustration on a synthetic system, not a paper result.

Claim: an observation is a low-dimensional projection of the system state, so one observed value can belong
to very different states, which then have different futures.
System: Lorenz equations (sigma 10, rho 28, beta 8/3), state s = (x, y, z), only x is observed.
Integration: RK4, step 0.01, from (1, 1, 1); the first 20 time units are dropped, then 60 are kept.
Choice of A and B: over all pairs of samples at least 2 time units apart with the same observed value
(|x_A - x_B| < 0.05) and the same trend (x rising at both), the pair with the largest state distance.
Left panel:  observed x around A and B, aligned at "now" (same value there), solid = A, dashed = B.
Right panel: the state in the x-z plane (light blue = attractor); the same two stretches; A and B sit on the
             same vertical line x = x_A, i.e. the projection onto the x axis cannot tell them apart.
Same size, margins and legend place as the ETTh1 system-view figure (motivation_1_system_view.py).
Output: figures/generated/motivation_1b_system_view_lorenz.pdf
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import _etth1
from _style import INK, LATENT, LATENT_LIGHT, OBS, save

SIGMA, RHO, BETA = 10.0, 28.0, 8.0 / 3.0
DT, BURN_IN, KEEP = 0.01, 20.0, 60.0
X_TOL, MIN_GAP = 0.05, 2.0
PAST, FUTURE = 0.25, 0.75            # time shown before and after "now" (time units)


def lorenz(s):
    x, y, z = s
    return np.array([SIGMA * (y - x), x * (RHO - z) - y, x * y - BETA * z])


def trajectory():
    """States sampled every DT over KEEP time units, after BURN_IN; shape (n, 3)."""
    s = np.array([1.0, 1.0, 1.0])
    out = []
    for k in range(int((BURN_IN + KEEP) / DT)):
        k1 = lorenz(s); k2 = lorenz(s + DT / 2 * k1); k3 = lorenz(s + DT / 2 * k2); k4 = lorenz(s + DT * k3)
        s = s + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if k * DT >= BURN_IN:
            out.append(s)
    return np.array(out)


def find_pair(states):
    """Indices (a, b) of the selected pair, see the module docstring."""
    x = states[:, 0]
    rising = np.gradient(x) > 0
    lo, hi = int(PAST / DT), len(x) - int(FUTURE / DT) - 1
    best = None   # (distance, a, b)
    for a in range(lo, hi):
        if not rising[a]:
            continue
        b = np.arange(a + int(MIN_GAP / DT), hi)
        b = b[rising[b] & (np.abs(x[b] - x[a]) < X_TOL)]
        if len(b):
            d = np.linalg.norm(states[b] - states[a], axis=1)
            if best is None or d.max() > best[0]:
                best = (d.max(), a, int(b[d.argmax()]))
    return best[1], best[2]


def main() -> None:
    states = trajectory()
    a, b = find_pair(states)
    dist = np.linalg.norm(states[a] - states[b])
    lo, hi = int(PAST / DT), int(FUTURE / DT)
    tau = np.arange(-lo, hi + 1) * DT
    styles = (("A", a, "-", "o"), ("B", b, (0, (3, 2)), "s"))

    fig, (obs, state) = plt.subplots(1, 2, figsize=_etth1.FIGSIZE, gridspec_kw=_etth1.GRID)

    # observation: x around A and B, aligned at "now"
    obs.axvline(0, color=INK, lw=0.6)
    obs.text(0, 1.0, " now", transform=obs.get_xaxis_transform(), ha="left", va="top", color=INK, fontsize=8.5)
    for name, i, ls, mk in styles:
        obs.plot(tau, states[i - lo:i + hi + 1, 0], color=OBS, lw=1.8, ls=ls)
        obs.plot(0, states[i, 0], marker=mk, color=INK, ms=4.5, ls="none")
    obs.set(xlabel="time relative to now", ylabel="observed $x$",
            title=f"observed: $x$ (A: {states[a, 0]:.2f}, B: {states[b, 0]:.2f})")

    # state: x-z plane, attractor in the background
    state.plot(states[:, 0], states[:, 2], color=LATENT_LIGHT, lw=0.4)
    state.axvline(states[a, 0], color=INK, lw=0.6, ls=(0, (1, 2)))
    for name, i, ls, mk in styles:
        state.plot(states[i - lo:i + hi + 1, 0], states[i - lo:i + hi + 1, 2], color=LATENT, lw=1.8, ls=ls)
        state.plot(states[i, 0], states[i, 2], marker=mk, color=INK, ms=4.5, ls="none")
    state.set(xlabel="$x$ (observed)", ylabel="$z$ (hidden)",
              title=f"state: $(x, y, z)$, distance A$-$B {dist:.1f}")

    handles = [Line2D([], [], color=INK, lw=1.6, ls=ls, marker=mk, ms=4.5) for _, _, ls, mk in styles]
    obs.legend(handles, ["A", "B"], loc="upper center", bbox_to_anchor=(1.14, -0.3), ncol=2, columnspacing=1.5)
    fig.subplots_adjust(**_etth1.MARGINS)
    save(fig)
    print(f"A: t={a * DT:.2f} s={np.round(states[a], 2)}  B: t={b * DT:.2f} s={np.round(states[b], 2)}  distance {dist:.2f}")


if __name__ == "__main__":
    main()

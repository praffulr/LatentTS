"""Third "System view" slide (sections/01_motivation.tex). Our own illustration on a textbook system, not a paper result.

Claim: an observation is a low-dimensional projection of the system state, so one observed value can belong
to different states, which then have different futures. Simplest case: a two-number state.
System: undamped oscillator (a pendulum at small swings), state s = (position x, velocity v) = (sin t, cos t);
only the position x is observed.
A and B: the two times in one period where x = 0.5; at A the velocity is +0.87 (moving up), at B -0.87 (moving down).
Left panel:  observed x over a bit more than one period (light green); the next FUTURE time units after A and B
             highlighted (solid = A, dashed = B).
Right panel: the state (x, v), a circle (light blue); the same two stretches with an arrow for the direction of
             motion; A and B sit on the same vertical line x = 0.5, i.e. the projection onto x cannot tell them apart.
Same size, margins and legend place as the other system-view figures (motivation_1_system_view.py).
Output: figures/generated/motivation_1c_system_view_oscillator.pdf
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import _etth1
from _style import INK, LATENT, LATENT_LIGHT, OBS, OBS_LIGHT, save

X0 = 0.5                                     # observed position shared by A and B
T_A = np.arcsin(X0)                          # x = 0.5, moving up
T_B = np.pi - np.arcsin(X0)                  # x = 0.5, moving down
FUTURE = 0.9                                 # length of the highlighted stretch after A and B
STYLES = (("A", T_A, "-", "o"), ("B", T_B, (0, (2.5, 1.5)), "s"))


def state(t):
    """(x, v) of the oscillator at times t."""
    return np.sin(t), np.cos(t)


def main() -> None:
    fig, (obs, ph) = plt.subplots(1, 2, figsize=_etth1.FIGSIZE, gridspec_kw=_etth1.GRID)

    # observation: position over time
    t = np.linspace(-0.6, 2 * np.pi + 0.3, 600)
    obs.plot(t, state(t)[0], color=OBS_LIGHT, lw=1.4)
    obs.axhline(X0, color=INK, lw=0.6, ls=(0, (1, 2)))
    for name, ti, ls, mk in STYLES:
        f = np.linspace(ti, ti + FUTURE, 60)
        obs.plot(f, state(f)[0], color=OBS, lw=2.2, ls=ls)
        obs.plot(ti, X0, marker=mk, color=INK, ms=4.5, ls="none")
        obs.annotate(name, (ti, X0), xytext=(-10, 5), textcoords="offset points", color=INK, fontsize=9)
    obs.set(xlabel="time", ylabel="position $x$", ylim=(-1.25, 1.25), xticks=[],
            title=f"observed: position $x$ = {X0:g} at A and B")

    # state: position and velocity
    p = np.linspace(0, 2 * np.pi, 300)
    ph.plot(*state(p), color=LATENT_LIGHT, lw=1.4)
    ph.axvline(X0, color=INK, lw=0.6, ls=(0, (1, 2)))
    for name, ti, ls, mk in STYLES:
        f = np.linspace(ti, ti + FUTURE, 60)
        x, v = state(f)
        ph.plot(x, v, color=LATENT, lw=2.2, ls=ls)
        ph.annotate("", (x[-1], v[-1]), (x[-6], v[-6]),
                    arrowprops=dict(arrowstyle="-|>", color=LATENT, lw=1.2, mutation_scale=9))
        ph.plot(*state(ti), marker=mk, color=INK, ms=4.5, ls="none")
        ph.annotate(name, state(ti), xytext=(6, -3), textcoords="offset points", color=INK, fontsize=9)
    ph.set(xlabel="position $x$ (observed)", ylabel="velocity $v$ (hidden)", xlim=(-1.25, 1.25), ylim=(-1.25, 1.25),
           title=f"state: $(x, v)$, velocity A ${state(T_A)[1]:+.2f}$, B ${state(T_B)[1]:+.2f}$")

    handles = [Line2D([], [], color=INK, lw=1.6, ls=ls, marker=mk, ms=4.5) for _, _, ls, mk in STYLES]
    obs.legend(handles, ["A", "B"], loc="upper center", bbox_to_anchor=(1.14, -0.3), ncol=2, columnspacing=1.5)
    fig.subplots_adjust(**_etth1.MARGINS)
    save(fig)


if __name__ == "__main__":
    main()

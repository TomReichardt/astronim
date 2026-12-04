#!/usr/bin/env python
"""Three equal stars chasing each other around a figure-eight.

This is the Chenciner-Montgomery figure-eight: three equal masses on a
single closed curve, each following the *same* path a third of a period
behind the one ahead of it.  It is a genuine solution of the three-body
problem, not a decoration -- the initial conditions below are the
published ones, and the script integrates them with ``solve_ivp`` and
checks that the orbit closes.

Why this example exists
-----------------------
Every other example in this directory is built from ``OrbitGroup``,
which knows the Kepler solution for two bodies.  A figure-eight has no
orbital elements at all: there is no semi-major axis, no eccentricity,
no periapsis, and no pair of bodies that orbits a common centre while
ignoring the third.  So there is nothing for ``OrbitGroup`` to do.

Instead the positions are **tabulated** -- the shape a real N-body dump
has -- and ``Group.from_table`` places each star at its tabulated
offset.  The library needs no new node type, no new placement and no
change to ``System``: a table is just another way of saying where a
child sits.

That makes this the honest test of the trail artist.  With no ellipse
to fall back on, the trail is the *only* thing that shows the shape of
the orbit, and it has to be real history rather than a fraction of some
current orbit.  It is: ``TrailArtist`` samples the system over the past
range of progress, so what you see is where the stars actually were.

The trails are also the reason the figure-eight reads at all.  At any
instant the three stars are just three dots; the curve only exists in
their motion.  A trail window of one full period draws the whole
figure-eight, and because the three stars are a third of a period apart
the three trails overlap into one continuous curve.

Run with:  uv run python examples/figure_eight_table.py --disable_caching
"""

import numpy as np
from manim import Scene, VMobject, config
from scipy.integrate import solve_ivp

from astronim import Body, ColorQuantity, Group, System, Table, TimeMap
from astronim.render import ClockArtist, SystemView, TrailArtist, play_progress
from astronim.scale import fit_scale

RUN_TIME = 24.0

# The published figure-eight initial conditions (Chenciner & Montgomery
# 2000, in units where G = 1 and every mass is 1).  Body 1 and body 2
# start mirrored about the origin; body 3 starts at the origin with
# twice their speed, so the total momentum is zero.
X1 = np.array([0.97000436, -0.24308753])
V3 = np.array([-0.93240737, -0.86473146])
X3 = np.zeros(2)
V1 = -V3 / 2.0
X2, V2 = -X1, V1

#: Period of the figure-eight in these units.
PERIOD = 6.32591398

#: How many periods the animation covers.
N_PERIODS = 3

#: Table rows.  Dense enough that linear interpolation between rows is
#: invisible at 10 fps, cheap enough to build in a fraction of a second.
N_ROWS = 4001

#: Trail length, as a fraction of the animation.  A full period would
#: cover the whole closed curve, and since the fade runs from zero at
#: the tail to full at the head that spreads the brightness thinly all
#: the way round.  A little under half a period gives a bright arc that
#: sweeps the curve instead, with the faint backdrop showing the shape.
TRAIL_WINDOW = 0.45 / N_PERIODS

STAR_COLORS = ["#ffd166", "#7bdff2", "#f78fb3"]


def integrate(n_rows: int = N_ROWS, n_periods: int = N_PERIODS):
    """Integrate the figure-eight and return ``(t, positions)``.

    Parameters
    ----------
    n_rows : int, optional
        Number of samples to tabulate.
    n_periods : int, optional
        How many periods to integrate.

    Returns
    -------
    t : ndarray
        Times, shape ``(n_rows,)``.
    pos : ndarray
        Positions, shape ``(n_rows, 3, 2)`` -- row, body, ``(x, y)``.
    """
    y0 = np.concatenate([X1, V1, X2, V2, X3, V3])

    def rhs(_t, y):
        p = y.reshape(3, 2, 2)
        pos, vel = p[:, 0], p[:, 1]
        acc = np.zeros_like(pos)
        for i in range(3):
            for j in range(3):
                if i == j:
                    continue
                d = pos[j] - pos[i]
                acc[i] += d / np.linalg.norm(d) ** 3
        return np.stack([vel, acc], axis=1).ravel()

    t_end = n_periods * PERIOD
    sol = solve_ivp(rhs, (0.0, t_end), y0, rtol=1e-12, atol=1e-12, dense_output=True, method="DOP853")
    t = np.linspace(0.0, t_end, n_rows)
    pos = sol.sol(t).T.reshape(n_rows, 3, 2, 2)[:, :, 0, :]
    return t, pos


def build_table() -> Table:
    """The three stars' positions, as a table of columns.

    This is the shape a real N-body history file has: one row per
    output time, one column per coordinate.  Nothing here knows about
    orbits, Kepler, or the renderer.
    """
    t, pos = integrate()
    return Table.from_dict(
        {
            "t": t,
            "a_x": pos[:, 0, 0],
            "a_y": pos[:, 0, 1],
            "b_x": pos[:, 1, 0],
            "b_y": pos[:, 1, 1],
            "c_x": pos[:, 2, 0],
            "c_y": pos[:, 2, 1],
        },
        time="t",
    )


def build_system() -> System:
    """Three equal stars on a figure-eight (no Manim dependency)."""
    tab = build_table()

    stars = [
        Body(name, 1.0, radius=0.055, color=ColorQuantity.blackbody(teff))
        for name, teff in zip("abc", (5800, 7200, 4200), strict=True)
    ]

    # One group, three children, each placed at its own tabulated
    # offset.  There is no orbit here to describe, so there is no
    # OrbitGroup -- the table *is* the physics.
    trio = Group.from_table(
        tab,
        {
            stars[0]: ("a_x", "a_y"),
            stars[1]: ("b_x", "b_y"),
            stars[2]: ("c_x", "c_y"),
        },
        name="trio",
    )

    # No speed policy: the table already says how fast everything moves.
    return System(trio, TimeMap.linear(0.0, N_PERIODS * PERIOD))


class FigureEightTable(Scene):
    """Render the figure-eight from a table of positions."""

    def construct(self):
        self.camera.background_color = "#0b0d12"
        system = build_system()

        # ``fit_scale`` fits the system by its largest *radius*, which is
        # the right rule for a round orbit but wasteful for a shape this
        # flat: the figure-eight is about 3:1 wide, so fitting its radius
        # leaves most of the frame empty above and below.  ``SystemView``
        # takes the unit as an argument, so overriding it is one number
        # -- still a plain unit conversion, not a camera move.
        view = SystemView(system, unit=fit_scale(system) * 1.75)
        view.add_artist(view, "clock", ClockArtist(fmt=lambda t: f"t = {t / PERIOD:.2f} periods"))

        # A faint backdrop of the whole tabulated path, so the shape is
        # legible from the first frame.  This is the table drawn
        # directly -- no trail, no history, just the columns.
        #
        # The conversion is ``view.unit``, not ``frame.to_scene``: the
        # view owns the physical -> scene map, and only the frames it
        # hands to artists carry it.  A frame evaluated here is purely
        # physical, so ``to_scene`` would leave the path at 1:1 and draw
        # it a fraction of the size of the bodies.
        tab = build_table()
        for name, color in zip("abc", STAR_COLORS, strict=True):
            path = np.stack([tab[f"{name}_x"], tab[f"{name}_y"], np.zeros(N_ROWS)], axis=-1)
            ghost = VMobject()
            ghost.set_points_as_corners(path * view.unit)
            ghost.set_stroke(color, width=1.2, opacity=0.18)
            view.add(ghost)

        # One period of trail, so the whole figure-eight is on screen at
        # once and the three trails overlap into a single curve.
        for star, color in zip(system.get_node_by_name("trio").children(), STAR_COLORS, strict=True):
            view.add_artist(
                view,
                f"trail_{star.name}",
                TrailArtist(
                    star,
                    window=TRAIL_WINDOW,
                    stroke_color=color,
                    stroke_width=4.0,
                    opacity=1.0,
                    n_points=240,
                ),
            )

        view.add_to(self)
        self.wait(1)
        play_progress(self, view, to=1.0, run_time=RUN_TIME)
        self.wait(2)


if __name__ == "__main__":
    sysm = build_system()
    print(sysm.tree_str(0.0), "\n")

    # The figure-eight is a closed orbit, so the table's last row should
    # land back on its first.  This is the check that the integration is
    # right -- if it drifts, the trails will not close and the shape on
    # screen is not the figure-eight.
    tab = build_table()
    first = np.array([tab["a_x"][0], tab["a_y"][0]])
    last = np.array([tab["a_x"][-1], tab["a_y"][-1]])
    print(f"closure after {N_PERIODS} periods: {np.linalg.norm(last - first):.2e}")

    print("\nlayout check:")
    sysm.check_layout()

    config.pixel_width = 960
    config.pixel_height = 540
    config.frame_rate = 10
    config.output_file = "figure_eight_table.mp4"

    scene = FigureEightTable()
    scene.render()
    print(f"✓ Animation saved to: {scene.renderer.file_writer.movie_file_path}")

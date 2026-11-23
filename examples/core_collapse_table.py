#!/usr/bin/env python
"""Core collapse in a binary, with the state read from a table.

The same 15 Msun star and 10 Msun companion as ``core_collapse_binary.py``,
but the positions no longer come from a Kepler solve.  They come from a
table, exactly as they would from a stellar-evolution code's history file.

That one change removes the constraint the previous example was fighting:

  * in ``core_collapse_binary.py`` the orbit splits the separation by
    *live* mass, so the mass has to stay continuous across the collapse
    or both bodies lurch.  The mass curve is therefore a lie -- it slides
    from 12 Msun to 1.4 Msun instead of vanishing in an instant,
  * here the positions are tabulated independently of the mass, so the
    mass can drop in a single row.  The bodies do not move at all when it
    does.

What *does* move is the barycentre.  It is a derived quantity -- the
mass-weighted mean of the two positions -- so when the star loses 10.6
Msun the barycentre leaps from the origin to 1.43 AU out on the
companion's side, and then orbits there.  The bodies stay put; the
barycentre takes the jump.

That is a deliberate visual choice, not physics: in reality the
barycentre is fixed (nothing external pushes on the pair) and the bodies
would recoil.  But this is a movie, and a companion that teleports reads
as a bug while a camera that glides reads as a consequence.

So the camera is *anchored*: ``SystemView(..., anchor=True)`` keeps the
barycentre at the centre of the screen and pans to follow it.  The pan
is eased rather than snapped, so when the barycentre leaps the camera
glides across over a fraction of a second instead of cutting.  The
bodies keep their true positions throughout -- only the camera moves.

A small ``MassCentreArtist`` marks the barycentre, and each body leaves
a fading trail, so the orbit stays legible while the camera is moving.
The trails are built by hand rather than by ``SystemView``'s automatic
trails, which only cover ``OrbitGroup`` children -- a table-driven group
has no orbital elements for them to measure against.

The table is built in memory here so the example is self-contained; a
real run would use ``Table.from_csv("history.csv", time="star_age")``
and read the same columns straight out of the file.

Run with:  uv run python examples/core_collapse_table.py --disable_caching
"""

import numpy as np
from manim import Scene, config

from astronim import (
    ColorQuantity,
    Group,
    Star,
    Switch,
    System,
    Table,
    TimeMap,
)
from astronim.render import (
    Camera,
    CaptionArtist,
    ClockArtist,
    ShockwaveArtist,
    StarfieldArtist,
    SystemView,
    TrailArtist,
    play_progress,
)

RUN_TIME = 30.0
T_END = 12.0e6  # yr, the lifetime of a 15 Msun star

# Phase boundaries, as fractions of the star's life.
T_MS_END = 0.75 * T_END  # end of core hydrogen burning
T_RSG = 0.88 * T_END  # envelope fully swollen
T_BOOM = 0.90 * T_END  # core collapse; the Switch happens here

M_PROGENITOR = 15.0  # Msun
M_COMPANION = 10.0  # Msun
M_REMNANT = 1.4  # Msun, the Chandrasekhar mass

SEP = 3.0  # AU
N_ORBITS = 6  # visual orbits over the whole animation
N_ROWS = 1441  # table rows; T_BOOM lands exactly on row 1296


def build_table() -> Table:
    """The star's history, as a table of columns indexed by time.

    Every column is a plain array, which is what a simulation dump gives
    you.  Nothing here knows about orbits, Kepler, or the renderer.
    """
    t = np.linspace(0.0, T_END, N_ROWS)

    # Mass: a gentle wind loss over the star's life, then a single-row
    # drop at the collapse.  The drop spans one row (about 8,000 yr, or
    # 0.07% of the animation), so it is instantaneous on screen -- and
    # because the positions are tabulated separately, nothing moves.
    mass = np.interp(t, [0.0, T_MS_END, T_RSG, T_BOOM], [M_PROGENITOR, 14.5, 12.0, 12.0])
    mass = np.where(t >= T_BOOM, M_REMNANT, mass)

    # Radius and temperature: swell into a red supergiant, then shrink
    # as the envelope is stripped away.
    radius = np.interp(t, [0.0, T_MS_END, T_RSG, T_BOOM], [0.28, 0.42, 0.60, 0.30])
    teff = np.interp(t, [0.0, T_MS_END, T_RSG, T_BOOM], [30000.0, 25000.0, 3500.0, 6000.0])

    # Positions: a circular orbit about the *initial* barycentre, which
    # sits at the origin.  The two bodies keep the radii their masses
    # gave them at t = 0, and never change them -- the mass drop does not
    # touch this column.
    theta = 2.0 * np.pi * N_ORBITS * (t / T_END)
    r_star = SEP * M_COMPANION / (M_PROGENITOR + M_COMPANION)  # 1.2 AU
    r_comp = SEP * M_PROGENITOR / (M_PROGENITOR + M_COMPANION)  # 1.8 AU

    return Table.from_dict(
        {
            "t": t,
            "star_mass": mass,
            "star_radius": radius,
            "star_teff": teff,
            "star_x": r_star * np.cos(theta),
            "star_y": r_star * np.sin(theta),
            "companion_x": -r_comp * np.cos(theta),
            "companion_y": -r_comp * np.sin(theta),
        },
        time="t",
    )


def build_system() -> System:
    """A massive star collapsing beside its companion (no Manim dependency)."""
    tab = build_table()

    progenitor = Star(
        "progenitor",
        tab.quantity("star_mass"),
        radius=tab.quantity("star_radius"),
        color=ColorQuantity.blackbody(tab.quantity("star_teff")),
    )

    # The remnant: small and extremely hot.
    remnant = Star(
        "remnant",
        M_REMNANT,
        radius=0.08,
        color=ColorQuantity.blackbody(5.0e5),
    )

    # The companion does not evolve: a steady 10 Msun star.
    companion = Star(
        "companion",
        M_COMPANION,
        radius=0.22,
        color=ColorQuantity.blackbody(9000),
    )

    # The Switch still handles the change of *appearance* -- a big cool
    # star becomes a tiny hot one.  Both stages are placed at the same
    # slot, so the remnant appears exactly where the progenitor was.
    star = Switch([progenitor, remnant], [T_BOOM], name="collapse")

    binary = Group.from_table(
        tab,
        {
            star: ("star_x", "star_y"),
            companion: ("companion_x", "companion_y"),
        },
        name="binary",
    )

    # No speed policy: the table already says how fast the orbit turns.
    return System(binary, TimeMap.linear(0, T_END))


def phase_at(t: float) -> str:
    """Human-readable name of the evolutionary phase at time ``t``."""
    if t < T_MS_END:
        return "main sequence"
    if t < T_RSG:
        return "red supergiant"
    if t < T_BOOM:
        return "core collapse"
    return "neutron star"


def mass_centre(frame, star, companion):
    """Mass-weighted mean of the two positions, in scene units.

    The barycentre is not stored anywhere in the tree -- it is derived
    here from the frame, which is exactly why it is free to move when the
    masses change.
    """
    t = float(np.asarray(frame.t).reshape(-1)[0])
    m1 = float(np.asarray(star.mass_at(t)))
    m2 = float(np.asarray(companion.mass_at(t)))
    p1 = np.asarray(frame.pos[star], dtype=float)[:2]
    p2 = np.asarray(frame.pos[companion], dtype=float)[:2]
    return (m1 * p1 + m2 * p2) / max(m1 + m2, 1e-30)


class CoreCollapseTable(Scene):
    """Render a massive star collapsing beside its companion."""

    def construct(self):
        self.camera.background_color = "#0b0d12"
        system = build_system()

        star = system.find("collapse")
        companion = system.find("companion")

        view = SystemView(system, camera=Camera(anchor=True, ease=0.04))
        view.add_artist(StarfieldArtist())
        view.add_artist(TrailArtist(star, window=0.14, color="#ffd9a0", width=2.4, opacity=0.9))
        view.add_artist(TrailArtist(companion, window=0.14, width=2.4, opacity=0.9))
        view.add_artist(ClockArtist(lambda t: f"t = {t / 1e6:.2f} Myr"))
        view.add_artist(CaptionArtist(star, phase=phase_at))
        view.add_artist(
            ShockwaveArtist(
                star,
                t_boom=T_BOOM,
                duration=0.10 * T_END,
                color="#ffe9bd",
                opacity=0.85,
                z_index=-1,
            )
        )

        self.add(view)
        self.wait(1)
        play_progress(self, view, to=1.0, run_time=RUN_TIME)
        self.wait(2)


if __name__ == "__main__":
    sysm = build_system()
    print(sysm.tree_str(0.0), "\n")

    print("evolution:")
    star = sysm.find("collapse")
    companion = sysm.find("companion")
    for frac in [0.0, 0.4, 0.75, 0.85, 0.89, 0.90, 0.95, 1.0]:
        t = frac * T_END
        frame = sysm.evaluate(sysm.time_map.inverse(t))
        m = float(np.asarray(star.mass_at(t)))
        c = mass_centre(frame, star, companion)
        print(f"  t={t / 1e6:5.2f} Myr  {phase_at(t):16s} M={m:5.2f}  barycentre={np.hypot(c[0], c[1]):.3f} AU")

    print("\nlayout check:")
    sysm.check_layout()

    config.pixel_width = 960
    config.pixel_height = 540
    config.frame_rate = 30
    config.output_file = "core_collapse_table.mp4"

    scene = CoreCollapseTable()
    scene.render()
    print(f"✓ Animation saved to: {scene.renderer.file_writer.movie_file_path}")

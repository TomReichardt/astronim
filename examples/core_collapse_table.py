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
from manim import DL, DOWN, LEFT, Circle, Scene, Text, VGroup, config

from astronim import (
    Body,
    ColorQuantity,
    Group,
    Placement,
    Star,
    Switch,
    System,
    Table,
    TimeMap,
)
from astronim.quantities import parse_color
from astronim.render import (
    Artist,
    ClockArtist,
    SystemView,
    TrailArtist,
    play_progress,
    to_manim_color,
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


class TablePlacement(Placement):
    """Place each child at a tabulated offset from the group's centre.

    This is the whole of the "table-driven" idea: a ``Placement`` is just
    a strategy for positioning a group's children, so reading the offsets
    out of a table needs no new node type, no new mechanics, and no
    changes to ``System``.  The offsets are added to the group's own
    position, so a table-driven group can still be nested inside an
    orbiting one.

    Parameters
    ----------
    offsets : dict
        Node -> ``(x, y)`` pair of :class:`~astronim.Quantity` objects.
    """

    def __init__(self, offsets):
        self.offsets = dict(offsets)

    def place(self, group, system, c, active, s, t, pos, act):
        for child in group.children():
            x, y = self.offsets[child]
            x = np.asarray(x(t), dtype=float)
            y = np.asarray(y(t), dtype=float)
            offset = np.stack([x, y, np.zeros_like(x)], axis=-1)
            system._place(child, c + offset, active, s, t, pos, act)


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

    binary = Group(
        (star, companion),
        placement=TablePlacement(
            {
                star: (tab.quantity("star_x"), tab.quantity("star_y")),
                companion: (tab.quantity("companion_x"), tab.quantity("companion_y")),
            }
        ),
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


class StarfieldArtist(Artist):
    """A fixed backdrop of faint stars.

    Purely decorative: it gives the frame a sense of depth and makes the
    dark background read as space rather than as an empty canvas.  The
    positions are seeded so the field is identical on every render.
    """

    def __init__(self, *, n=220, seed=7, color="#8fa3c8", z_index=-10):
        super().__init__()
        rng = np.random.default_rng(seed)
        self.dots = VGroup()
        for _ in range(n):
            x = rng.uniform(-7.0, 7.0)
            y = rng.uniform(-4.0, 4.0)
            r = rng.uniform(0.004, 0.016)
            op = rng.uniform(0.15, 0.65)
            dot = Circle(radius=r, stroke_width=0, fill_opacity=op)
            dot.set_fill(to_manim_color(parse_color(color)), opacity=op)
            dot.move_to([x, y, 0.0])
            self.dots.add(dot)
        self.mob.add(self.dots)
        if z_index is not None:
            self.mob.set_z_index(z_index)

    def update(self, frame):
        pass  # static backdrop


class ShockwaveArtist(Artist):
    """The supernova: a flash plus a set of expanding rings.

    Centred on the star's position rather than the origin, so the blast
    goes off where the star actually is.  Three rings leave at staggered
    times, so the front reads as a shell with depth rather than a single
    hard circle.
    """

    def __init__(self, body, *, t_boom, duration, color="#ffe9bd", opacity=0.85, z_index=-1):
        super().__init__()
        self.body = body
        self.t_boom = float(t_boom)
        self.duration = float(duration)
        self.opacity = float(opacity)
        self.color = to_manim_color(parse_color(color))
        self.flash = Circle(radius=1.0, stroke_width=0, fill_opacity=0.0)
        self.mob.add(self.flash)
        self.rings = []
        for _ in range(3):
            ring = Circle(radius=1.0, stroke_width=3, fill_opacity=0.0)
            ring.set_stroke(self.color, width=3, opacity=0.0)
            self.mob.add(ring)
            self.rings.append(ring)
        if z_index is not None:
            self.mob.set_z_index(z_index)

    def update(self, frame):
        t = float(np.asarray(frame.t).reshape(-1)[0])
        u = (t - self.t_boom) / self.duration
        if not (0.0 <= u <= 1.0):
            self.flash.set_fill(opacity=0.0)
            for ring in self.rings:
                ring.set_stroke(opacity=0.0)
            return

        centre = [float(v) for v in np.asarray(frame.pos[self.body])[:2]] + [0.0]

        # The flash is brief: brightest at the instant of collapse.
        flash_op = self.opacity * max(0.0, 1.0 - u / 0.25) ** 2
        self.flash.set_points(Circle(radius=0.55, stroke_width=0, fill_opacity=0.0).points)
        self.flash.move_to(centre)
        self.flash.set_fill(self.color, opacity=flash_op)

        # Three rings, each starting a little later than the last.
        for i, ring in enumerate(self.rings):
            v = (u - 0.06 * i) / (1.0 - 0.06 * i)
            if not (0.0 <= v <= 1.0):
                ring.set_stroke(opacity=0.0)
                continue
            radius = 0.20 + 3.4 * v
            ring.set_points(Circle(radius=radius, stroke_width=3, fill_opacity=0.0).points)
            ring.move_to(centre)
            ring.set_stroke(self.color, width=3, opacity=self.opacity * (1.0 - v) ** 1.6)


class MassCentreArtist(Artist):
    """A small marker at the system's centre of mass.

    The barycentre is derived, not stored, so it is computed here from
    the frame: the mass-weighted mean of the active bodies.  With the
    camera anchored it sits at the centre of the screen, which is the
    point -- it is the fixed reference the bodies orbit around.
    """

    def __init__(self, system, *, radius=0.05, color="#ffd166", opacity=0.9, z_index=3):
        super().__init__()
        self.bodies = system.nodes_of(Body)
        self.color = to_manim_color(parse_color(color))
        self.opacity = float(opacity)
        self.dot = Circle(radius=1.0, stroke_width=0, fill_opacity=1.0)
        self._unit = self.dot.points.copy() * radius
        self.mob.add(self.dot)
        if z_index is not None:
            self.mob.set_z_index(z_index)

    def update(self, frame):
        acc = np.zeros(3)
        total = 0.0
        for b in self.bodies:
            m = float(np.asarray(b.mass_at(frame.t)))
            if not bool(frame.active[b]):
                continue
            acc += m * np.asarray(frame.pos[b], dtype=float)
            total += m
        centre = acc / max(total, 1e-30)
        self.dot.set_points(self._unit + np.array([centre[0], centre[1], 0.0]))
        self.dot.set_fill(self.color, opacity=self.opacity)


class CaptionArtist(Artist):
    """Name the phase and the star's mass, lower-left.

    Reads the simulation time out of the frame and maps it to a phase
    name, so the caption can never disagree with what the star is doing.
    The mass is read from the star itself, so it follows the table
    without the caption needing to know its shape.
    """

    def __init__(self, star, *, font_size=26, color="#cfd6e4"):
        super().__init__()
        self.star = star
        self.font_size = font_size
        self.color = to_manim_color(parse_color(color))
        self.phase = Text("", font_size=font_size, color=self.color)
        self.mass = Text("", font_size=font_size - 6, color=self.color)
        self.group = VGroup(self.phase, self.mass).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        self.group.to_corner(DL).shift([0.6, 0.6, 0.0])
        self.mob.add(self.group)
        self._last = None

    def update(self, frame):
        t = float(np.asarray(frame.t).reshape(-1)[0])
        mass = float(np.asarray(self.star.mass_at(t)))
        label = (phase_at(t), f"{mass:.1f} M☉")
        if label != self._last:
            self._last = label
            self.phase.become(Text(label[0], font_size=self.font_size, color=self.color))
            self.mass.become(Text(label[1], font_size=self.font_size - 6, color=self.color))
            self.group.arrange(DOWN, aligned_edge=LEFT, buff=0.12)
            self.group.to_corner(DL).shift([0.6, 0.6, 0.0])
        self.group.set_opacity(1.0)


class CoreCollapseTable(Scene):
    """Render a massive star collapsing beside its companion."""

    def construct(self):
        self.camera.background_color = "#0b0d12"
        system = build_system()

        star = system.find("collapse")
        companion = system.find("companion")

        view = SystemView(system, anchor=True, anchor_ease=0.04)
        view.add_artist(StarfieldArtist())
        view.add_artist(TrailArtist(star, window=0.14, color="#ffd9a0", width=2.4, opacity=0.9))
        view.add_artist(TrailArtist(companion, window=0.14, width=2.4, opacity=0.9))
        view.add_artist(MassCentreArtist(system))
        view.add_artist(ClockArtist(lambda t: f"t = {t / 1e6:.2f} Myr"))
        view.add_artist(CaptionArtist(star))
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

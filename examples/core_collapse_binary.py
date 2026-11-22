#!/usr/bin/env python
"""Core collapse in a binary: a massive star dies beside its companion.

The same 15 Msun star as ``core_collapse.py``, but now it has a 10 Msun
companion and the two orbit their common centre of mass.  The star runs
through its life, sheds its envelope, and collapses to a neutron star
while the companion orbits on, unaffected.

This is the *one-to-one event inside an orbit* case, and it is where the
placement question starts to matter:

  * the ``Switch`` sits **inside** the ``OrbitGroup``, not at the root.
    The orbit places the switch node itself, and the switch's stages
    inherit that slot -- so the remnant appears exactly where the
    progenitor was, with no extra machinery,
  * the progenitor's mass drops **fast but continuously**, over a short
    window at the collapse.  The orbit divides the separation by live
    mass, so the bodies slide inward as the star lightens -- the
    companion moves from 1.64 AU to 0.37 AU -- while the group's
    barycentre stays exactly where it was.

That last point is the design decision this example is built around.
The barycentre is the group's placement centre, and it does not move
when the masses change; the bodies absorb the whole change.  That keeps
nested systems well behaved -- a group's centre is always its own
barycentre, whatever its children are doing -- and it means the camera
never has to chase anything.

The mass drop is continuous rather than instantaneous because a true
step would teleport both bodies.  Over a window this short the slide
reads as a jump anyway, so nothing is lost visually.  The orbit's shape
is held fixed across the drop (the eccentricity and semi-major axis are
not recomputed from the new masses), which is not what a real
supernova does, but it is simple and it keeps the animation legible.

``core_collapse_table.py`` shows the alternative, where the positions
come from a table and the mass can drop however it likes.

Run with:  uv run python examples/core_collapse_binary.py --disable_caching
"""

import numpy as np
from manim import DL, DOWN, LEFT, Circle, Scene, Text, VGroup, config

from astronim import (
    ColorQuantity,
    FixedOrbits,
    OrbitGroup,
    Quantity,
    Star,
    Switch,
    System,
    TimeMap,
)
from astronim.quantities import parse_color
from astronim.render import (
    Artist,
    ClockArtist,
    SystemView,
    play_progress,
    to_manim_color,
)

RUN_TIME = 30.0
T_END = 12.0e6  # yr, the lifetime of a 15 Msun star

# Phase boundaries, as fractions of the star's life.
T_MS_END = 0.75 * T_END  # end of core hydrogen burning
T_RSG = 0.88 * T_END  # envelope fully swollen
T_BOOM = 0.90 * T_END  # core collapse; the Switch happens here
# The envelope is ejected over a short window ending at the collapse.
# Half a percent of the star's life is about 0.15 s of animation: fast
# enough to read as an explosion, slow enough that the bodies slide
# rather than teleport.
T_SHED = T_BOOM - 0.005 * T_END

M_PROGENITOR = 15.0  # Msun
M_COMPANION = 10.0  # Msun
M_REMNANT = 1.4  # Msun, the Chandrasekhar mass

SEP = 3.0  # AU


def build_system() -> System:
    """A massive star collapsing beside its companion (no Manim dependency)."""

    # 1. The progenitor's mass.  It loses a little to winds over its life,
    #    then sheds almost everything as the envelope is ejected.
    #
    #    The drop is fast but continuous, and it ends exactly at T_BOOM
    #    so the mass is continuous across the Switch.  A true step would
    #    be more honest about the physics, but the orbit divides the
    #    separation by live mass, so a step would teleport both bodies.
    #    Over a window this short the slide reads as a jump anyway.
    #
    #    The mass split goes as m/(m+M), so the last part of the drop
    #    moves the bodies furthest: 12 -> 1.4 Msun shifts the companion
    #    from 1.64 AU to 0.37 AU.  The group's barycentre does not move
    #    at all -- it is the placement centre, and the bodies absorb the
    #    whole change.
    mass = Quantity.interp(
        [0.0, T_MS_END, T_SHED, T_BOOM],
        [M_PROGENITOR, 14.5, 12.0, M_REMNANT],
        kind="pchip",
        name="mass",
    )

    # 2. Radius and temperature.  The star swells into a red supergiant,
    #    then shrinks as the envelope is stripped away.
    radius = Quantity.interp(
        [0.0, T_MS_END, T_RSG, T_SHED, T_BOOM],
        [0.28, 0.42, 0.60, 0.30, 0.30],
        kind="pchip",
        name="radius",
    )
    teff = Quantity.interp(
        [0.0, T_MS_END, T_RSG, T_SHED, T_BOOM],
        [30000.0, 25000.0, 3500.0, 6000.0, 6000.0],
        kind="pchip",
        name="teff",
    )

    progenitor = Star(
        "progenitor",
        mass,
        radius=radius,
        color=ColorQuantity.blackbody(teff),
    )

    # 3. The remnant: small and extremely hot.
    remnant = Star(
        "remnant",
        M_REMNANT,
        radius=0.08,
        color=ColorQuantity.blackbody(5.0e5),
    )

    # 4. The companion does not evolve: a steady 10 Msun star.
    companion = Star(
        "companion",
        M_COMPANION,
        radius=0.22,
        color=ColorQuantity.blackbody(9000),
    )

    # 5. The Switch goes *inside* the orbit.  The orbit places the switch
    #    node, and both stages inherit that slot, so the remnant appears
    #    exactly where the progenitor was.
    star = Switch([progenitor, remnant], [T_BOOM], name="collapse")

    binary = OrbitGroup(star, companion, sep=SEP, name="binary")

    return System(
        binary,
        TimeMap.linear(0, T_END),
        speed=FixedOrbits("binary", 6, gamma=0.5),
    )


def phase_at(t: float) -> str:
    """Human-readable name of the evolutionary phase at time ``t``."""
    if t < T_MS_END:
        return "main sequence"
    if t < T_RSG:
        return "red supergiant"
    if t < T_BOOM:
        return "core collapse"
    return "neutron star"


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

    Centred on the progenitor's position rather than the origin, so the
    blast goes off where the star actually is.  Three rings leave at
    staggered times, so the front reads as a shell with depth rather than
    a single hard circle.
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


class CaptionArtist(Artist):
    """Name the current phase and the progenitor's mass, lower-left.

    Reads the simulation time out of the frame and maps it to a phase
    name, so the caption can never disagree with what the star is doing.
    The mass is read from the progenitor itself, so it follows the mass
    ramp without the caption needing to know its shape.
    """

    def __init__(self, body, *, font_size=26, color="#cfd6e4"):
        super().__init__()
        self.body = body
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
        mass = float(np.asarray(self.body.mass_at(t)))
        label = (phase_at(t), f"{mass:.1f} M☉")
        if label != self._last:
            self._last = label
            self.phase.become(Text(label[0], font_size=self.font_size, color=self.color))
            self.mass.become(Text(label[1], font_size=self.font_size - 6, color=self.color))
            self.group.arrange(DOWN, aligned_edge=LEFT, buff=0.12)
            self.group.to_corner(DL).shift([0.6, 0.6, 0.0])
        self.group.set_opacity(1.0)


class CoreCollapseBinary(Scene):
    """Render a massive star collapsing beside its companion."""

    def construct(self):
        self.camera.background_color = "#0b0d12"
        system = build_system()

        view = SystemView(system)
        view.add_artist(StarfieldArtist())
        view.add_artist(ClockArtist(lambda t: f"t = {t / 1e6:.2f} Myr"))
        view.add_artist(CaptionArtist(system.find("progenitor")))
        view.add_artist(
            ShockwaveArtist(
                system.find("progenitor"),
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
    for frac in [0.0, 0.4, 0.75, 0.85, 0.89, 0.90, 0.95, 1.0]:
        t = frac * T_END
        m = float(np.asarray(sysm.find("progenitor").mass_at(t)))
        print(f"  t={t / 1e6:5.2f} Myr  {phase_at(t):16s} M={m:5.2f}")

    print("\nlayout check:")
    sysm.check_layout()

    config.pixel_width = 960
    config.pixel_height = 540
    config.frame_rate = 30
    config.output_file = "core_collapse_binary.mp4"

    scene = CoreCollapseBinary()
    scene.render()
    print(f"✓ Animation saved to: {scene.renderer.file_writer.movie_file_path}")

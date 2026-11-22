#!/usr/bin/env python
"""Core collapse: the life of a massive star, from ZAMS to neutron star.

A single 15 Msun star burns through its main sequence, swells into a red
supergiant, detonates as a core-collapse supernova, and leaves a neutron
star behind.

This is the simplest possible *one-to-one* event: one body is replaced by
another, in place.  There is no orbit here, so the replacement is a pure
``Switch`` with nothing else to get wrong:

  * stage 0 is the progenitor, whose radius and temperature evolve
    continuously through the main sequence, the red supergiant phase and
    the supernova flash,
  * stage 1 is the neutron star, which appears at the moment of collapse.

Because the star sits at the origin and never orbits, the mass drop from
15 Msun to 1.4 Msun has no positional consequence at all -- there is no
barycentre to shift.  That is what makes this the clean reference case;
``core_collapse_binary.py`` is where the mass drop starts to matter.

The radii are chosen to read on screen, not to scale: a real red
supergiant is ~800 Rsun and a neutron star is ~10 km, a ratio of five
million, which no single frame can show.

Visually, the star is drawn with a soft halo (``Star`` rather than
``Body``), the supernova gets a flash and a set of expanding rings, and
a caption in the corner names the current phase and mass.

Run with:  uv run python examples/core_collapse.py --disable_caching
"""

import numpy as np
from manim import DL, DOWN, LEFT, Circle, Scene, Text, VGroup, config

from astronim import (
    ColorQuantity,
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
T_FLASH = 0.89 * T_END  # peak of the supernova flash
T_BOOM = 0.90 * T_END  # core collapse; the Switch happens here

M_PROGENITOR = 15.0  # Msun
M_REMNANT = 1.4  # Msun, the Chandrasekhar mass


def build_system() -> System:
    """A massive star that collapses to a neutron star (no Manim dependency)."""

    # 1. The progenitor's radius and temperature over its whole life.
    #    Both are tabulated against simulation time and interpolated with
    #    pchip, which is monotone between knots -- so the supernova spike
    #    stays a spike instead of overshooting into a negative radius.
    #
    #    The star barely changes on the main sequence, swells by a factor
    #    of four as it becomes a red supergiant, flares white-hot for a
    #    moment, then is gone.
    knots = [0.0, T_MS_END, T_RSG, T_FLASH, T_BOOM]
    radius = Quantity.interp(
        knots,
        [0.28, 0.42, 0.95, 1.15, 0.95],
        kind="pchip",
        name="radius",
    )
    teff = Quantity.interp(
        knots,
        [30000.0, 25000.0, 3500.0, 20000.0, 3500.0],
        kind="pchip",
        name="teff",
    )

    progenitor = Star(
        "progenitor",
        M_PROGENITOR,
        radius=radius,
        color=ColorQuantity.blackbody(teff),
    )

    # 2. The remnant.  It is small and extremely hot, so it reads as a
    #    neutron star rather than a star.
    remnant = Star(
        "remnant",
        M_REMNANT,
        radius=0.08,
        color=ColorQuantity.blackbody(5.0e5),
    )

    # 3. One body becomes another, in place.  ``Switch`` places every
    #    stage at the same centre, which for a single star at the origin
    #    is exactly right.
    root = Switch([progenitor, remnant], [T_BOOM], name="collapse")

    return System(root, TimeMap.linear(0, T_END))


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

    The supernova is the one moment in this animation that is not a
    smooth change of a body's properties, so it gets its own artist.
    Three rings leave at staggered times, so the front reads as a shell
    with depth rather than a single hard circle, and a bright disc
    flashes at the moment of collapse and fades quickly.

    Outside the window the whole mobject is invisible, which is the same
    pattern the event artists use.
    """

    def __init__(self, *, t_boom, duration, color="#ffe9bd", opacity=0.85, z_index=-1):
        super().__init__()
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

        # The flash is brief: brightest at the instant of collapse.
        flash_op = self.opacity * max(0.0, 1.0 - u / 0.25) ** 2
        self.flash.set_points(Circle(radius=0.55, stroke_width=0, fill_opacity=0.0).points)
        self.flash.move_to([0.0, 0.0, 0.0])
        self.flash.set_fill(self.color, opacity=flash_op)

        # Three rings, each starting a little later than the last.
        for i, ring in enumerate(self.rings):
            v = (u - 0.06 * i) / (1.0 - 0.06 * i)
            if not (0.0 <= v <= 1.0):
                ring.set_stroke(opacity=0.0)
                continue
            radius = 0.20 + 3.4 * v
            ring.set_points(Circle(radius=radius, stroke_width=3, fill_opacity=0.0).points)
            ring.move_to([0.0, 0.0, 0.0])
            ring.set_stroke(self.color, width=3, opacity=self.opacity * (1.0 - v) ** 1.6)


class CaptionArtist(Artist):
    """Name the current phase and mass in the lower-left corner.

    Reads the simulation time out of the frame and maps it to a phase
    name, so the caption can never disagree with what the star is doing.
    The mass is read from the tree, so it follows the ``Switch`` without
    the caption needing to know when the collapse happens.
    """

    def __init__(self, system, *, font_size=26, color="#cfd6e4"):
        super().__init__()
        self.system = system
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
        mass = float(np.asarray(self.system.root.mass_at(t)))
        label = (phase_at(t), f"{mass:.1f} M☉")
        if label != self._last:
            self._last = label
            self.phase.become(Text(label[0], font_size=self.font_size, color=self.color))
            self.mass.become(Text(label[1], font_size=self.font_size - 6, color=self.color))
            self.group.arrange(DOWN, aligned_edge=LEFT, buff=0.12)
            self.group.to_corner(DL).shift([0.6, 0.6, 0.0])
        self.group.set_opacity(1.0)


class CoreCollapse(Scene):
    """Render the life and death of a massive star."""

    def construct(self):
        self.camera.background_color = "#0b0d12"
        system = build_system()

        view = SystemView(system)
        view.add_artist(StarfieldArtist())
        view.add_artist(ClockArtist(lambda t: f"t = {t / 1e6:.2f} Myr"))
        view.add_artist(CaptionArtist(system))
        view.add_artist(
            ShockwaveArtist(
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
        print(f"  t={t / 1e6:5.2f} Myr  {phase_at(t):16s}")

    config.pixel_width = 960
    config.pixel_height = 540
    config.frame_rate = 30
    config.output_file = "core_collapse.mp4"

    scene = CoreCollapse()
    scene.render()
    print(f"✓ Animation saved to: {scene.renderer.file_writer.movie_file_path}")

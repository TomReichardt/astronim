#!/usr/bin/env python
"""The different ways to scale a system onto the screen.

A ``System`` is purely physical: it knows nothing about the screen.
Turning its lengths into scene units is a single constant,
``SystemView.unit``, fitted once from the system's whole extent.
``SystemView`` applies it and nothing else -- zooming and panning are
ordinary manim, done on the scene's camera.  This example renders the
*same* physical system six ways so the differences are visible side by
side.

The system is deliberately wide: five planets from 0.4 AU out to 30 AU,
with bodies far smaller than the gaps between them.  That is exactly the
case where the choice of scale matters.

Scenes (each rendered to its own file):

1. **Linear, automatic** (``SystemView(system)``) — the default.  A
   faithful linear scale fitted to the frame.  The outer planet sets the
   scale, so the inner planets crowd together near the star.
2. **Log orbits** (``System(..., log=True)``) — the semi-major axis is
   log-compressed *before* the Kepler solve, so each decade of distance
   gets equal room.  This changes the orbits themselves (a log-scaled
   ellipse is still an ellipse, just a different one), which is why it
   lives on the geometry rather than the view.
3. **Body exaggeration** (``body_scale=8.0``) — the orbits are unchanged
   but every body is drawn eight times larger than its true size, so the
   planets are visible at all.
4. **Explicit unit** (``unit=0.06``) — an explicit unit is used as-is,
   with no auto-fit.  Here it is deliberately smaller than the auto-fit,
   so the whole system sits in the middle.
5. **Margin** (``margin=0.5``) — auto-fit, but only half the frame
   half-height is used, leaving a wide border.
6. **Re-fitting** (``view.unit = ...``) — starts with a wide margin,
   then re-fits to use the whole frame part-way through, showing that the
   unit can be changed at any time without touching the physics.

Run with:  uv run python examples/scaling.py --disable_caching
"""

from manim import Scene, config

from astronim import (
    ColorQuantity,
    FixedOrbits,
    OrbitGroup,
    Planet,
    Star,
    System,
    TimeMap,
)
from astronim.render import DEFAULT_FRAME, ClockArtist, SystemView, play_progress
from astronim.scale import fit_scale, system_extent

RUN_TIME = 12.0
T_END = 1e6  # yr

# A deliberately wide system: separations span ~2 orders of magnitude.
PLANET_SEPS = [0.4, 1.0, 5.0, 12.0, 30.0]  # AU
PLANET_COLORS = ["#4aa3ff", "#7a5cff", "#ff9a4a", "#4affa3", "#ff4a7a"]

# Bodies are tiny compared with the gaps between them (the real problem).
STAR_RADIUS = 0.05  # AU
PLANET_RADIUS = 0.02  # AU


def build_system(*, log: bool = False) -> System:
    """A star with five widely spaced planets (no Manim dependency)."""
    star = Star("star", 1.0, radius=STAR_RADIUS, color=ColorQuantity.blackbody(5778))
    planets = [Planet(f"planet{i + 1}", 1e-3, radius=PLANET_RADIUS, color=c) for i, c in enumerate(PLANET_COLORS)]

    # Nest the planets around the star, innermost first.
    node = star
    for i, (planet, sep) in enumerate(zip(planets, PLANET_SEPS, strict=False)):
        node = OrbitGroup(node, planet, sep=sep, name=f"orbit{i + 1}")

    return System(node, TimeMap.linear(0, T_END), speed=FixedOrbits("orbit1", 6, gamma=0.5), log=log)


def _clock():
    return ClockArtist(unit="kyr")


# ----------------------------------------------------------------------------
# Scenes
# ----------------------------------------------------------------------------
class LinearAuto(Scene):
    """The default: a faithful linear map, auto-fitted to the frame."""

    def construct(self):
        self.camera.background_color = "#0b0d12"
        view = SystemView(build_system())
        view.add_artist(view, "clock", _clock())
        view.add_to(self)
        self.wait(1)
        play_progress(self, view, to=1.0, run_time=RUN_TIME)
        self.wait(2)


class LogAuto(Scene):
    """Log-compressed orbits: each decade of distance gets equal room."""

    def construct(self):
        self.camera.background_color = "#0b0d12"
        view = SystemView(build_system(log=True))
        view.add_artist(view, "clock", _clock())
        view.add_to(self)
        self.wait(1)
        play_progress(self, view, to=1.0, run_time=RUN_TIME)
        self.wait(2)


class BodyScale(Scene):
    """Linear orbits, but every body drawn 8x its true size."""

    def construct(self):
        self.camera.background_color = "#0b0d12"
        system = build_system()
        # Bodies drawn larger than life must still fit, so the scale is
        # measured with the exaggeration applied.
        view = SystemView(system, unit=fit_scale(system, body_scale=8.0))
        view.add_artist(view, "clock", _clock())
        view.add_to(self)
        self.wait(1)
        play_progress(self, view, to=1.0, run_time=RUN_TIME)
        self.wait(2)


class ExplicitRange(Scene):
    """An explicit unit, used as-is: no auto-fit, a smaller unit."""

    def construct(self):
        self.camera.background_color = "#0b0d12"
        view = SystemView(build_system(), unit=0.06)
        view.add_artist(view, "clock", _clock())
        view.add_to(self)
        self.wait(1)
        play_progress(self, view, to=1.0, run_time=RUN_TIME)
        self.wait(2)


class Margin(Scene):
    """Auto-fit, but only half the frame half-height is used."""

    def construct(self):
        self.camera.background_color = "#0b0d12"
        system = build_system()
        view = SystemView(system, unit=fit_scale(system, margin=0.5))
        view.add_artist(view, "clock", _clock())
        view.add_to(self)
        self.wait(1)
        play_progress(self, view, to=1.0, run_time=RUN_TIME)
        self.wait(2)


class Refit(Scene):
    """Start with a wide margin, then re-fit to use the whole frame."""

    def construct(self):
        self.camera.background_color = "#0b0d12"
        system = build_system()
        view = SystemView(system, unit=fit_scale(system, margin=0.4))
        view.add_artist(view, "clock", _clock())
        view.add_to(self)
        self.wait(1)
        play_progress(self, view, to=0.5, run_time=RUN_TIME / 2)
        # Re-fit in place: the physics is untouched, only the unit
        # conversion changes.
        view.unit = fit_scale(system, margin=0.9)
        self.wait(1)
        play_progress(self, view, to=1.0, run_time=RUN_TIME / 2)
        self.wait(2)


# ----------------------------------------------------------------------------
# Numeric comparison
# ----------------------------------------------------------------------------
def report(system):
    """Print how each zoom option maps the same physical lengths."""
    print("Physical lengths in this system (AU):")
    print(f"  separations : {PLANET_SEPS}")
    print(f"  star radius : {STAR_RADIUS}   planet radius: {PLANET_RADIUS}")
    print(f"  frame       : {DEFAULT_FRAME} (half-height {DEFAULT_FRAME[1] / 2:.1f})")
    print()

    # Log compression lives on the geometry, so it is reported separately:
    # it changes the lengths the view then zooms.
    log_sys = build_system(log=True)
    print("log orbits (System(..., log=True))")
    print(f"  {log_sys.log_map}")
    seps = "  ".join(f"{s:5.1f}AU->{float(log_sys.log_map(s)):.3f}" for s in PLANET_SEPS)
    print(f"  seps : {seps}")
    print(f"  star : {STAR_RADIUS}AU -> {float(log_sys.log_map(STAR_RADIUS)):.3f} (compressed units)")
    print()

    _, hi = system_extent(system)
    half = DEFAULT_FRAME[1] / 2.0
    options = [
        ("auto (default)", half * 0.9 / hi, 1.0),
        ("body_scale=8", half * 0.9 / system_extent(system, 8.0)[1], 8.0),
        ("explicit zoom=0.06", 0.06, 1.0),
        ("margin=0.5", half * 0.5 / hi, 1.0),
    ]

    for label, zoom, body_scale in options:
        print(f"{label}")
        print(f"  zoom  : {zoom:.4f} scene units per AU")
        seps = "  ".join(f"{s:5.1f}AU->{s * zoom:.3f}" for s in PLANET_SEPS)
        print(f"  seps  : {seps}")
        print(f"  star  : {STAR_RADIUS}AU -> {STAR_RADIUS * body_scale * zoom:.3f} scene")
        print()

    print("Note: margin=0.5 halves the zoom, so the whole system occupies")
    print("half the frame half-height.  margin is just a shorthand for")
    print("'use this fraction of the frame'.")
    print()


if __name__ == "__main__":
    sysm = build_system()
    print(sysm.tree_str(0.0), "\n")
    sysm.check_motion(RUN_TIME)
    sysm.check_layout()
    print()
    report(sysm)

    config.pixel_width = 960
    config.pixel_height = 540
    config.frame_rate = 10

    # Render each scene to its own file.
    for name, scene_cls in [
        ("linear_auto", LinearAuto),
        ("log_auto", LogAuto),
        ("body_scale", BodyScale),
        ("explicit_range", ExplicitRange),
        ("margin", Margin),
        ("refit", Refit),
    ]:
        config.output_file = f"scaling_{name}.mp4"
        scene = scene_cls()
        scene.render()
        print(f"✓ Animation saved to: {scene.renderer.file_writer.movie_file_path}")

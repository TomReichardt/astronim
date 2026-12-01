#!/usr/bin/env python
"""A planet with rings (demonstrates ConcentricGroup and Ring).

A central planet with two concentric rings, showing how multiple rings
can be attached to display gaps (like Saturn's Cassini division).  Each
ring is a continuous visual annulus drawn by a ``RingArtist``, not a
set of discrete bodies.  This demonstrates the generic ``Group``
tree: a ``ConcentricGroup`` places a central body and its rings at the
same centre, while an ``OrbitGroup`` makes bodies orbit.

Run with:  uv run python examples/ring_planet.py --disable_caching
"""

from manim import ThreeDScene, config

from astronim import (
    ColorQuantity,
    ConcentricGroup,
    OrbitGroup,
    Planet,
    Ring,
    System,
    TimeMap,
)
from astronim.render import (
    ClockArtist,
    SystemView,
    play_progress,
)

RUN_TIME = 15.0
T_END = 1e6  # yr


def build_system() -> System:
    """A planet with two rings and a distant moon (no Manim dependency)."""
    planet = Planet("planet", 1.0, radius=1.0, color=ColorQuantity.blackbody(3000))

    # Two concentric rings with a gap between them (Cassini division).
    ring1 = Ring("ring1", inner=2.0, outer=3.0, color="#c8a86a", opacity=0.7)
    ring2 = Ring("ring2", inner=4.0, outer=5.0, color="#a8c8a8", opacity=0.7)
    rings = ConcentricGroup([planet, ring1, ring2], name="rings")

    # A distant moon orbiting the whole ringed planet.
    moon = Planet("moon", 1e-3, radius=0.2, color="#888888")
    system = OrbitGroup(rings, moon, sep=12.0, ecc=0.0, name="planet+moon")

    return System(system, TimeMap.linear(0, T_END))


class RingPlanetTilted(ThreeDScene):
    """Render a planet with rings."""

    def construct(self):
        self.camera.background_color = "#0b0d12"
        system = build_system()

        view = SystemView(system)
        view.add_artist(view, "clock", ClockArtist(unit="kyr"))

        view.add_to(self)
        self.camera.set_phi(60 * 3.14159 / 180)
        self.wait(1)
        play_progress(self, view, to=1.0, run_time=RUN_TIME)
        self.wait(2)


if __name__ == "__main__":
    sysm = build_system()
    print(sysm.tree_str(0.0), "\n")
    sysm.check_motion(RUN_TIME)
    sysm.check_layout()

    config.pixel_width = 960
    config.pixel_height = 540
    config.frame_rate = 10
    config.output_file = "ring_planet_tilted.mp4"

    scene = RingPlanetTilted()
    scene.render()
    print(f"✓ Animation saved to: {scene.renderer.file_writer.movie_file_path}")

#!/usr/bin/env python
"""A planet with rings (demonstrates RingGroup).

A central planet with two concentric ring bands, showing how multiple
bands can be attached to display gaps (like Saturn's Cassini division).
The ring is a continuous visual annulus drawn by a ``RingArtist``, not
a set of discrete bodies.  This demonstrates the generic ``Group``
tree: a ``RingGroup`` attaches visual ring bands to a parent body,
while an ``OrbitGroup`` makes bodies orbit.

Run with:  uv run python examples/ring_planet.py --disable_caching
"""

from manim import Scene, config

from astronim import (
    Body,
    ColorQuantity,
    OrbitGroup,
    OrbitSystem,
    RingGroup,
    TimeMap,
)
from astronim.render import (
    ClockArtist,
    SystemView,
    default_artists,
    play_progress,
)

RUN_TIME = 15.0
T_END = 1e6  # yr


def build_system() -> OrbitSystem:
    """A planet with two rings and a distant moon (no Manim dependency)."""
    planet = Body("planet", 1.0, radius=1.0, color=ColorQuantity.blackbody(3000))

    # Two concentric ring bands with a gap between them (Cassini division).
    ring = RingGroup(
        planet,
        [
            {"inner": 2.0, "outer": 3.0, "color": "#c8a86a", "opacity": 0.7},
            {"inner": 4.0, "outer": 5.0, "color": "#a8c8a8", "opacity": 0.7},
        ],
        name="rings",
    )

    # A distant moon orbiting the whole ringed planet.
    moon = Body("moon", 1e-3, radius=0.2, color="#888888")
    system = OrbitGroup(ring, moon, sep=12.0, ecc=0.0, name="planet+moon")

    return OrbitSystem(system, TimeMap.linear(0, T_END), speed=None)


class RingPlanet(Scene):
    """Render a planet with rings."""

    def construct(self):
        self.camera.background_color = "#0b0d12"
        system = build_system()

        artists = default_artists(system, guides=True, labels=True, glow=0.4)
        artists.append(ClockArtist(lambda t: f"t = {t / 1e3:.0f} kyr"))
        view = SystemView(system, artists)

        self.add(view)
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
    config.frame_rate = 30
    config.output_file = "ring_planet.mp4"

    scene = RingPlanet()
    scene.render()
    print(f"✓ Animation saved to: {scene.renderer.file_writer.movie_file_path}")

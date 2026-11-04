#!/usr/bin/env python
"""A basic, stable binary star orbit.

Two stars on a circular orbit around their common centre of mass, with a
mass ratio ``q = M2 / M1 = 0.5``.  This is the simplest possible
``Group``: two ``Body`` objects with a fixed separation and zero
eccentricity, rendered with the artist-based layer.

Run with:  uv run python examples/basic_binary.py --disable_caching
"""

from manim import Scene, config

from astronim import (
    Body,
    ColorQuantity,
    FixedOrbits,
    OrbitGroup,
    OrbitSystem,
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
    """A circular binary with mass ratio q = 0.5 (no Manim dependency)."""
    # Primary of 2 Msun and secondary of 1 Msun (q = 0.5) on a ~100 AU
    # circular orbit.
    star1 = Body("star1", 2.0, radius=1.0, color=ColorQuantity.blackbody(6000))
    star2 = Body("star2", 1.0, radius=0.8, color=ColorQuantity.blackbody(4500))

    binary = OrbitGroup(star1, star2, sep=100.0, ecc=0.0, name="binary")

    return OrbitSystem(
        binary, TimeMap.linear(0, T_END),
        speed=FixedOrbits("binary", 10, gamma=1.0),
    )


class BasicBinaryOrbit(Scene):
    """Render a circular binary."""

    def construct(self):
        self.camera.background_color = "#0b0d12"
        system = build_system()

        artists = default_artists(system, guides=True, labels=True, glow=0.6)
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
    config.output_file = "basic_binary.mp4"

    scene = BasicBinaryOrbit()
    scene.render()
    print(f"✓ Animation saved to: {scene.renderer.file_writer.movie_file_path}")


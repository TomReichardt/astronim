#!/usr/bin/env python
"""A basic triple star system.

An inner stable binary (two stars on a circular orbit) with a third,
eccentric star orbiting the pair.  This demonstrates nesting a
``Group`` inside another: the inner binary orbits its own barycentre,
and the whole pair orbits the outer star's barycentre.

Run with:  uv run python examples/triple_star.py --disable_caching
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

RUN_TIME = 20.0
T_END = 1e6  # yr


def build_system() -> OrbitSystem:
    """A hierarchical triple: inner stable binary + eccentric outer star."""
    # Inner binary: two stars on a circular orbit.
    star_a = Body("A", 1.0, radius=0.6, color=ColorQuantity.blackbody(6000))
    star_b = Body("B", 0.8, radius=0.5, color=ColorQuantity.blackbody(5000))
    inner = OrbitGroup(star_a, star_b, sep=20.0, ecc=0.0, name="inner binary")

    # Outer star on an eccentric orbit around the inner pair.
    star_c = Body("C", 1.2, radius=0.7, color=ColorQuantity.blackbody(7000))
    outer = OrbitGroup(inner, star_c, sep=200.0, ecc=0.5, name="outer orbit")

    return OrbitSystem(
        outer, TimeMap.linear(0, T_END),
        speed=FixedOrbits("inner binary", 12, gamma=0.5),
    )


class TripleStar(Scene):
    """Render a hierarchical triple star system."""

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
    config.output_file = "triple_star.mp4"

    scene = TripleStar()
    scene.render()
    print(f"✓ Animation saved to: {scene.renderer.file_writer.movie_file_path}")

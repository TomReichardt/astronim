#!/usr/bin/env python
"""Inspiralling binary orbit animation (robust model).

Two stars on a circular orbit that slowly spirals together as the orbit
decays.  This demonstrates:

  * a ``Group`` whose separation shrinks dramatically (log-interpolated)
    as the orbit decays,
  * a plain ``TimeMap.linear`` and a fixed camera, so the inspiral is
    actually *visible*: ``zoom_to_fit()`` would rescale every frame to
    keep the binary the same size on screen, which cancels the shrinking
    orbit exactly.

Run with:  uv run python examples/inspiralling_binary.py --disable_caching
"""

import numpy as np
from manim import Scene, config

from astronim import (
    Body,
    ColorQuantity,
    FixedOrbits,
    OrbitGroup,
    Quantity,
    System,
    TimeMap,
)
from astronim.render import (
    ClockArtist,
    SystemView,
    play_progress,
)

RUN_TIME = 30.0
T_END = 1e6  # yr


def build_system() -> System:
    """An inspiralling binary (no Manim dependency)."""
    # Separation decays as the orbit loses energy (roughly a power law).
    t = np.array([0, 0.5e6, 0.9e6, 0.99e6, 1.0e6])
    a = Quantity.interp(t, [0.5, 0.3, 0.1, 0.02, 0.005], kind="logpchip", name="a")

    star1 = Body("star1", 1.4, radius=0.01, color=ColorQuantity.blackbody(30000))
    star2 = Body("star2", 1.4, radius=0.01, color=ColorQuantity.blackbody(30000))

    binary = OrbitGroup(star1, star2, sep=a, ecc=0.0, name="binary")

    return System(
        binary,
        TimeMap.linear(0, T_END),
        speed=FixedOrbits("binary", 12, gamma=0.5),
    )


class InspirallingBinary(Scene):
    """Render an inspiralling binary."""

    def construct(self):
        self.camera.background_color = "#0b0d12"
        system = build_system()

        view = SystemView(system)
        view.add_artist(ClockArtist(lambda t: f"t = {t / 1e3:.0f} kyr"))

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
    config.output_file = "inspiralling_binary.mp4"

    scene = InspirallingBinary()
    scene.render()
    print(f"✓ Animation saved to: {scene.renderer.file_writer.movie_file_path}")

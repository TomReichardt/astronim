#!/usr/bin/env python
"""An evolving star with a planetary system.

A star with five planets of different sizes and colours.  The star
evolves from the main sequence to the red-giant branch, growing large
enough to envelope (engulf) the innermost planet.  This demonstrates:

  * ``Quantity`` timelines for the star's evolving mass, radius and
    colour,
  * nested ``Group``s with five planets on circular orbits,
  * a shared length scale (all lengths in AU) so the star's drawn size
    is physically comparable to the orbits and it visibly engulfs the
    inner planet, with ``body_scale`` to keep the planets visible,
  * ``TimeMap.adaptive`` to spend screen time where the star changes
    fastest.

Run with:  uv run python examples/evolving_planets.py --disable_caching
"""

import numpy as np
from manim import ThreeDScene, config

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
from astronim.scale import fit_scale

RUN_TIME = 40.0
T_END = 1.2e9  # yr

# 1 AU in solar radii (radii are given in Rsun below).
RSUN_PER_AU = 215.0

# Planet separations (AU) and radii (Rsun).  The innermost planet sits at
# ~1 AU (~215 Rsun); the star grows past that to envelope it.
PLANET_SEPS = [1.0, 2.0, 4.0, 8.0, 16.0]
PLANET_RADII = [0.5, 1.0, 1.5, 2.0, 2.5]
PLANET_COLORS = ["#4aa3ff", "#7a5cff", "#ff9a4a", "#4affa3", "#ff4a7a"]


def build_system() -> System:
    """An evolving star with five planets (no Manim dependency)."""
    # Star's rough evolution: mass loss, radius growth to the giant branch,
    # and cooling as it leaves the main sequence.
    t = np.array([0, 0.5e9, 0.9e9, 1.0e9, 1.1e9, 1.2e9])
    mass = Quantity.interp(t, [1.0, 1.0, 0.99, 0.95, 0.9, 0.85], kind="pchip", name="mass")
    # Radius in AU (converted from Rsun) so it shares units with the
    # separations (all lengths must be in the same units).
    radius = Quantity.interp(
        t, np.array([1.0, 1.2, 3.0, 8.0, 40.0, 250.0]) / RSUN_PER_AU, kind="logpchip", name="radius"
    )
    teff = Quantity.interp(t, [5778, 5700, 5000, 4000, 3500, 3000], kind="pchip", name="teff")

    star = Body("star", mass, radius=radius, color=ColorQuantity.blackbody(teff))

    # Five planets of different sizes and colours, on circular orbits.
    planets = [
        Body(f"planet{i + 1}", (i + 1) * 1e-3, radius=r / RSUN_PER_AU, color=c)
        for i, (r, c) in enumerate(zip(PLANET_RADII, PLANET_COLORS, strict=False))
    ]

    # Nest the planets around the star, innermost first.
    node = star
    for i, (planet, sep) in enumerate(zip(planets, PLANET_SEPS, strict=False)):
        node = OrbitGroup(node, planet, sep=sep, name=f"orbit{i + 1}")

    # Screen time goes where the star's radius changes fastest.
    time_map = TimeMap.adaptive(0, T_END, [radius], floor=0.3)

    return System(node, time_map, speed=FixedOrbits("orbit1", 8, gamma=0.5))


class EvolvingPlanetsTilted(ThreeDScene):
    """Render an evolving star with a planetary system."""

    def construct(self):
        self.camera.background_color = "#0b0d12"
        system = build_system()

        # All lengths are in AU, so the default linear length scale draws
        # the star's size physically comparable to the orbits: as it grows
        # past ~1 AU it visibly engulfs the inner planet.  The bodies are
        # exaggerated a little so the planets stay visible, and the scale
        # is measured with that exaggeration applied so they still fit.
        view = SystemView(system, unit=fit_scale(system, body_scale=3.0))
        view.add_artist(view, "clock", ClockArtist(unit="Gyr"))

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
    config.output_file = "evolving_planets_tilted.mp4"

    scene = EvolvingPlanetsTilted()
    scene.render()
    print(f"✓ Animation saved to: {scene.renderer.file_writer.movie_file_path}")

#!/usr/bin/env python
"""A supernova in a binary: the orbit responds, the bodies do not jump.

The primary loses most of its mass in an instant.  The pair's orbit is
recomputed from the closed-form element update, so the semi-major axis
widens and the eccentricity grows -- the companion is no longer held as
tightly.

The bodies stay exactly where they were at the moment of the explosion.
The barycentre does not: a mass step moves it, because the ejecta carry
momentum away.  That is the one of the three properties (continuous
positions, fixed barycentre, Keplerian orbits) that can be given up
without corrupting the orbit or teleporting the stars.

Run with:  uv run python examples/supernova_binary.py --disable_caching
"""

from manim import Scene, config

from astronim import (
    Body,
    FixedOrbits,
    OrbitGroup,
    Supernova,
    System,
    TimeMap,
    mass_loss,
)
from astronim.render import ClockArtist, SystemView, play_progress

RUN_TIME = 20.0
T_END = 20.0
T_BOOM = 7.0

M_PRIMARY = 15.0
M_COMPANION = 10.0
M_REMNANT = 1.4
SEP = 3.0
ECC = 0.3


def build_system() -> System:
    """A 15 Msun star collapsing to 1.4 Msun beside a 10 Msun companion."""
    primary = Body("primary", M_PRIMARY, radius=0.5, color="#ffd27f")
    companion = Body("companion", M_COMPANION, radius=0.35, color="#9fd0ff")

    binary = OrbitGroup(primary, companion, sep=SEP, ecc=ECC, name="binary")

    # The event only edits the star.  What the orbit does about it is a
    # separate choice, made here: ``mass_loss`` reshapes the orbit around
    # the bodies so they do not jump.
    boom = Supernova(primary, t=T_BOOM, mass=M_REMNANT, name="boom")
    binary.respond_to(boom, mass_loss)

    return System(
        binary,
        TimeMap.linear(0.0, T_END),
        speed=FixedOrbits("binary", 4, gamma=0.5),
        events=[boom],
    )


class SupernovaBinary(Scene):
    """Render a supernova in a binary."""

    def construct(self):
        self.camera.background_color = "#0b0d12"
        system = build_system()

        view = SystemView(system)
        view.add_artist(view, "clock", ClockArtist(unit="yr", decimals=1))

        # The event's shockwave comes from the registry, so the explosion
        # reads as an explosion rather than as a star quietly changing
        # size.  Restyle it by name.
        view.find("boom", "shockwave").set(max_radius=4.0)

        view.add_to(self)
        self.wait(1)
        play_progress(self, view, to=1.0, run_time=RUN_TIME)
        self.wait(2)


if __name__ == "__main__":
    sysm = build_system()
    print(sysm.tree_str(0.0), "\n")

    print("evolution:")
    for frac in [0.0, 0.25, 0.45, 0.5, 0.55, 0.75, 1.0]:
        t = frac * T_END
        m = float(sysm.get_node_by_name("primary").mass_at(t))
        orbit = sysm.get_node_by_name("binary").placement
        a = float(orbit.sep(t))
        e = float(orbit.ecc(t))
        print(f"  t={t:5.2f} yr  M={m:5.2f}  a={a:5.2f}  e={e:4.2f}")

    print("\nlayout check:")
    sysm.check_layout()

    config.pixel_width = 960
    config.pixel_height = 540
    config.frame_rate = 10
    config.output_file = "supernova_binary.mp4"

    scene = SupernovaBinary()
    scene.render()
    print(f"✓ Animation saved to: {scene.renderer.file_writer.movie_file_path}")

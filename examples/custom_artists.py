#!/usr/bin/env python
"""Customising which artists are displayed.

A star–planet–moon system is used so the reference frames genuinely
differ: the moon orbits the planet, and the planet–moon pair orbits
the star.  This makes the choice of trail frame meaningful.

Shows the different ways to choose the artists a ``SystemView`` draws:

1. **Auto-build (default)** — ``SystemView(system)`` draws everything
   the registry knows about (spheres, labels, orbit guides, barycentre
   markers, rings) plus trails.
2. **Turn trails off / configure them** — ``trails=False``, or a dict
   of keyword arguments to :func:`~astronim.render.trails.trails`
   (e.g. ``frame="parent"`` to draw each trail relative to its parent
   group's barycentre — here the moon's trail is drawn around the
   planet, not the star).
3. **Per-node override** — pass a dict ``{node: [artist, ...]}`` to
   replace the artists for specific nodes while auto-building the rest.
4. **Full manual control** — pass a plain list of ``Artist`` objects
   to draw exactly what you want.

Run with:  uv run python examples/custom_artists.py --disable_caching
"""

from manim import Scene, config

from astronim import (
    ColorQuantity,
    FixedOrbits,
    Moon,
    OrbitGroup,
    Planet,
    Star,
    System,
    TimeMap,
)
from astronim.render import (
    BarycentreArtist,
    ClockArtist,
    OrbitGuideArtist,
    SphereArtist,
    SystemView,
    play_progress,
)

RUN_TIME = 15.0
T_END = 1e6  # yr


def build_system() -> System:
    """A star–planet–moon system (no Manim dependency).

    The moon orbits the planet, and the planet–moon pair orbits the
    star, so each level has its own reference frame.
    """
    star = Star("star", 1.0, radius=0.5, color=ColorQuantity.blackbody(6000))
    planet = Planet("planet", 0.001, radius=0.15, color=ColorQuantity.blackbody(3000))
    moon = Moon("moon", 1e-5, radius=0.05, color=ColorQuantity.blackbody(2000))

    # The moon orbits the planet's barycentre (near the planet).
    planet_moon = OrbitGroup(planet, moon, sep=5.0, ecc=0.0, name="moon orbit")
    # The planet–moon pair orbits the star.
    star_planet = OrbitGroup(star, planet_moon, sep=100.0, ecc=0.0, name="planet orbit")

    return System(
        star_planet,
        TimeMap.linear(0, T_END),
        speed=FixedOrbits("planet orbit", 4, gamma=0.5),
    )


def _clock():
    return ClockArtist(lambda t: f"t = {t / 1e3:.0f} kyr")


class AutoBuild(Scene):
    """Everything the registry knows about, plus trails (the default)."""

    def construct(self):
        self.camera.background_color = "#0b0d12"
        system = build_system()
        view = SystemView(system)
        view.add_artist(_clock())
        self.add(view)
        self.wait(1)
        play_progress(self, view, to=1.0, run_time=RUN_TIME)
        self.wait(2)


class NoTrails(Scene):
    """Auto-build but without trails (spheres, labels, guides, barycentres)."""

    def construct(self):
        self.camera.background_color = "#0b0d12"
        system = build_system()
        view = SystemView(system, trails=False)
        view.add_artist(_clock())
        self.add(view)
        self.wait(1)
        play_progress(self, view, to=1.0, run_time=RUN_TIME)
        self.wait(2)


class ParentFrameTrails(Scene):
    """Trails drawn relative to each parent group's barycentre (closed orbits)."""

    def construct(self):
        self.camera.background_color = "#0b0d12"
        system = build_system()
        view = SystemView(system, trails={"frame": "parent"})
        view.add_artist(_clock())
        self.add(view)
        self.wait(1)
        play_progress(self, view, to=1.0, run_time=RUN_TIME)
        self.wait(2)


class PerNodeOverride(Scene):
    """Override specific nodes; the rest are auto-built.

    Here the star is drawn with a glowing sphere and no label, while
    everything else keeps its defaults.
    """

    def construct(self):
        self.camera.background_color = "#0b0d12"
        system = build_system()
        star = system.find("star")
        view = SystemView(
            system,
            artists={star: [SphereArtist(star, glow=0.8)]},
        )
        view.add_artist(_clock())
        self.add(view)
        self.wait(1)
        play_progress(self, view, to=1.0, run_time=RUN_TIME)
        self.wait(2)


class Manual(Scene):
    """Full manual control: draw exactly this list of artists.

    Here we show the three bodies (with a glow), the orbit guides and
    the barycentre markers — no labels, no trails.
    """

    def construct(self):
        self.camera.background_color = "#0b0d12"
        system = build_system()
        star = system.find("star")
        planet = system.find("planet")
        moon = system.find("moon")
        planet_orbit = system.find("planet orbit")
        moon_orbit = system.find("moon orbit")
        view = SystemView(
            system,
            artists=[
                OrbitGuideArtist(planet_orbit),
                BarycentreArtist(planet_orbit),
                OrbitGuideArtist(moon_orbit),
                BarycentreArtist(moon_orbit),
                SphereArtist(star, glow=0.8),
                SphereArtist(planet, glow=0.8),
                SphereArtist(moon, glow=0.8),
            ],
        )
        view.add_artist(_clock())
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

    # Render each scene to its own file.
    for name, scene_cls in [
        ("auto_build", AutoBuild),
        ("no_trails", NoTrails),
        ("parent_frame_trails", ParentFrameTrails),
        ("per_node_override", PerNodeOverride),
        ("manual", Manual),
    ]:
        config.output_file = f"custom_artists_{name}.mp4"
        scene = scene_cls()
        scene.render()
        print(f"✓ Animation saved to: {scene.renderer.file_writer.movie_file_path}")

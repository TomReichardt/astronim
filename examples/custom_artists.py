#!/usr/bin/env python
"""Customising how the artists look.

A star–planet–moon system is used so the reference frames genuinely
differ: the moon orbits the planet, and the planet–moon pair orbits the
star.  That makes the choice of trail frame meaningful.

Every node builds its own artists, and each artist keeps its look in its
own attributes.  So restyling is just setting an attribute::

    star.artist("sphere").glow = 0.9
    star.artist("label").font_size = 28

Because the look lives on the artist rather than in a dict, a node can
have two artists of the same kind and style them differently, and any
attribute may be a :class:`~astronim.quantities.Quantity` so the look
can follow the physics.

This example walks through the options, one scene per idea:

1. **Defaults** — ``SystemView(system)`` asks each node for its artists
   and draws them as they come.
2. **Styling a node** — set attributes on the node's artists.  Here the
   star gets a bigger halo and a custom label, and the moon loses its
   artists entirely.
3. **Styling the guides** — an ``OrbitGroup``'s guide and barycentre
   marker are separate artists, so each is styled on its own.
4. **Trails** — an ``OrbitGroup`` draws its children's trails, one
   artist per child.  ``frame="parent"`` draws each trail relative to
   the group's barycentre, so the moon's trail closes around the planet.
5. **A custom artist** — subclass :class:`~astronim.render.Artist` and
   override ``update`` to draw something the library does not have.

Run with:  uv run python examples/custom_artists.py --disable_caching
"""

import numpy as np
from manim import Circle, Scene, config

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
    Artist,
    ClockArtist,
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


class Halo(Artist):
    """A soft ring drawn around a body.

    The smallest useful custom artist: it reads the body's position and
    radius from the frame and draws a circle around it.  ``update`` is
    called once per frame with the evaluated ``Frame``, so anything the
    frame knows about is available here.
    """

    role = "halo"

    def __init__(self, body, *, color="#ffd27a", width=2.0, scale=2.2):
        super().__init__()
        self.body, self.scale = body, scale
        self.ring = Circle(radius=1.0, color=color, stroke_width=width, fill_opacity=0.0)
        self.mob.add(self.ring)

    def update(self, frame):
        p = np.asarray(frame.pos[self.body], dtype=float).reshape(3)
        r = float(frame.radius[self.body]) * self.scale
        self.ring.move_to(p).scale_to_fit_width(2.0 * r)
        self.ring.set_stroke(opacity=1.0 if bool(frame.active[self.body]) else 0.0)


class Defaults(Scene):
    """Every node's own artists, drawn as they come."""

    def construct(self):
        self.camera.background_color = "#0b0d12"
        view = SystemView(build_system())
        view.add_artist(ClockArtist(unit="kyr"))
        self.add(view)
        self.wait(1)
        play_progress(self, view, to=1.0, run_time=RUN_TIME)
        self.wait(2)


class StyleNodes(Scene):
    """Style a node by setting attributes on its artists.

    ``SphereArtist`` has ``glow``, ``radius_scale``, ``min_radius`` and
    ``z_index``; ``LabelArtist`` has ``text``, ``font_size``, ``gap`` and
    ``color``.  ``node.artist(role)`` finds the one you mean, and
    ``node.drop(role)`` removes it.
    """

    def construct(self):
        self.camera.background_color = "#0b0d12"
        system = build_system()

        star = system.find("star")
        star.artist("sphere").glow = 0.9
        star.artist("sphere").radius_scale = 1.2
        star.artist("label").font_size = 28
        star.artist("label").color = "#ffd27a"

        # A node with no artists at all.
        system.find("moon").artists = []

        view = SystemView(system)
        view.add_artist(ClockArtist(unit="kyr"))
        self.add(view)
        self.wait(1)
        play_progress(self, view, to=1.0, run_time=RUN_TIME)
        self.wait(2)


class StyleGuides(Scene):
    """An ``OrbitGroup``'s guide and marker are separate artists.

    ``OrbitGuideArtist`` has ``color``, ``width``, ``opacity`` and ``n``
    (how many points sample the ellipse); ``BarycentreArtist`` has
    ``radius``, ``color`` and ``opacity``.  Styling one leaves the other
    alone.
    """

    def construct(self):
        self.camera.background_color = "#0b0d12"
        system = build_system()

        planet_orbit = system.find("planet orbit")
        planet_orbit.artist("guide").color = "#4aa3ff"
        planet_orbit.artist("guide").width = 2.0
        planet_orbit.artist("guide").opacity = 0.6
        planet_orbit.artist("barycentre").radius = 0.06

        moon_orbit = system.find("moon orbit")
        moon_orbit.artist("guide").color = "#ff9a4a"
        moon_orbit.artist("guide").width = 1.5
        moon_orbit.artist("guide").opacity = 0.8
        moon_orbit.artist("barycentre").radius = 0.04

        view = SystemView(system)
        view.add_artist(ClockArtist(unit="kyr"))
        self.add(view)
        self.wait(1)
        play_progress(self, view, to=1.0, run_time=RUN_TIME)
        self.wait(2)


class Trails(Scene):
    """Trails are an orbit's artists, styled like everything else.

    An ``OrbitGroup`` draws one trail per child, so there are two trail
    artists on each group.  ``frame="parent"`` draws a trail relative to
    the group's barycentre, so a nested orbit closes on itself instead
    of spiralling across the screen.
    """

    def construct(self):
        self.camera.background_color = "#0b0d12"
        system = build_system()

        moon_orbit = system.find("moon orbit")
        for trail in (a for a in moon_orbit.artists if a.role == "trail"):
            trail.relative_to = moon_orbit
            trail.orbits = (moon_orbit, 1.0)
            trail.width = 3.0
            trail.opacity = 0.9

        view = SystemView(system)
        view.add_artist(ClockArtist(unit="kyr"))
        self.add(view)
        self.wait(1)
        play_progress(self, view, to=1.0, run_time=RUN_TIME)
        self.wait(2)


class CustomArtist(Scene):
    """A custom artist: subclass ``Artist`` and override ``update``.

    ``Halo`` is added on top of the default artists, so the star keeps
    its sphere and label and gains a ring.  Anything the frame knows
    about — position, radius, active mask, body properties — is
    available in ``update``.
    """

    def construct(self):
        self.camera.background_color = "#0b0d12"
        system = build_system()
        view = SystemView(system)
        view.add_artist(Halo(system.find("star"), color="#ffd27a", scale=2.2))
        view.add_artist(Halo(system.find("planet"), color="#4aa3ff", scale=3.0))
        view.add_artist(ClockArtist(unit="kyr"))
        self.add(view)
        self.wait(1)
        play_progress(self, view, to=1.0, run_time=RUN_TIME)
        self.wait(2)


if __name__ == "__main__":
    sysm = build_system()
    print(sysm.tree_str(0.0), "\n")

    config.pixel_width = 960
    config.pixel_height = 540
    config.frame_rate = 30

    # Render each scene to its own file.
    for name, scene_cls in [
        ("defaults", Defaults),
        ("style_nodes", StyleNodes),
        ("style_guides", StyleGuides),
        ("trails", Trails),
        ("custom_artist", CustomArtist),
    ]:
        config.output_file = f"custom_artists_{name}.mp4"
        scene = scene_cls()
        scene.render()
        print(f"✓ Animation saved to: {scene.renderer.file_writer.movie_file_path}")

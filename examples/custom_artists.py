#!/usr/bin/env python
"""Customising how the artists look.

A star–planet–moon system is used so the reference frames genuinely
differ: the moon orbits the planet, and the planet–moon pair orbits the
star.  That makes the choice of trail frame meaningful.

Every artist takes keyword arguments that change how it draws, and a
node carries them in its ``style`` dict.  One dict styles the whole
node: each artist takes the keys it understands and ignores the rest,
so ``Star("s", style=dict(glow=0.9, font_size=28))`` gives the glow to
the sphere and the font size to the label.

This example walks through the options, one scene per idea:

1. **Defaults** — ``SystemView(system)`` asks each node for its artists
   and draws them as they come.
2. **Styling a node** — pass ``style=`` to the node itself.  Here the
   star gets a bigger halo and a custom label, and the moon loses its
   artists entirely.
3. **Styling the guides** — an ``OrbitGroup``'s ``style`` reaches its
   orbit guide and barycentre marker (colour, width, opacity, size).
4. **Trails** — an ``OrbitGroup`` draws its children's trails, so the
   same ``style`` dict configures them: ``trails=False`` drops them,
   and ``frame="parent"`` draws each trail relative to the group's
   barycentre, so the moon's trail closes around the planet.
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


def build_system(*, styled: bool = False) -> System:
    """A star–planet–moon system (no Manim dependency).

    The moon orbits the planet, and the planet–moon pair orbits the
    star, so each level has its own reference frame.  With ``styled``
    the nodes carry their own look, so the scene needs no artist dict.
    """
    star_style = dict(glow=0.9, radius_scale=1.2, text="primary", font_size=28, color="#ffd27a")
    star = Star("star", 1.0, radius=0.5, color=ColorQuantity.blackbody(6000), style=star_style if styled else None)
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
    """Style a node by giving it a ``style`` dict.

    ``SphereArtist`` takes ``glow``, ``radius_scale``, ``min_radius`` and
    ``z_index``; ``LabelArtist`` takes ``text``, ``font_size``, ``gap``
    and ``color``.  One dict covers both — each artist takes what it
    understands.  ``style=dict(artists=[])`` removes a node's artists
    entirely.
    """

    def construct(self):
        self.camera.background_color = "#0b0d12"
        system = build_system(styled=True)
        system.find("moon").style = dict(artists=[])
        view = SystemView(system)
        view.add_artist(ClockArtist(unit="kyr"))
        self.add(view)
        self.wait(1)
        play_progress(self, view, to=1.0, run_time=RUN_TIME)
        self.wait(2)


class StyleGuides(Scene):
    """An ``OrbitGroup``'s ``style`` reaches its guide and marker.

    ``OrbitGuideArtist`` takes ``color``, ``width``, ``opacity`` and
    ``n`` (how many points sample the ellipse); ``BarycentreArtist``
    takes ``radius``, ``color`` and ``opacity``.  One dict on the group
    styles both.
    """

    def construct(self):
        self.camera.background_color = "#0b0d12"
        system = build_system()
        system.find("planet orbit").style = dict(color="#4aa3ff", width=2.0, opacity=0.6, radius=0.06)
        system.find("moon orbit").style = dict(color="#ff9a4a", width=1.5, opacity=0.8, radius=0.04)
        view = SystemView(system)
        view.add_artist(ClockArtist(unit="kyr"))
        self.add(view)
        self.wait(1)
        play_progress(self, view, to=1.0, run_time=RUN_TIME)
        self.wait(2)


class Trails(Scene):
    """Trails are an orbit's artists, styled like everything else.

    An ``OrbitGroup`` draws its children's trails, so ``style`` on the
    group configures them: ``trails=False`` drops them, ``frame`` picks
    the reference frame (``"lab"`` or ``"parent"``), and ``orbits``,
    ``width`` and ``opacity`` are passed to each
    :class:`~astronim.render.TrailArtist`.
    """

    def construct(self):
        self.camera.background_color = "#0b0d12"
        system = build_system()
        system.find("moon orbit").style = dict(frame="parent", orbits=1.0, width=3.0, opacity=0.9)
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

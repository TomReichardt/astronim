"""Tests for the render layer's artist registry and SystemView assembly."""

import numpy as np
from manim import VGroup

from astronim import Body, Moon, OrbitGroup, Planet, Quantity, Star, System, TimeMap
from astronim.render import (
    Artist,
    BarycentreArtist,
    HotspotArtist,
    LabelArtist,
    OrbitGuideArtist,
    SphereArtist,
    StreamArtist,
    SystemView,
    artists_for,
    register,
)


class _StubArtist(Artist):
    """An artist that does nothing (for registry tests)."""

    def __init__(self, node, system):
        super().__init__()
        self.node = node
        self.mob = VGroup()

    def update(self, frame):
        pass


def _binary():
    a = Body("a", mass=2.0)
    b = Body("b", mass=1.0)
    g = OrbitGroup(a, b, sep=10.0, name="bin")
    return System(g, TimeMap.linear(0.0, 100.0))


class TestRegistry:
    def test_auto_build_defaults(self):
        # SystemView with no artists auto-builds from the registry.
        sys = _binary()
        view = SystemView(sys)
        assert any(isinstance(x, SphereArtist) for x in view.artists)
        assert any(isinstance(x, OrbitGuideArtist) for x in view.artists)
        assert any(isinstance(x, BarycentreArtist) for x in view.artists)
        assert any(isinstance(x, LabelArtist) for x in view.artists)

    def test_plain_list_manual(self):
        # A plain list gives full manual control.
        sys = _binary()
        a = sys.find("a")
        artist = SphereArtist(a)
        view = SystemView(sys, artists=[artist])
        assert view.artists == [artist]

    def test_dict_override(self):
        # A dict overrides specific nodes, auto-builds the rest.
        sys = _binary()
        a = sys.find("a")
        view = SystemView(sys, artists={a: []})
        a_artists = [x for x in view.artists if getattr(x, "body", None) is a]
        assert a_artists == []
        # Other nodes still auto-built.
        assert any(isinstance(x, SphereArtist) for x in view.artists)

    def test_custom_subclass_replaces_inherited(self):
        # Registering for a Body subclass replaces the inherited artists.
        class Star(Body):
            pass

        register(Star, lambda node, system: _StubArtist(node, system))
        a = Star("a", mass=2.0)
        b = Body("b", mass=1.0)
        g = OrbitGroup(a, b, sep=10.0, name="bin")
        sys = System(g, TimeMap.linear(0.0, 100.0))
        view = SystemView(sys)
        # The Star gets exactly one _StubArtist (its registered artist),
        # and no inherited SphereArtist.
        stub = [x for x in view.artists if isinstance(x, _StubArtist)]
        assert len(stub) == 1
        assert stub[0].node is a
        assert not any(isinstance(x, SphereArtist) and getattr(x, "body", None) is a for x in view.artists)
        # The plain Body still gets its defaults.
        b_artists = [x for x in view.artists if getattr(x, "body", None) is b]
        assert any(isinstance(x, SphereArtist) for x in b_artists)
        assert any(isinstance(x, LabelArtist) for x in b_artists)

    def test_artists_for_most_specific(self):
        # artists_for uses the most specific registered class.
        class Star(Body):
            pass

        register(Star, lambda node, system: _StubArtist(node, system))
        a = Star("a")
        artists = artists_for(a, None)
        assert len(artists) == 1
        assert isinstance(artists[0], _StubArtist)

    def test_star_glows_planet_moon_do_not(self):
        # Stars get a glowing sphere by default; planets and moons get a
        # plain sphere.
        star = Star("star", mass=1.0)
        planet = Planet("planet", mass=1e-3)
        moon = Moon("moon", mass=1e-5)
        g = OrbitGroup(star, OrbitGroup(planet, moon, sep=5.0, name="moon orbit"), sep=100.0, name="planet orbit")
        sys = System(g, TimeMap.linear(0.0, 100.0))
        view = SystemView(sys)

        def sphere_for(node):
            return [x for x in view.artists if isinstance(x, SphereArtist) and getattr(x, "body", None) is node]

        star_spheres = sphere_for(star)
        planet_spheres = sphere_for(planet)
        moon_spheres = sphere_for(moon)
        assert len(star_spheres) == 1 and star_spheres[0].glow > 0
        assert len(planet_spheres) == 1 and planet_spheres[0].glow == 0
        assert len(moon_spheres) == 1 and moon_spheres[0].glow == 0


def _transfer_system():
    """A binary whose donor loses mass only in the middle of the animation."""
    done = Quantity.ramp(30.0, 70.0, 0.0, 1.0)
    donor = Body("donor", 2.0 - 0.5 * done, radius=0.3)
    accretor = Body("accretor", 1.0 + 0.5 * done, radius=0.2)
    g = OrbitGroup(donor, accretor, sep=10.0, name="bin")
    return System(g, TimeMap.linear(0.0, 100.0))


class TestStreamArtists:
    """The event artists: a stream of material and the glow where it lands."""

    def test_stream_is_hidden_outside_the_episode(self):
        sys = _transfer_system()
        mdot = sys.find("donor").props["mass"].rate()
        stream = StreamArtist("donor", "accretor", mdot)
        view = SystemView(sys, artists=[stream])
        for s in (0.0, 0.2, 0.8, 1.0):
            view.progress.set_value(s)
            view.refresh()
            assert max(float(d.get_fill_opacity()) for d in stream.dots) == 0.0

    def test_stream_is_visible_during_the_episode(self):
        sys = _transfer_system()
        mdot = sys.find("donor").props["mass"].rate()
        stream = StreamArtist("donor", "accretor", mdot)
        view = SystemView(sys, artists=[stream])
        view.progress.set_value(0.5)
        view.refresh()
        assert max(float(d.get_fill_opacity()) for d in stream.dots) > 0.5

    def test_stream_particles_lie_between_the_two_bodies(self):
        sys = _transfer_system()
        mdot = sys.find("donor").props["mass"].rate()
        stream = StreamArtist("donor", "accretor", mdot, bow=0.0)
        view = SystemView(sys, artists=[stream])
        view.progress.set_value(0.5)
        view.refresh()
        frame = sys.evaluate(0.5)
        p0 = view.camera.apply(frame.pos[sys.find("donor")], zoom=view.camera.zoom_at(0.5))
        p2 = view.camera.apply(frame.pos[sys.find("accretor")], zoom=view.camera.zoom_at(0.5))
        lo, hi = np.minimum(p0, p2), np.maximum(p0, p2)
        for dot in stream.dots:
            c = dot.get_center()
            assert np.all(c >= lo - 1e-6) and np.all(c <= hi + 1e-6)

    def test_stream_particles_advance_with_progress(self):
        sys = _transfer_system()
        mdot = sys.find("donor").props["mass"].rate()
        stream = StreamArtist("donor", "accretor", mdot)
        view = SystemView(sys, artists=[stream])
        view.progress.set_value(0.45)
        view.refresh()
        before = np.array([d.get_center() for d in stream.dots])
        view.progress.set_value(0.46)
        view.refresh()
        after = np.array([d.get_center() for d in stream.dots])
        assert np.abs(after - before).max() > 1e-4

    def test_hotspot_tracks_the_rate(self):
        sys = _transfer_system()
        mdot = sys.find("donor").props["mass"].rate()
        hot = HotspotArtist("accretor", mdot)
        view = SystemView(sys, artists=[hot])
        view.progress.set_value(0.0)
        view.refresh()
        assert float(hot.halo.get_fill_opacity()) == 0.0
        view.progress.set_value(0.5)
        view.refresh()
        assert float(hot.halo.get_fill_opacity()) > 0.3

    def test_hotspot_sits_on_the_accretor(self):
        sys = _transfer_system()
        mdot = sys.find("donor").props["mass"].rate()
        hot = HotspotArtist("accretor", mdot)
        view = SystemView(sys, artists=[hot])
        view.progress.set_value(0.5)
        view.refresh()
        frame = sys.evaluate(0.5)
        expected = view.camera.apply(frame.pos[sys.find("accretor")], zoom=view.camera.zoom_at(0.5))
        assert np.allclose(hot.halo.get_center(), expected, atol=1e-6)

    def test_zero_rate_hides_everything(self):
        # A rate that is identically zero must not divide by zero or draw.
        sys = _transfer_system()
        stream = StreamArtist("donor", "accretor", Quantity.constant(0.0))
        hot = HotspotArtist("accretor", Quantity.constant(0.0))
        view = SystemView(sys, artists=[stream, hot])
        view.progress.set_value(0.5)
        view.refresh()
        assert max(float(d.get_fill_opacity()) for d in stream.dots) == 0.0
        assert float(hot.halo.get_fill_opacity()) == 0.0

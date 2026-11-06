"""Tests for the render layer's artist registry and SystemView assembly."""

from manim import VGroup

from astronim import Body, Moon, OrbitGroup, Planet, Star, System, TimeMap
from astronim.render import (
    Artist,
    BarycentreArtist,
    LabelArtist,
    OrbitGuideArtist,
    SphereArtist,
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

"""Tests for how SystemView assembles artists from the registry."""

import copy

import numpy as np
import pytest

from astronim import Body, Moon, OrbitGroup, Planet, Quantity, Ring, Star, System, TimeMap
from astronim.nodes import Group
from astronim.render import (
    AccretionDiskArtist,
    Artist,
    BarycentreArtist,
    LabelArtist,
    OrbitGuideArtist,
    SphereArtist,
    StreamArtist,
    StreamParticlesArtist,
    SystemView,
    assemble,
    on_frame,
)
from astronim.render.artists.stream import _centreline, _ribbon
from astronim.render.base import vec3


class _StubArtist(Artist):
    """An artist that does nothing (for assembly tests)."""

    def __init__(self, subject, **style):
        super().__init__(subject, name="stub", **style)

    def update_from_frame(self, frame):
        pass


def _binary():
    a = Body("a", mass=2.0)
    b = Body("b", mass=1.0)
    g = OrbitGroup(a, b, sep=10.0, name="bin")
    return System(g, TimeMap.linear(0.0, 100.0))


class TestAssembly:
    def test_auto_build_defaults(self):
        sys = _binary()
        view = SystemView(sys)
        assert any(isinstance(x, SphereArtist) for x in view.artists)
        assert any(isinstance(x, OrbitGuideArtist) for x in view.artists)
        assert any(isinstance(x, BarycentreArtist) for x in view.artists)
        assert any(isinstance(x, LabelArtist) for x in view.artists)

    def test_two_views_do_not_share_mobjects(self):
        sys = _binary()
        v1, v2 = SystemView(sys), SystemView(sys)
        assert v1.artists[0] is not v2.artists[0]
        v1.progress.set_value(0.25)
        v2.progress.set_value(0.75)
        v1.refresh()
        before = v1.artists[0].get_center().copy()
        v2.refresh()
        assert np.allclose(v1.artists[0].get_center(), before)

    def test_a_copied_artist_still_draws_its_node(self):
        sys = _binary()
        a = sys.get_node_by_name("a")
        artist = copy.deepcopy(SystemView(sys).find(a, "sphere")[0])
        assert artist.subject is a
        artist.update_from_frame(sys.evaluate(0.5))

    def test_removing_an_artist_takes_it_out_of_the_view(self):
        sys = _binary()
        a = sys.get_node_by_name("a")
        view = SystemView(sys)
        view.remove_artist(a, "sphere")
        view.remove_artist(a, "label")
        assert view.find(a) == []
        assert any(isinstance(x, SphereArtist) for x in view.artists)

    def test_add_artist_appends_to_the_drawn_set(self):
        sys = _binary()
        a = sys.get_node_by_name("a")
        view = SystemView(sys)
        before = len(view.artists)
        extra = view.add_artist(a, "extra", SphereArtist)
        assert view.artists[-1] is extra
        assert len(view.artists) == before + 1
        assert view.find(a, "extra")[0] is extra

    def test_add_artist_refuses_a_name_that_is_taken(self):
        sys = _binary()
        a = sys.get_node_by_name("a")
        view = SystemView(sys)
        with pytest.raises(KeyError, match="already has an artist"):
            view.add_artist(a, "sphere", SphereArtist)

    def test_replace_artist_swaps_one_for_another(self):
        sys = _binary()
        a = sys.get_node_by_name("a")
        view = SystemView(sys)
        old = view.find(a, "sphere")[0]
        new = view.replace_artist(a, "sphere", _StubArtist)
        assert isinstance(new, _StubArtist)
        assert old not in view.artists
        assert view.find(a, "sphere")[0] is new

    def test_the_view_is_a_subject(self):
        from astronim.render import ClockArtist

        view = SystemView(_binary())
        clock = view.add_artist(view, "clock", ClockArtist)
        assert view.find(view, "clock")[0] is clock
        assert view.find(view) == [clock]
        view.remove_artist(view, "clock")
        assert view.find(view) == []

    def test_add_artist_refuses_a_target_that_names_many_subjects(self):
        # ``Body`` names both stars, so there is no single subject.
        view = SystemView(_binary())
        with pytest.raises(KeyError, match="names 2 subjects"):
            view.add_artist(Body, "extra", SphereArtist)

    def test_removing_an_artist_unpins_it(self):
        # A removed HUD artist must leave the camera's registry.
        from manim import Scene, ThreeDCamera

        from astronim.render import ClockArtist

        class Tilted(Scene):
            def __init__(self, **kwargs):
                super().__init__(camera_class=ThreeDCamera, **kwargs)

            def construct(self):
                pass

        scene = Tilted()
        view = SystemView(_binary())
        clock = view.add_artist(view, "clock", ClockArtist)
        view.add_to(scene)
        assert clock.text in scene.camera.fixed_in_frame_mobjects
        view.remove_artist(view, "clock")
        assert clock.text not in scene.camera.fixed_in_frame_mobjects

    def test_a_dynamic_attribute_is_resolved_per_frame(self):
        # ``glow`` is dynamic, so a Quantity set on it is evaluated per frame.
        sys = _binary()
        a = sys.get_node_by_name("a")
        view = SystemView(sys)
        view.find(a, "sphere").set(glow=Quantity.ramp(0.0, 100.0, 0.2, 1.0))
        widths = []
        for s in (0.0, 1.0):
            view.progress.set_value(s)
            view.refresh()
            widths.append(view.find(a, "sphere")[0].halo.width)
        assert widths[1] > widths[0]

    def test_a_structural_attribute_is_not_dynamic(self):
        # ``layers`` sizes the children, so it is read once in ``__init__``.
        from astronim.render import StreamArtist, StreamParticlesArtist

        assert "layers" not in StreamArtist.dynamic
        assert "n_particles" not in StreamParticlesArtist.dynamic
        assert "stroke_width" in StreamArtist.dynamic

    def test_a_callable_dynamic_attribute_is_resolved_once(self):
        # ``now`` resolves the callable; an artist must not call the result again.
        from astronim.render import WavefrontArtist

        sys = _binary()
        view = SystemView(sys)
        wave = view.add_artist(sys.root, "wavefront", WavefrontArtist, amplitude=lambda t: 1.0)
        view.progress.set_value(0.5)
        view.refresh()
        assert wave.rings[0].get_stroke_opacity() > 0.0

    def test_a_subclass_can_be_restyled_through_kinds(self):
        # A ``kinds`` entry replaces the inherited one outright.
        class Quiet(Body):
            pass

        a = Quiet("a", mass=2.0)
        b = Body("b", mass=1.0)
        g = OrbitGroup(a, b, sep=10.0, name="bin")
        sys = System(g, TimeMap.linear(0.0, 100.0))
        view = SystemView(sys, kinds={Quiet: {"stub": _StubArtist}})
        stub = [x for x in view.artists if isinstance(x, _StubArtist)]
        assert len(stub) == 1
        assert stub[0].subject is a
        assert not any(isinstance(x, SphereArtist) and x.subject is a for x in view.artists)
        b_artists = [x for x in view.artists if x.subject is b]
        assert any(isinstance(x, SphereArtist) for x in b_artists)
        assert any(isinstance(x, LabelArtist) for x in b_artists)

    def test_star_glows_planet_moon_do_not(self):
        star = Star("star", mass=1.0)
        planet = Planet("planet", mass=1e-3)
        moon = Moon("moon", mass=1e-5)
        g = OrbitGroup(star, OrbitGroup(planet, moon, sep=5.0, name="moon orbit"), sep=100.0, name="planet orbit")
        sys = System(g, TimeMap.linear(0.0, 100.0))
        view = SystemView(sys)

        def sphere_for(node):
            return [x for x in view.artists if isinstance(x, SphereArtist) and x.subject is node]

        star_spheres = sphere_for(star)
        planet_spheres = sphere_for(planet)
        moon_spheres = sphere_for(moon)
        assert len(star_spheres) == 1 and star_spheres[0].glow > 0
        assert len(planet_spheres) == 1 and planet_spheres[0].glow == 0
        assert len(moon_spheres) == 1 and moon_spheres[0].glow == 0


class TestWrappingAPlainMobject:
    def test_a_wrapped_mobject_is_an_artist(self):
        # Wrapping keeps one protocol: everything in the view is an Artist.
        from manim import Circle

        sys = _binary()
        a = sys.get_node_by_name("a")
        view = SystemView(sys)
        halo = view.add_artist(a, "halo", on_frame(Circle, radius=0.3))
        assert isinstance(halo, Artist)
        assert isinstance(halo.mobject, Circle)
        assert view.find(a, "halo")[0] is halo

    def test_the_update_function_runs_each_frame(self):
        from manim import Circle

        sys = _binary()
        a = sys.get_node_by_name("a")
        view = SystemView(sys)
        halo = view.add_artist(
            a,
            "halo",
            on_frame(Circle, radius=0.3, update=lambda m, f, s: m.move_to(f.get_node_state(s).pos)),
        )
        view.progress.set_value(0.5)
        view.refresh()
        # The artist receives scene units, so compare against the scaled frame.
        frame = view.system.evaluate(0.5)
        frame.scale = view.unit
        assert np.allclose(halo.mobject.get_center(), frame.get_node_state(a).pos)

    def test_a_static_mobject_needs_no_update(self):
        # A backdrop is drawn as it is; ``update`` is optional.
        from manim import NumberPlane

        sys = _binary()
        view = SystemView(sys)
        grid = view.add_artist(view, "grid", on_frame(NumberPlane, space="hud"))
        view.refresh()
        assert grid.hud is True
        assert grid.mobject.width > 0

    def test_a_copy_drives_the_copy_not_the_original(self):
        # The update closes over the artist, not the mobject.
        from manim import Circle

        sys = _binary()
        a = sys.get_node_by_name("a")
        view = SystemView(sys)
        halo = view.add_artist(
            a,
            "halo",
            on_frame(Circle, radius=0.3, update=lambda m, f, s: m.move_to(f.get_node_state(s).pos)),
        )
        view.refresh()
        before = halo.mobject.get_center().copy()
        clone = copy.deepcopy(halo)
        clone.update_from_frame(sys.evaluate(0.9))
        assert np.allclose(halo.mobject.get_center(), before)
        assert not np.allclose(clone.mobject.get_center(), before)

    def test_space_pins_a_wrapped_mobject(self):
        from manim import Circle, Scene, ThreeDCamera

        class Tilted(Scene):
            def __init__(self, **kwargs):
                super().__init__(camera_class=ThreeDCamera, **kwargs)

            def construct(self):
                pass

        sys = _binary()
        a = sys.get_node_by_name("a")
        view = SystemView(sys)
        halo = view.add_artist(a, "halo", on_frame(Circle, radius=0.3, space="billboard"))
        scene = Tilted()
        view.add_to(scene)
        assert halo.mobject in scene.camera.fixed_orientation_mobjects
        view.remove_artist(a, "halo")
        assert halo.mobject not in scene.camera.fixed_orientation_mobjects

    def test_a_hidden_artist_comes_back(self):
        # ``refresh`` hides an invisible artist; a static artist never sets it back.
        from manim import Circle

        sys = _binary()
        b = sys.get_node_by_name("b")
        view = SystemView(sys)
        blink = view.add_artist(b, "blink", on_frame(Circle, radius=0.2, visible=False))
        view.refresh()
        assert blink.get_fill_opacity() == 0.0
        blink.visible = True
        view.refresh()
        assert blink.get_fill_opacity() > 0.0

    def test_add_time_keywords_win_over_the_factory(self):
        from manim import Circle

        sys = _binary()
        b = sys.get_node_by_name("b")
        view = SystemView(sys)
        big = view.add_artist(b, "big", on_frame(Circle, radius=0.1), radius=0.5)
        assert np.isclose(big.mobject.radius, 0.5)


class TestRegistry:
    """The registry says how each kind of subject looks."""

    def test_a_body_gets_a_sphere_and_a_label(self):
        view = SystemView(_binary())
        a = view.system.get_node_by_name("a")
        assert isinstance(view.find(a, "sphere")[0], SphereArtist)
        assert isinstance(view.find(a, "label")[0], LabelArtist)

    def test_an_orbit_group_gets_a_guide_and_a_barycentre(self):
        view = SystemView(_binary())
        g = view.system.get_node_by_name("bin")
        assert isinstance(view.find(g, "guide")[0], OrbitGuideArtist)
        assert isinstance(view.find(g, "barycentre")[0], BarycentreArtist)

    def test_the_orbit_artists_come_from_the_placement_type(self):
        # A group is a plain ``Group``, so the artists are keyed on its placement.
        from astronim.placements import OrbitPlacement
        from astronim.render.defaults import PLACEMENT_KINDS

        assert set(PLACEMENT_KINDS[OrbitPlacement]) == {"guide", "barycentre", "trail_a", "trail_b"}

    def test_a_group_without_an_orbit_placement_gets_no_orbit_artists(self):
        from astronim import ConcentricGroup, Ring

        g = ConcentricGroup([Body("planet"), Ring("ring", inner=2.0, outer=3.0)], name="conc")
        view = SystemView(System(g, TimeMap.linear(0.0, 1.0)))
        assert view.find(g) == []

    def test_a_placement_artist_may_not_collide_with_a_type_artist(self):
        # Both registries key on ``(subject, name)``, so a clash would overwrite one.
        from astronim.placements import OrbitPlacement

        g = OrbitGroup(Body("a"), Body("b"), sep=10.0, name="bin")
        sys = System(g, TimeMap.linear(0.0, 1.0))
        with pytest.raises(ValueError, match="both its type and its placement"):
            SystemView(
                sys, kinds={Group: {"guide": SphereArtist}}, placement_kinds={OrbitPlacement: {"guide": SphereArtist}}
            )

    def test_a_star_glows_and_a_planet_does_not(self):
        star = Star("star", mass=1.0)
        planet = Planet("planet", mass=1e-3)
        g = OrbitGroup(star, planet, sep=100.0, name="bin")
        view = SystemView(System(g, TimeMap.linear(0.0, 100.0)))
        assert view.find(star, "sphere")[0].glow > 0
        assert view.find(planet, "sphere")[0].glow == 0

    def test_a_plain_node_gets_nothing(self):
        from astronim.nodes import Node

        class Bare(Node):
            def __init__(self):
                self.name = "bare"

        g = Group([Bare()], name="g")
        assert assemble(System(g, TimeMap.linear(0.0, 1.0))) == {}

    def test_an_unknown_name_raises(self):
        # A named lookup on one subject is almost always a typo.
        view = SystemView(_binary())
        a = view.system.get_node_by_name("a")
        with pytest.raises(KeyError, match="nope"):
            view.find(a, "nope")

    def test_artist_accepts_a_name(self):
        view = SystemView(_binary())
        assert view.find("a", "sphere")[0] is view.find(view.system.get_node_by_name("a"), "sphere")[0]

    def test_restyling_one_artist_leaves_the_other_alone(self):
        view = SystemView(_binary())
        star = view.system.get_node_by_name("a")
        view.find(star, "sphere")[0].glow = 0.9
        view.find(star, "label")[0].font_size = 28
        assert view.find(star, "sphere")[0].glow == 0.9
        assert view.find(star, "label")[0].font_size == 28

    def test_two_artists_of_the_same_class_are_independent(self):
        star = Star("s", mass=1.0)
        a = SphereArtist(star, glow=0.9)
        b = SphereArtist(star, glow=0.2)
        assert (a.glow, b.glow) == (0.9, 0.2)

    def test_an_unknown_style_keyword_is_rejected(self):
        star = Star("s", mass=1.0)
        with pytest.raises(TypeError, match="glwo"):
            SphereArtist(star, glwo=0.9)

    def test_manim_machinery_is_not_a_style_keyword(self):
        # ``animation_overrides`` is written into every Mobject subclass by manim.
        star = Star("s", mass=1.0)
        with pytest.raises(TypeError, match="animation_overrides"):
            SphereArtist(star, animation_overrides={})

    def test_a_derived_property_is_not_a_style_keyword(self):
        # ``billboard`` and ``hud`` are read-only views of ``space``.
        star = Star("s", mass=1.0)
        with pytest.raises(TypeError, match="billboard"):
            SphereArtist(star, billboard=True)

    def test_a_class_constant_is_not_a_style_keyword(self):
        from astronim.render import ClockArtist

        with pytest.raises(TypeError, match="UNITS"):
            ClockArtist(UNITS={})

    def test_style_attributes_may_be_quantities(self):
        from astronim.render.base import resolve

        star = Star("s", mass=1.0)
        sys = System(OrbitGroup(star, Body("b"), sep=10.0, name="bin"), TimeMap.linear(0.0, 100.0))
        view = SystemView(sys)
        view.find(star, "sphere")[0].glow = Quantity.ramp(0.0, 100.0, 0.2, 1.0)
        assert np.isclose(resolve(view.find(star, "sphere")[0].glow, sys.evaluate(0.0)), 0.2)
        assert np.isclose(resolve(view.find(star, "sphere")[0].glow, sys.evaluate(1.0)), 1.0)

    def test_visible_may_be_a_quantity(self):
        star = Star("s", mass=1.0)
        sys = System(OrbitGroup(star, Body("b"), sep=10.0, name="bin"), TimeMap.linear(0.0, 100.0))
        view = SystemView(sys)
        view.find(star, "label")[0].visible = Quantity.ramp(0.0, 100.0, 0.0, 1.0)
        assert not view.find(star, "label")[0].shown(sys.evaluate(0.0))
        assert view.find(star, "label")[0].shown(sys.evaluate(1.0))

    def test_remove_artist_removes_one_artist(self):
        sys = _binary()
        a = sys.get_node_by_name("a")
        view = SystemView(sys)
        view.remove_artist(a, "label")
        assert not any(isinstance(x, LabelArtist) and x.subject is a for x in view.artists)
        assert any(isinstance(x, SphereArtist) and x.subject is a for x in view.artists)

    def test_find_set_tweaks_one_artist(self):
        sys = _binary()
        a = sys.get_node_by_name("a")
        view = SystemView(sys)
        view.find(a, "sphere").set(glow=0.7)
        assert view.find(a, "sphere")[0].glow == 0.7

    def test_replace_artist_replaces_one_artist(self):
        sys = _binary()
        a = sys.get_node_by_name("a")
        view = SystemView(sys)
        view.replace_artist(a, "sphere", _StubArtist)
        assert isinstance(view.find(a, "sphere")[0], _StubArtist)

    def test_find_by_class_reaches_every_artist_of_that_class(self):
        view = SystemView(_binary())
        spheres = view.find(SphereArtist)
        assert len(spheres) == 2
        spheres.set(glow=0.5)
        assert all(x.glow == 0.5 for x in view.artists if isinstance(x, SphereArtist))

    def test_find_with_no_target_reaches_everything(self):
        view = SystemView(_binary())
        assert len(view.find()) == len(view.artists)

    def test_find_returns_an_empty_selection_for_no_match(self):
        view = SystemView(_binary())
        assert view.find(Ring, "ring") == []

    def test_set_refuses_a_method(self):
        # ``scale`` is a manim method, not a style attribute.
        view = SystemView(_binary())
        with pytest.raises(AttributeError, match="scale"):
            view.find(SphereArtist).set(scale=2.0)

    def test_set_refuses_an_unknown_attribute(self):
        view = SystemView(_binary())
        with pytest.raises(AttributeError, match="glwo"):
            view.find(SphereArtist).set(glwo=0.9)

    def test_kinds_restyle_a_whole_class(self):
        class Quiet(Body):
            pass

        a = Quiet("a", mass=2.0)
        g = OrbitGroup(a, Body("b", mass=1.0), sep=10.0, name="bin")
        sys = System(g, TimeMap.linear(0.0, 100.0))
        view = SystemView(sys, kinds={Quiet: {"sphere": SphereArtist}})
        assert not any(isinstance(x, LabelArtist) and x.subject is a for x in view.artists)
        assert any(isinstance(x, SphereArtist) and x.subject is a for x in view.artists)

    def test_a_subclass_inherits_the_nearest_entry(self):
        # A Planet has no entry of its own, so it falls back to Body.
        planet = Planet("p", mass=1.0)
        g = OrbitGroup(planet, Body("b", mass=1.0), sep=10.0, name="bin")
        view = SystemView(System(g, TimeMap.linear(0.0, 100.0)))
        assert isinstance(view.find(planet, "sphere")[0], SphereArtist)
        assert isinstance(view.find(planet, "label")[0], LabelArtist)

    def test_physics_modules_do_not_import_the_renderer_at_module_level(self):
        # The tree must stay free of manim: the look lives in the render registry.
        import ast
        import pathlib

        root = pathlib.Path(__file__).resolve().parents[1] / "src" / "astronim"
        for pkg in ("nodes", "bodies", "orbit", "systems", "placements", "events"):
            for f in (root / pkg).rglob("*.py"):
                tree = ast.parse(f.read_text())
                for node in tree.body:
                    mods = []
                    if isinstance(node, ast.ImportFrom) and node.module:
                        mods = [node.module]
                    elif isinstance(node, ast.Import):
                        mods = [a.name for a in node.names]
                    for m in mods:
                        assert "render" not in m, f"{f.name} imports {m} at module level"
                        assert m.split(".")[0] != "manim", f"{f.name} imports manim at module level"

        # The top-level physics modules are not inside a package, so the loop above
        # never saw them.
        for f in root.glob("*.py"):
            if f.name == "__init__.py":
                continue
            tree = ast.parse(f.read_text())
            for node in tree.body:
                mods = []
                if isinstance(node, ast.ImportFrom) and node.module:
                    mods = [node.module]
                elif isinstance(node, ast.Import):
                    mods = [a.name for a in node.names]
                for m in mods:
                    assert "render" not in m, f"{f.name} imports {m} at module level"
                    assert m.split(".")[0] != "manim", f"{f.name} imports manim at module level"


def _transfer_system():
    """A binary whose donor loses mass only in the middle of the animation."""
    done = Quantity.ramp(30.0, 70.0, 0.0, 1.0)
    donor = Body("donor", 2.0 - 0.5 * done, radius=0.3)
    accretor = Body("accretor", 1.0 + 0.5 * done, radius=0.2)
    g = OrbitGroup(donor, accretor, sep=10.0, name="bin")
    return System(g, TimeMap.linear(0.0, 100.0))


def _projected(view):
    """The frame as the artists see it: positions already in scene units."""
    frame = view.system.evaluate(view.progress.get_value())
    frame.scale = view.unit
    return frame


def _solo(view, *artists):
    """Draw only ``artists``, the way ``artists=[...]`` used to.

    The registry builds every default artist, so a test that wants one artist in
    isolation removes the rest first and re-mounts the given instances.
    """
    for subject, name in list(view.by_key):
        view.remove_artist(subject, name)
    for a in artists:
        view.add_artist(a.subject, a.name, a)
    return view


def _disk_line(r_acc, q=0.5, with_sep=False):
    """The stream centreline for a binary with the given accretor radius.

    ``q`` is the accretor-to-donor mass ratio at the midpoint of the episode.
    With ``with_sep`` the projected separation is returned too.
    """
    done = Quantity.ramp(30.0, 70.0, 0.0, 1.0)
    donor = Body("donor", 2.0 - 0.5 * done, radius=0.3)
    accretor = Body("accretor", q * (2.0 - 0.5 * done), radius=r_acc)
    g = OrbitGroup(donor, accretor, sep=10.0, name="bin")
    sys = System(g, TimeMap.linear(0.0, 100.0))
    view = _solo(SystemView(sys))
    view.progress.set_value(0.5)
    view.refresh()
    frame = _projected(view)
    line = _centreline(frame, "donor", "accretor")
    if not with_sep:
        return line
    sep = float(
        np.linalg.norm(
            vec3(frame.get_node_state(sys.get_node_by_name("accretor")).pos)
            - vec3(frame.get_node_state(sys.get_node_by_name("donor")).pos)
        )
    )
    return line, sep


class TestStreamArtists:
    """The event artists: a stream of material and the glow where it lands."""

    def test_stream_is_hidden_outside_the_episode(self):
        sys = _transfer_system()
        mdot = sys.get_node_by_name("donor").props["mass"].rate()
        stream = StreamArtist("donor", "accretor", mdot)
        view = _solo(SystemView(sys), stream)
        for s in (0.0, 0.2, 0.8, 1.0):
            view.progress.set_value(s)
            view.refresh()
            assert max(float(b.get_fill_opacity()) for b in stream.bands) == 0.0

    def test_event_artists_start_hidden(self):
        # The first frame is drawn before ``update`` runs, so artists start invisible.
        sys = _transfer_system()
        mdot = sys.get_node_by_name("donor").props["mass"].rate()
        stream = StreamArtist("donor", "accretor", mdot)
        parts = StreamParticlesArtist("donor", "accretor", mdot)
        disk = AccretionDiskArtist("donor", "accretor", mdot)
        assert max(float(b.get_fill_opacity()) for b in stream.bands) == 0.0
        assert max(float(d.get_fill_opacity()) for d in parts.dots) == 0.0
        assert max(float(r.get_fill_opacity()) for r in disk.rings) == 0.0

    def test_stream_is_visible_during_the_episode(self):
        sys = _transfer_system()
        mdot = sys.get_node_by_name("donor").props["mass"].rate()
        stream = StreamArtist("donor", "accretor", mdot)
        view = _solo(SystemView(sys), stream)
        view.progress.set_value(0.5)
        view.refresh()
        assert max(float(b.get_fill_opacity()) for b in stream.bands) > 0.3

    def test_stream_ribbon_is_a_closed_band(self):
        # The ribbon is one closed path, so its first and last points coincide.
        sys = _transfer_system()
        mdot = sys.get_node_by_name("donor").props["mass"].rate()
        stream = StreamArtist("donor", "accretor", mdot, n_points=40)
        view = _solo(SystemView(sys), stream)
        view.progress.set_value(0.5)
        view.refresh()
        line = _centreline(_projected(view), "donor", "accretor")
        pts = line.sample(40)
        half = np.full(40, 0.1)
        band = _ribbon(pts, half, line.axis)
        assert len(band) == 2 * 40 + 1
        assert np.allclose(band[0], band[-1], atol=1e-9)

    def test_stream_ribbon_widens_at_the_source_by_default(self):
        sys = _transfer_system()
        mdot = sys.get_node_by_name("donor").props["mass"].rate()
        stream = StreamArtist("donor", "accretor", mdot, n_points=40, taper=1.0)
        view = _solo(SystemView(sys), stream)
        view.progress.set_value(0.5)
        view.refresh()
        line = _centreline(_projected(view), "donor", "accretor")
        pts = line.sample(40)
        v = np.linspace(0.0, 1.0, 40)
        half = stream._half_width(v, line.r0, line.r2)
        band = _ribbon(pts, half, line.axis)
        left, right = band[:40], band[40 : 2 * 40][::-1]
        widths = np.linalg.norm(left - right, axis=1)
        assert widths[0] > widths[-1]
        assert np.all(np.diff(widths) < 1e-9)

    def test_stream_ribbon_can_widen_at_the_target(self):
        sys = _transfer_system()
        mdot = sys.get_node_by_name("donor").props["mass"].rate()
        stream = StreamArtist("donor", "accretor", mdot, n_points=40, taper=1.0, wide="target")
        view = _solo(SystemView(sys), stream)
        view.progress.set_value(0.5)
        view.refresh()
        line = _centreline(_projected(view), "donor", "accretor")
        pts = line.sample(40)
        v = np.linspace(0.0, 1.0, 40)
        half = stream._half_width(v, line.r0, line.r2)
        band = _ribbon(pts, half, line.axis)
        left, right = band[:40], band[40 : 2 * 40][::-1]
        widths = np.linalg.norm(left - right, axis=1)
        assert widths[0] < widths[-1]
        assert np.all(np.diff(widths) > -1e-9)

    def test_stream_rejects_an_unknown_wide_end(self):
        sys = _transfer_system()
        mdot = sys.get_node_by_name("donor").props["mass"].rate()
        with pytest.raises(ValueError, match="wide must be"):
            StreamArtist("donor", "accretor", mdot, wide="middle")

    def test_stream_ribbon_spans_the_two_bodies(self):
        # The centreline starts at the donor's centre, hiding the ribbon's flat cap.
        sys = _transfer_system()
        mdot = sys.get_node_by_name("donor").props["mass"].rate()
        stream = StreamArtist("donor", "accretor", mdot)
        view = _solo(SystemView(sys), stream)
        view.progress.set_value(0.5)
        view.refresh()
        frame = _projected(view)
        line = _centreline(frame, "donor", "accretor")
        centre = line.sample(200)
        p0 = vec3(frame.get_node_state(sys.get_node_by_name("donor")).pos)
        p2 = vec3(frame.get_node_state(sys.get_node_by_name("accretor")).pos)
        assert np.linalg.norm(centre[0] - p0) < 1e-6
        assert np.linalg.norm(centre[-1] - p2) >= 0.98 * line.r2

    def test_stream_fades_out_inside_the_disk(self):
        # The stream runs on to its closest approach and feathers to a point.
        sys = _transfer_system()
        mdot = sys.get_node_by_name("donor").props["mass"].rate()
        stream = StreamArtist("donor", "accretor", mdot)
        view = _solo(SystemView(sys), stream)
        view.progress.set_value(0.5)
        view.refresh()
        line = _centreline(_projected(view), "donor", "accretor")
        pts = line.sample(120)
        fade = line.fade(pts)
        d = np.linalg.norm(pts - line.centre, axis=1)
        # Full brightness well outside the disk, nothing at closest approach.
        assert fade[d > line.disk].min() > 0.99
        assert fade[-1] < 0.05
        assert np.all(np.diff(fade) <= 1e-9)

    def test_stream_layers_stop_at_different_depths(self):
        # Each layer is a closed path stopping at its own depth inside the disk.
        sys = _transfer_system()
        mdot = sys.get_node_by_name("donor").props["mass"].rate()
        stream = StreamArtist("donor", "accretor", mdot, layers=4)
        view = _solo(SystemView(sys), stream)
        view.progress.set_value(0.5)
        view.refresh()
        assert len(stream.bands) == 4
        centre = vec3(_projected(view).pos[sys.get_node_by_name("accretor")])
        closest = []
        for band in stream.bands:
            assert len(band.points) > 0
            assert np.linalg.norm(band.points[0] - band.points[-1]) < 1e-6
            closest.append(float(np.linalg.norm(band.points - centre, axis=1).min()))
        # The outer layer runs furthest and the thin bright core stops short.
        assert closest == sorted(closest)
        assert closest[-1] - closest[0] > 0.05

    def test_disk_radius_does_not_depend_on_the_accretor_size(self):
        # The circularisation radius is set by the stream's angular momentum.
        small = _disk_line(r_acc=0.3)
        large = _disk_line(r_acc=2.0)
        assert np.isclose(small.disk, large.disk, rtol=1e-6)

    def test_disk_radius_grows_with_the_mass_ratio(self):
        assert _disk_line(r_acc=0.3, q=1.0).disk > _disk_line(r_acc=0.3, q=0.2).disk

    def test_disk_radius_matches_the_standard_formula(self):
        # r_circ = b1**4 / m2, with b1 the L1-to-accretor distance, in units of the
        # separation (Lubow & Shu 1975; Flannery 1975).  For q = 1, r_circ = 0.125a.
        line, sep = _disk_line(r_acc=0.3, q=1.0, with_sep=True)
        assert np.isclose(line.disk / sep, 0.125, rtol=1e-6)

    def test_a_stream_absorbed_by_the_star_leaves_only_a_thin_ring(self):
        # Material that would circularise inside the accretor is swallowed.
        line = _disk_line(r_acc=2.0)
        assert line.disk < line.r2

    def test_particles_are_hidden_outside_the_episode(self):
        sys = _transfer_system()
        mdot = sys.get_node_by_name("donor").props["mass"].rate()
        parts = StreamParticlesArtist("donor", "accretor", mdot)
        view = _solo(SystemView(sys), parts)
        for s in (0.0, 0.2, 0.8, 1.0):
            view.progress.set_value(s)
            view.refresh()
            assert max(float(d.get_fill_opacity()) for d in parts.dots) == 0.0

    def test_particles_stay_inside_the_ribbon(self):
        # The particles scatter across the width but stay inside the band.
        sys = _transfer_system()
        mdot = sys.get_node_by_name("donor").props["mass"].rate()
        parts = StreamParticlesArtist("donor", "accretor", mdot)
        view = _solo(SystemView(sys), parts)
        view.progress.set_value(0.5)
        view.refresh()
        line = _centreline(_projected(view), "donor", "accretor")
        centre = line.sample(400)
        for dot in parts.dots:
            c = dot.get_center()
            assert np.min(np.linalg.norm(centre - c, axis=1)) < 0.25

    def test_particles_scatter_across_the_width(self):
        # A fixed random lateral offset per particle, so the stream reads as a band.
        sys = _transfer_system()
        mdot = sys.get_node_by_name("donor").props["mass"].rate()
        parts = StreamParticlesArtist("donor", "accretor", mdot, n_particles=40)
        view = _solo(SystemView(sys), parts)
        view.progress.set_value(0.5)
        view.refresh()
        line = _centreline(_projected(view), "donor", "accretor")
        centre = line.sample(400)
        off = np.array([np.min(np.linalg.norm(centre - d.get_center(), axis=1)) for d in parts.dots])
        assert off.max() > 0.02
        assert len(np.unique(np.round(parts.lateral, 6))) > 1

    def test_particles_are_sized_off_the_larger_body(self):
        # Sizing off the smaller body makes the dots sub-pixel.
        sys = _transfer_system()
        mdot = sys.get_node_by_name("donor").props["mass"].rate()
        parts = StreamParticlesArtist("donor", "accretor", mdot, particle_size=0.09)
        view = _solo(SystemView(sys), parts)
        view.progress.set_value(0.5)
        view.refresh()
        line = _centreline(_projected(view), "donor", "accretor")
        assert line.r0 > line.r2
        expected = 0.09 * line.r0
        for dot in parts.dots:
            rad = float(np.linalg.norm(dot.points - dot.get_center(), axis=1).max())
            assert rad > 0.5 * expected

    def test_particles_advance_with_progress(self):
        sys = _transfer_system()
        mdot = sys.get_node_by_name("donor").props["mass"].rate()
        parts = StreamParticlesArtist("donor", "accretor", mdot)
        view = _solo(SystemView(sys), parts)
        view.progress.set_value(0.45)
        view.refresh()
        before = np.array([d.get_center() for d in parts.dots])
        view.progress.set_value(0.46)
        view.refresh()
        after = np.array([d.get_center() for d in parts.dots])
        assert np.abs(after - before).max() > 1e-4

    def test_zero_rate_hides_everything(self):
        # A zero rate must not divide by zero.
        sys = _transfer_system()
        stream = StreamArtist("donor", "accretor", Quantity.constant(0.0))
        parts = StreamParticlesArtist("donor", "accretor", Quantity.constant(0.0))
        disk = AccretionDiskArtist("donor", "accretor", Quantity.constant(0.0))
        view = _solo(SystemView(sys), stream, parts, disk)
        view.progress.set_value(0.5)
        view.refresh()
        assert max(float(b.get_fill_opacity()) for b in stream.bands) == 0.0
        assert max(float(d.get_fill_opacity()) for d in parts.dots) == 0.0
        assert max(float(r.get_fill_opacity()) for r in disk.rings) == 0.0

    def test_disk_is_hidden_outside_the_episode(self):
        sys = _transfer_system()
        mdot = sys.get_node_by_name("donor").props["mass"].rate()
        disk = AccretionDiskArtist("donor", "accretor", mdot)
        view = _solo(SystemView(sys), disk)
        for s in (0.0, 0.2, 0.8, 1.0):
            view.progress.set_value(s)
            view.refresh()
            assert max(float(r.get_fill_opacity()) for r in disk.rings) == 0.0

    def test_disk_sits_on_the_accretor(self):
        sys = _transfer_system()
        mdot = sys.get_node_by_name("donor").props["mass"].rate()
        disk = AccretionDiskArtist("donor", "accretor", mdot)
        view = _solo(SystemView(sys), disk)
        view.progress.set_value(0.5)
        view.refresh()
        frame = _projected(view)
        expected = frame.get_node_state(sys.get_node_by_name("accretor")).pos
        assert np.allclose(disk.rings[0].get_center(), expected, atol=1e-6)

    def test_disk_starts_at_the_accretor_surface(self):
        sys = _transfer_system()
        mdot = sys.get_node_by_name("donor").props["mass"].rate()
        disk = AccretionDiskArtist("donor", "accretor", mdot)
        view = _solo(SystemView(sys), disk)
        view.progress.set_value(0.5)
        view.refresh()
        line = _centreline(_projected(view), "donor", "accretor")
        centre = disk.rings[0].get_center()
        radii = np.linalg.norm(disk.rings[0].points - centre, axis=1)
        assert np.isclose(radii.min(), line.r2, rtol=1e-3)

    def test_disk_fades_outward(self):
        # Brightest at the inner edge, so the stream blends into the outer rim.
        sys = _transfer_system()
        mdot = sys.get_node_by_name("donor").props["mass"].rate()
        disk = AccretionDiskArtist("donor", "accretor", mdot, layers=4)
        view = _solo(SystemView(sys), disk)
        view.progress.set_value(0.5)
        view.refresh()
        ops = [float(r.get_fill_opacity()) for r in disk.rings]
        assert ops[0] > ops[-1]
        assert np.all(np.diff(ops) < 1e-9)


def _ringed():
    """A planet with one ring."""
    from astronim import ConcentricGroup, Ring

    planet = Body("planet", mass=1.0, radius=0.5)
    ring = Ring("rings", inner=1.0, outer=2.0)
    system = System(ConcentricGroup((planet, ring), name="sys"), TimeMap.linear(0.0, 100.0))
    return SystemView(system)


def _extents(points):
    """The ``(x, y)`` extent of a point cloud, centred on its mean."""
    d = points - points.mean(axis=0)
    return float(d[:, 0].max() - d[:, 0].min()), float(d[:, 1].max() - d[:, 1].min())


class TestRingArtist:
    def test_ring_is_a_circle_from_above(self):
        # The ring is built flat, so a top-down camera draws it as a circle.
        from astronim.render.artists.ring import RingArtist

        view = _ringed()
        art = next(a for a in view.artists if isinstance(a, RingArtist))
        x, y = _extents(art.ann.points)
        assert np.isclose(x, y)

    def test_ring_lies_flat_in_the_equatorial_plane(self):
        # The ring is not pre-foreshortened; the camera does the foreshortening.
        from astronim.render.artists.ring import RingArtist

        view = _ringed()
        art = next(a for a in view.artists if isinstance(a, RingArtist))
        assert np.allclose(art.ann.points[:, 2], 0.0)

    def test_ring_keeps_its_radii(self):
        from astronim.render.artists.ring import RingArtist

        view = _ringed()
        art = next(a for a in view.artists if isinstance(a, RingArtist))
        x, _ = _extents(art.ann.points)
        assert np.isclose(x, 2.0 * 2.0 * view.unit)


class TestBillboarding:
    """Which artists face the viewer, and which foreshorten.

    A sphere's disc must stay circular however the camera is tilted; a ring lies
    in a plane, so it must foreshorten; a clock is screen furniture, so it must
    not move at all.
    """

    @staticmethod
    def _tilted_camera():
        from manim import DEGREES, ThreeDCamera

        cam = ThreeDCamera()
        cam.phi_tracker.set_value(65 * DEGREES)
        cam.theta_tracker.set_value(-30 * DEGREES)
        cam.focal_distance = 1e9
        cam.reset_rotation_matrix()
        return cam

    def test_a_sphere_is_billboarded(self):
        from astronim.render.artists.sphere import SphereArtist

        view = _ringed()
        art = next(a for a in view.artists if isinstance(a, SphereArtist))
        assert art.billboard is True

    def test_a_ring_is_not_billboarded(self):
        from astronim.render.artists.ring import RingArtist

        view = _ringed()
        art = next(a for a in view.artists if isinstance(a, RingArtist))
        assert art.billboard is False

    def test_a_clock_is_hud(self):
        from astronim.render import ClockArtist

        assert ClockArtist().hud is True

    def test_a_caption_is_hud(self):
        from astronim.render import CaptionArtist

        sys = _binary()
        assert CaptionArtist(sys.get_node_by_name("a")).hud is True

    def test_a_starfield_is_hud(self):
        from astronim.render import StarfieldArtist

        assert StarfieldArtist().hud is True

    def test_billboarding_keeps_a_sphere_circular(self):
        from astronim.render.artists.sphere import SphereArtist

        cam = self._tilted_camera()
        view = _ringed()
        art = next(a for a in view.artists if isinstance(a, SphereArtist))
        cam.add_fixed_orientation_mobjects(art)
        x, y = _extents(cam.transform_points_pre_display(art, art.disc.points.copy()))
        assert np.isclose(x, y)

    def test_a_ring_foreshortens_under_the_same_camera(self):
        from astronim.render.artists.ring import RingArtist

        cam = self._tilted_camera()
        view = _ringed()
        art = next(a for a in view.artists if isinstance(a, RingArtist))
        x, y = _extents(cam.transform_points_pre_display(art, art.ann.points.copy()))
        assert not np.isclose(x, y)

    def test_add_to_registers_billboards_on_a_three_d_camera(self):
        from manim import Scene, ThreeDCamera

        from astronim.render.artists.sphere import SphereArtist

        class Tilted(Scene):
            def __init__(self, **kwargs):
                super().__init__(camera_class=ThreeDCamera, **kwargs)

            def construct(self):
                pass

        scene = Tilted()
        view = _ringed()
        view.add_to(scene)
        art = next(a for a in view.artists if isinstance(a, SphereArtist))
        assert art in scene.camera.fixed_orientation_mobjects

    def test_add_to_pins_hud_on_a_three_d_camera(self):
        from manim import Scene, ThreeDCamera

        from astronim.render import ClockArtist

        class Tilted(Scene):
            def __init__(self, **kwargs):
                super().__init__(camera_class=ThreeDCamera, **kwargs)

            def construct(self):
                pass

        scene = Tilted()
        view = _ringed()
        clock = view.add_artist(view, "clock", ClockArtist)
        view.add_to(scene)
        assert clock.text in scene.camera.fixed_in_frame_mobjects

    def test_add_to_works_on_a_plain_scene(self):
        # A 2D camera ignores z, so there is nothing to register.
        from manim import Scene

        class Flat(Scene):
            def construct(self):
                pass

        scene = Flat()
        view = _ringed()
        view.add_to(scene)
        assert view in scene.mobjects

    def test_an_artist_added_after_add_to_is_still_pinned(self):
        # A clock added after ``add_to`` must still be pinned, or it drifts.
        from manim import Scene, ThreeDCamera

        from astronim.render import ClockArtist

        class Tilted(Scene):
            def __init__(self, **kwargs):
                super().__init__(camera_class=ThreeDCamera, **kwargs)

            def construct(self):
                pass

        scene = Tilted()
        view = _ringed()
        view.add_to(scene)
        clock = view.add_artist(view, "extra_clock", ClockArtist)
        assert clock.text in scene.camera.fixed_in_frame_mobjects

    def test_a_billboard_added_after_add_to_is_still_pinned(self):
        from manim import Scene, ThreeDCamera

        from astronim.render.artists.sphere import SphereArtist

        class Tilted(Scene):
            def __init__(self, **kwargs):
                super().__init__(camera_class=ThreeDCamera, **kwargs)

            def construct(self):
                pass

        scene = Tilted()
        view = _ringed()
        view.add_to(scene)
        extra = view.add_artist(view.system.get_node_by_name("planet"), "extra", SphereArtist)
        assert extra in scene.camera.fixed_orientation_mobjects


class TestPinToFrame:
    """A HUD or billboard mobject must stay registered as it changes.

    manim registers the submobjects that exist when you call it.  A ``Text``
    rebuilt with ``become`` gets new glyphs that are not in the registry, so they
    get projected like ordinary geometry and drift.  ``pin_to_frame`` keeps the
    registry in step with the family.
    """

    @staticmethod
    def _camera():
        from manim import ThreeDCamera

        return ThreeDCamera()

    def test_registering_once_misses_new_glyphs(self):
        # The bug, stated as a test.
        from manim import Text

        cam = self._camera()
        text = Text("t = 0 kyr", font_size=24)
        cam.add_fixed_in_frame_mobjects(text)
        text.become(Text("t = 250 kyr", font_size=24))
        assert set(text.get_family()) - cam.fixed_in_frame_mobjects

    def test_pin_to_frame_covers_new_glyphs(self):
        from manim import Text

        from astronim.render import pin_to_frame

        cam = self._camera()
        text = Text("t = 0 kyr", font_size=24)
        pin_to_frame(cam, text)
        text.become(Text("t = 250 kyr", font_size=24))
        text.update(0)
        assert not set(text.get_family()) - cam.fixed_in_frame_mobjects

    def test_pin_to_frame_covers_new_glyphs_for_a_billboard(self):
        from manim import Text

        from astronim.render import pin_to_frame

        cam = self._camera()
        text = Text("1.0", font_size=24)
        pin_to_frame(cam, text, billboard=True)
        text.become(Text("12.5", font_size=24))
        text.update(0)
        assert not set(text.get_family()) - set(cam.fixed_orientation_mobjects)

    def test_pin_to_frame_drops_glyphs_that_go_away(self):
        from manim import Text

        from astronim.render import pin_to_frame

        cam = self._camera()
        text = Text("t = 250 kyr", font_size=24)
        pin_to_frame(cam, text)
        text.become(Text("t = 0", font_size=24))
        text.update(0)
        assert not set(cam.fixed_in_frame_mobjects) - set(text.get_family())

    def test_pin_to_frame_is_a_no_op_on_a_plain_camera(self):
        from manim import Camera, Text

        from astronim.render import pin_to_frame

        cam = Camera()
        text = Text("t = 0", font_size=24)
        assert pin_to_frame(cam, text) is text

    def test_a_clock_stays_registered_as_it_ticks(self):
        from manim import Scene, ThreeDCamera

        from astronim.render import ClockArtist

        class Tilted(Scene):
            def __init__(self, **kwargs):
                super().__init__(camera_class=ThreeDCamera, **kwargs)

            def construct(self):
                pass

        scene = Tilted()
        view = _ringed()
        clock = view.add_artist(view, "clock", ClockArtist, unit="kyr")
        view.add_to(scene)
        for step in range(1, 6):
            view.progress.set_value(step / 5)
            view.refresh()
            clock.update(0)
            assert not set(clock.get_family()) - scene.camera.fixed_in_frame_mobjects


class TestPipeline:
    """The four steps of building a visualisation, each usable alone."""

    def test_assemble_is_a_plain_function(self):
        artists = assemble(_binary())
        assert any(isinstance(x, SphereArtist) for x in artists.values())

    def test_assemble_matches_what_the_view_builds(self):
        # The view adds its own furniture (a clock, a backdrop) on top.
        sys = _binary()
        view = SystemView(sys)
        system_artists = [a for (subject, _), a in view.by_key.items() if subject is not view]
        assert [type(a) for a in assemble(sys).values()] == [type(a) for a in system_artists]

    def test_trails_come_from_the_orbit_group(self):
        from astronim.render import TrailArtist

        sys = _binary()
        assert any(isinstance(a, TrailArtist) for a in assemble(sys).values())
        bin_ = sys.get_node_by_name("bin")
        view = SystemView(sys)
        view.remove_artist(bin_, "trail_a")
        view.remove_artist(bin_, "trail_b")
        assert not any(isinstance(a, TrailArtist) for a in view.artists)

    def test_trail_style_reaches_the_trail(self):
        from astronim.render import TrailArtist

        sys = _binary()
        bin_ = sys.get_node_by_name("bin")
        view = SystemView(sys)
        view.find(bin_, "trail_a").set(stroke_width=3.0)
        trail = view.find(bin_, "trail_a")[0]
        assert isinstance(trail, TrailArtist)
        assert trail.stroke_width == 3.0
        assert trail.orbits == (bin_, 0.85)

    def test_fit_scale_is_a_plain_function(self):
        from astronim.scale import fit_scale

        assert fit_scale(_binary(), (14.0, 8.0)) > 0

    def test_the_view_fits_the_system_by_default(self):
        from astronim.scale import fit_scale

        sys = _binary()
        assert np.isclose(SystemView(sys).unit, fit_scale(sys, (14.0, 8.0)))

    def test_to_scene_is_the_identity_at_scale_one(self):
        # A frame with no scale leaves points alone, so nothing is converted twice.
        frame = _binary().evaluate(0.0)
        frame.scale = 1.0
        pts = np.array([[1.0, 2.0, 0.0]])
        assert np.allclose(frame.to_scene(pts), pts)

    def test_to_scene_matches_the_node_state(self):
        sys = _binary()
        frame = sys.evaluate(0.5)
        a = sys.get_node_by_name("a")
        assert np.allclose(frame.to_scene(frame.pos[a]), frame.get_node_state(a).pos)


class TestReleasedOrbit:
    """A ``then`` orbit's artists stop drawing when the orbit does."""

    def _released(self):
        from astronim import Free, Supernova
        from astronim.placements import OrbitPlacement

        a, b = Body("a", mass=2.0, radius=0.3), Body("b", mass=1.0, radius=0.1)
        orbit = OrbitPlacement(10.0)
        g = OrbitGroup(a, b, sep=10.0, name="bin")
        boom = Supernova(b, t=50.0)
        g.placement = orbit.then(boom.t, Free())
        return System(g, TimeMap.linear(0.0, 100.0), events=[boom]), g, b

    def test_the_orbit_artists_are_found_through_the_composite(self):
        sys, g, _ = self._released()
        view = SystemView(sys)
        for name in ("guide", "barycentre", "trail_a", "trail_b"):
            assert view.find(g, name), name

    def test_the_orbit_artists_are_hidden_after_the_release(self):
        sys, g, _ = self._released()
        view = SystemView(sys)
        for name in ("guide", "barycentre", "trail_a", "trail_b"):
            artist = view.find(g, name)[0]
            assert artist.shown(sys.evaluate(0.1)), name
            assert not artist.shown(sys.evaluate(0.9)), name

    def test_the_shockwave_stays_visible_after_the_star_is_gone(self):
        sys, g, star = self._released()
        view = SystemView(sys)
        wave = view.find("Supernova(b at t=50)", "shockwave")[0]
        frame = sys.evaluate(0.55)
        assert float(frame.get_node_state(star).radius) == 0.0
        assert wave.shown(frame)

    def test_a_plain_orbit_group_keeps_its_artists_visible(self):
        view = SystemView(_binary())
        g = view.system.get_node_by_name("bin")
        assert view.find(g, "guide")[0].shown(view.system.evaluate(1.0))

"""Tests for how SystemView assembles artists from the registry."""

import copy

import numpy as np
import pytest
from shapely import Polygon

from astronim import Body, Moon, OrbitGroup, Planet, Quantity, Ring, Star, System, TimeMap
from astronim.events import MassTransfer
from astronim.nodes import Group
from astronim.render import (
    AccretionDiskArtist,
    Artist,
    BarycentreArtist,
    LabelArtist,
    OrbitGuideArtist,
    SphereArtist,
    StarArtist,
    StreamArtist,
    StreamParticlesArtist,
    SystemView,
    assemble,
    on_frame,
)
from astronim.render.artists.roche import H0, TIP_RATIO, roche_path, roche_shape, roche_widths
from astronim.render.base import binary_frame, flat3, vec3
from astronim.render.defaults import _roche_donor
from astronim.roche import roche_curve, roche_lobe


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
        # ``shells`` sizes the children, so it is read once in ``__init__``.
        from astronim.render import StreamArtist, StreamParticlesArtist

        assert "shells" not in StreamArtist.dynamic
        assert "n_particles" not in StreamParticlesArtist.dynamic
        assert "taper" in StreamArtist.dynamic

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
        # A ``kinds`` entry merges by artist name, so dropping the inherited
        # ones takes an explicit ``None``.
        class Quiet(Body):
            pass

        a = Quiet("a", mass=2.0)
        b = Body("b", mass=1.0)
        g = OrbitGroup(a, b, sep=10.0, name="bin")
        sys = System(g, TimeMap.linear(0.0, 100.0))
        view = SystemView(sys, kinds={Quiet: {"sphere": None, "label": None, "stub": _StubArtist}})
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

    def test_a_style_may_be_a_value_tracker(self):
        # A tracker is not callable but has ``get_value``, so ``resolve`` must
        # test for both.  This is what lets ``play(tracker.animate...)``
        # animate a style.
        from manim import ValueTracker

        from astronim.render.base import resolve

        star = Star("s", mass=1.0)
        sys = System(OrbitGroup(star, Body("b"), sep=10.0, name="bin"), TimeMap.linear(0.0, 100.0))
        tracker = ValueTracker(0.25)
        assert np.isclose(resolve(tracker, sys.evaluate(0.0)), 0.25)
        tracker.set_value(0.75)
        assert np.isclose(resolve(tracker, sys.evaluate(1.0)), 0.75)

    def test_a_plain_value_is_returned_unchanged(self):
        from astronim.render.base import resolve

        star = Star("s", mass=1.0)
        sys = System(OrbitGroup(star, Body("b"), sep=10.0, name="bin"), TimeMap.linear(0.0, 100.0))
        assert resolve(0.4, sys.evaluate(0.0)) == 0.4

    def test_a_quantity_is_still_resolved_as_a_callable(self):
        # A Quantity is callable and has no ``get_value``; the tracker branch
        # must not shadow it.
        from astronim.render.base import resolve

        star = Star("s", mass=1.0)
        sys = System(OrbitGroup(star, Body("b"), sep=10.0, name="bin"), TimeMap.linear(0.0, 100.0))
        assert np.isclose(resolve(Quantity.ramp(0.0, 100.0, 0.2, 1.0), sys.evaluate(1.0)), 1.0)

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

    def test_set_accepts_a_quantity(self):
        # A dynamic style may be a Quantity, exactly as in the constructor.
        view = SystemView(_binary())
        view.find(SphereArtist).set(glow=Quantity.ramp(0.0, 100.0, 0.2, 1.0))
        assert isinstance(view.find(SphereArtist)[0].glow, Quantity)

    def test_set_can_replace_a_quantity(self):
        # Testing the *current* value for callability would reject this: a
        # Quantity is callable, so the artist could never be restyled again.
        view = SystemView(_binary())
        view.find(SphereArtist).set(glow=Quantity.ramp(0.0, 100.0, 0.2, 1.0))
        view.find(SphereArtist).set(glow=0.7)
        assert view.find(SphereArtist)[0].glow == 0.7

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
        view = SystemView(sys, kinds={Quiet: {"sphere": SphereArtist, "label": None}})
        assert not any(isinstance(x, LabelArtist) and x.subject is a for x in view.artists)
        assert any(isinstance(x, SphereArtist) and x.subject is a for x in view.artists)

    def test_a_malformed_kinds_entry_names_the_accepted_shapes(self):
        # A wrong value used to fail deep in manim with "'str' object has no
        # attribute 'items'".  The message must say what a valid entry is.
        sys = _binary()
        for bad in ("sphere", 42, (SphereArtist, {"glow": 0.5}, "extra")):
            with pytest.raises(TypeError, match="registry entry must be"):
                SystemView(sys, kinds={Body: {"sphere": bad}})
        with pytest.raises(TypeError, match="must be a dict of"):
            SystemView(sys, kinds={Body: "sphere"})

    def test_a_kinds_entry_merges_by_artist_name(self):
        # ``{Star: {"label": None}}`` drops the label and leaves the sphere:
        # the entry merges with the default instead of replacing it.
        star = Star("s", mass=2.0)
        g = OrbitGroup(star, Body("b", mass=1.0), sep=10.0, name="bin")
        view = SystemView(System(g, TimeMap.linear(0.0, 100.0)), kinds={Star: {"label": None}})
        assert isinstance(view.find(star, "sphere")[0], SphereArtist)
        with pytest.raises(KeyError, match="has no artist 'label'"):
            view.find(star, "label")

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


def _transfer_event():
    """The same binary, with the mass transfer declared as an event.

    The event is what makes the donor a Roche lobe, so a test about the defaults
    needs it; a test about the stream alone does not.
    """
    donor, accretor = Body("donor", 2.0, radius=0.3), Body("accretor", 1.0, radius=0.2)
    g = OrbitGroup(donor, accretor, sep=10.0, name="bin")
    tr = MassTransfer(donor, accretor, start=30.0, stop=70.0, amount=0.5)
    return System(g, TimeMap.linear(0.0, 100.0), events=[tr])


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


def _straight_path(frame):
    """A path with no Roche code in it: a straight line from the donor."""
    p0 = vec3(frame.get_node_state(frame.system.get_node_by_name("donor")).pos)
    p2 = vec3(frame.get_node_state(frame.system.get_node_by_name("accretor")).pos)
    return p0 + np.linspace(0.0, 1.0, 60)[:, None] * (p2 - p0)


def _roche_path(frame):
    """The ballistic trajectory, in world points."""
    sysm = frame.system
    donor, acc = sysm.get_node_by_name("donor"), sysm.get_node_by_name("accretor")
    e1, sep, q = binary_frame(frame, donor, acc)
    p0 = vec3(frame.get_node_state(donor).pos)
    curve = roche_curve(q, roche_lobe(q).r_full, 0.02, n=200)
    e2 = np.array([-e1[1], e1[0], 0.0])
    return p0 + curve.pts[:, :1] * sep * e1 + curve.pts[:, 1:2] * sep * e2


def _stream(sys, **style):
    """A stream on the transfer system, with the Roche path and shape."""
    donor, acc = sys.get_node_by_name("donor"), sys.get_node_by_name("accretor")
    mdot = donor.props["mass"].rate()
    return StreamArtist(
        donor,
        _roche_path,
        mdot,
        shape=roche_shape(donor, acc, fill=1.0),
        **style,
    )


class TestStreamArtists:
    """The banded stream: shells, core, and the rate-to-shape logic."""

    def test_stream_is_hidden_outside_the_episode(self):
        sys = _transfer_system()
        stream = _stream(sys)
        view = _solo(SystemView(sys), stream)
        for s in (0.0, 0.2, 0.8, 1.0):
            view.progress.set_value(s)
            view.refresh()
            assert max(float(p.get_fill_opacity()) for p in stream.shells_polys) == 0.0

    def test_event_artists_start_hidden(self):
        # The first frame is drawn before ``update`` runs, so artists start invisible.
        sys = _transfer_system()
        stream = _stream(sys)
        assert max(float(p.get_fill_opacity()) for p in stream.shells_polys) == 0.0
        assert float(stream.core_poly.get_fill_opacity()) == 0.0

    def test_stream_is_visible_during_the_episode(self):
        sys = _transfer_system()
        stream = _stream(sys)
        view = _solo(SystemView(sys), stream)
        view.progress.set_value(0.5)
        view.refresh()
        assert max(float(p.get_fill_opacity()) for p in stream.shells_polys) > 0.1

    def test_the_shells_are_nested_and_brighter_inwards(self):
        # Each shell is narrower and brighter than the one outside it, which is
        # how a flat fill gets a soft edge.
        sys = _transfer_system()
        stream = _stream(sys)
        view = _solo(SystemView(sys), stream)
        view.progress.set_value(0.5)
        view.refresh()
        ops = [float(p.get_fill_opacity()) for p in stream.shells_polys]
        assert np.all(np.diff(ops) > 0.0)

    def test_the_core_is_opaque_and_thinner_than_the_shells(self):
        sys = _transfer_system()
        stream = _stream(sys)
        view = _solo(SystemView(sys), stream)
        view.progress.set_value(0.5)
        view.refresh()
        assert float(stream.core_poly.get_fill_opacity()) > max(
            float(p.get_fill_opacity()) for p in stream.shells_polys
        )

    def test_a_straight_path_works_with_no_roche_code(self):
        # The artist must not know about Roche lobes: any path draws.
        sys = _transfer_system()
        donor = sys.get_node_by_name("donor")
        stream = StreamArtist(donor, _straight_path, donor.props["mass"].rate())
        view = _solo(SystemView(sys), stream)
        view.progress.set_value(0.5)
        view.refresh()
        assert max(float(p.get_fill_opacity()) for p in stream.shells_polys) > 0.1

    def test_a_path_returning_none_hides_the_stream(self):
        sys = _transfer_system()
        donor = sys.get_node_by_name("donor")
        stream = StreamArtist(donor, lambda frame: None, donor.props["mass"].rate())
        view = _solo(SystemView(sys), stream)
        view.progress.set_value(0.5)
        view.refresh()
        assert max(float(p.get_fill_opacity()) for p in stream.shells_polys) == 0.0

    def test_shape_none_gives_the_plain_ribbon(self):
        # Without a shape the shells are the ribbon alone, so the outline does
        # not reach back over the star.
        sys = _transfer_system()
        donor = sys.get_node_by_name("donor")
        plain = StreamArtist(donor, _roche_path, donor.props["mass"].rate())
        joined = _stream(sys)
        view = _solo(SystemView(sys), plain)
        view.progress.set_value(0.5)
        view.refresh()
        plain_pts = plain.shells_polys[0].points.copy()
        view2 = _solo(SystemView(sys), joined)
        view2.progress.set_value(0.5)
        view2.refresh()
        assert not np.allclose(plain_pts, joined.shells_polys[0].points)

    def test_a_number_and_the_none_default_both_work(self):
        sys = _transfer_system()
        for style in ({}, {"mouth": 0.4, "tip": 0.02}):
            stream = _stream(sys, **style)
            view = _solo(SystemView(sys), stream)
            view.progress.set_value(0.5)
            view.refresh()
            assert max(float(p.get_fill_opacity()) for p in stream.shells_polys) > 0.1

    def test_a_callable_mouth_changes_the_width_from_frame_to_frame(self):
        # A width may follow the binary, so it is resolved every frame.  The
        # shell's area grows with the mouth; its y-extent does not, because the
        # star's outline dominates that.
        from shapely import Polygon

        sys = _transfer_system()
        areas = []
        for mouth in (0.2, 0.6):
            stream = _stream(sys, mouth=lambda f, m=mouth: m)
            view = _solo(SystemView(sys), stream)
            view.progress.set_value(0.5)
            view.refresh()
            areas.append(Polygon(stream.shells_polys[0].points[:, :2]).buffer(0).area)
        assert areas[1] > areas[0]

    def test_scrubbing_is_exact(self):
        # Two evaluations at the same progress give identical points.
        sys = _transfer_system()
        stream = _stream(sys)
        view = _solo(SystemView(sys), stream)
        view.progress.set_value(0.5)
        view.refresh()
        first = stream.shells_polys[0].points.copy()
        view.progress.set_value(0.9)
        view.refresh()
        view.progress.set_value(0.5)
        view.refresh()
        assert np.array_equal(first, stream.shells_polys[0].points)

    def test_a_rate_that_ramps_holds_and_decays_attaches_then_drains_then_hides(self):
        # The ending is derived from the rate: attached while it is strong,
        # draining once it falls below ``detach``, hidden once drained.
        rate = Quantity.ramp(0.0, 100.0, 0.0, 1.0) * Quantity.window(20.0, 60.0)
        donor = Body("donor", 2.0, radius=0.3)
        acc = Body("accretor", 1.0, radius=0.2)
        sys = System(OrbitGroup(donor, acc, sep=10.0, name="bin"), TimeMap.linear(0.0, 100.0))
        stream = StreamArtist(donor, _roche_path, rate)
        view = _solo(SystemView(sys), stream)
        seen = []
        for s in (0.3, 0.5, 0.62, 0.75, 0.95):
            view.progress.set_value(s)
            view.refresh()
            seen.append(max(float(p.get_fill_opacity()) for p in stream.shells_polys))
        assert seen[0] > 0.0  # attached
        assert seen[1] > 0.0  # still attached
        assert seen[-1] == 0.0  # drained and hidden

    def test_a_drained_stream_is_hidden(self):
        # Once ``cut`` passes the end of the path there is nothing left to draw.
        sys = _transfer_system()
        stream = _stream(sys)
        view = _solo(SystemView(sys), stream)
        view.progress.set_value(0.95)
        view.refresh()
        assert max(float(p.get_fill_opacity()) for p in stream.shells_polys) == 0.0

    def test_the_core_gradient_depends_on_path_position(self):
        # The core runs from the subject's colour to ``stroke_color`` along the
        # path, not across its bounding box.
        sys = _transfer_system()
        stream = _stream(sys)
        view = _solo(SystemView(sys), stream)
        view.progress.set_value(0.5)
        view.refresh()
        colours = stream.core_poly.get_fill_colors()
        assert len(colours) >= 2
        assert colours[0] != colours[-1]

    def test_the_width_follows_the_root_of_the_rate(self):
        # The cross-section scales with the transfer rate, so the width goes as
        # its root.  The length does not change, so the area goes as the root
        # too.  The profile normalises by its own peak, so the comparison has to
        # be between two rates with different levels at the same moment: a
        # constant rate is at level 1, a ramp is at 0.5 halfway through.
        from shapely import Polygon

        sys = _transfer_system()
        donor = sys.get_node_by_name("donor")
        areas = []
        for rate in (Quantity.constant(1.0), Quantity.ramp(0.0, 100.0, 0.0, 1.0)):
            stream = StreamArtist(donor, _roche_path, rate)
            view = _solo(SystemView(sys), stream)
            view.progress.set_value(0.5)
            view.refresh()
            areas.append(Polygon(stream.shells_polys[0].points[:, :2]).buffer(0).area)
        assert np.isclose(areas[1] / areas[0], np.sqrt(0.5), rtol=1e-3)

    def test_the_shells_contain_the_star_at_full_fill(self):
        # The seam is solved in the stream: the shell is the union of the star's
        # outline and the ribbon, so it reaches back over the star.  The union is
        # not convex, so containment is tested with shapely, not a hull.  Both
        # the union's inputs and the drawn shell are resampled, which cuts the
        # star's corners: measured at 4.6e-4 of its area, against a floor of
        # 1.5e-4 set by ``ANCHORS`` alone.
        from shapely import Polygon

        sys = _transfer_system()
        stream = _stream(sys)
        view = _solo(SystemView(sys), stream)
        view.progress.set_value(0.5)
        view.refresh()
        frame = _projected(view)
        donor = sys.get_node_by_name("donor")
        outline = roche_shape(donor, sys.get_node_by_name("accretor"), fill=1.0)(
            frame, frame.right, frame.up, float(frame.get_node_state(donor).radius)
        )
        anchor = vec3(frame.get_node_state(donor).pos)
        star = Polygon((anchor + np.column_stack([outline, np.zeros(len(outline))]))[:, :2]).buffer(0)
        shell = Polygon(stream.shells_polys[0].points[:, :2]).buffer(0)
        assert star.difference(shell).area / star.area < 1e-3

    def test_the_shells_contain_the_star_with_no_fill(self):
        # Step 7c: the stream and the star take one shape function, so with
        # ``fill=None`` the outline the union joins to is exactly the one the
        # star is drawn with.  The star must therefore be inside the shell.
        #
        # The system is a realistic one: ``_transfer_system`` puts the donor at
        # 0.108 scene units with a join radius of 0.545, five times the star,
        # and the closing then erodes its corners.  At these proportions the
        # join is 0.54x the star, as in ``mass_transfer``.
        from shapely import Polygon

        done = Quantity.ramp(30.0, 70.0, 0.0, 1.0)
        donor = Body("donor", 2.0 - 0.5 * done, radius=0.28)
        acc = Body("accretor", 1.0 + 0.5 * done, radius=0.02)
        sys = System(OrbitGroup(donor, acc, sep=1.0, name="bin"), TimeMap.linear(0.0, 100.0))
        shape = roche_shape(donor, acc)
        stream = StreamArtist(donor, roche_path(donor, acc), donor.props["mass"].rate(), shape=shape)
        view = _solo(SystemView(sys), stream)
        view.progress.set_value(0.5)
        view.refresh()
        frame = _projected(view)
        radius = float(frame.get_node_state(donor).radius)
        outline = shape(frame, frame.right, frame.up, radius)
        anchor = vec3(frame.get_node_state(donor).pos)
        star = Polygon((anchor + np.column_stack([outline, np.zeros(len(outline))]))[:, :2]).buffer(0)
        shell = Polygon(stream.shells_polys[0].points[:, :2]).buffer(0)
        assert star.difference(shell).area / star.area < 1e-3

    def test_a_small_star_is_contained_at_ten_percent_fill(self):
        # Step 8's small-star check, as a regression test.  A donor at 10% of
        # its lobe is the worst case: the closing radius is 3.6x the star, so
        # the erode step has the most to cut back.
        #
        # The budget is 1.5e-3, not 1e-3, because what is left at this size is
        # resampling, not the closing.  ``union_outline`` resamples the star to
        # ``HULL_POINTS`` (100) before the union, and that alone loses 6.6e-4 of
        # a circle; the union is then resampled to ``ANCHORS`` before it is
        # drawn, which at 120 gives the star's arc about 8 points.  Measured on
        # this case: 1.20e-3 at (120, 16), 1.06e-3 at (120, 64), 1.20e-3 at
        # (240, 16), 2.73e-4 at (240, 64).  The closing's own contribution is
        # covered by ``test_the_closing_does_not_cut_into_the_star``.
        from shapely import Polygon

        from astronim.roche import roche_lobe

        # The donor's radius is set so that it fills 10% of its lobe, which is
        # the worst case for the closing: the join radius is 3.6x the star.
        done = Quantity.ramp(30.0, 70.0, 0.0, 1.0)
        donor = Body("donor", 1.5 - 0.5 * done, radius=0.28)
        acc = Body("accretor", 1.0 + 0.5 * done, radius=0.02)
        sys = System(OrbitGroup(donor, acc, sep=1.0, name="bin"), TimeMap.linear(0.0, 100.0))
        # ``q`` and ``sep`` do not depend on the radius, so one frame gives the
        # lobe the donor has to fit inside.
        probe = sys.evaluate(0.5)
        _, sep, q = binary_frame(probe, donor, acc)
        donor.set("radius", 0.10 * roche_lobe(q).r_full * sep)
        shape = roche_shape(donor, acc)
        stream = StreamArtist(donor, roche_path(donor, acc), donor.props["mass"].rate(), shape=shape)
        view = _solo(SystemView(sys), stream)
        view.progress.set_value(0.5)
        view.refresh()
        frame = _projected(view)
        radius = float(frame.get_node_state(donor).radius)
        outline = shape(frame, frame.right, frame.up, radius)
        anchor = vec3(frame.get_node_state(donor).pos)
        star = Polygon((anchor + np.column_stack([outline, np.zeros(len(outline))]))[:, :2]).buffer(0)
        shell = Polygon(stream.shells_polys[0].points[:, :2]).buffer(0)
        assert star.difference(shell).area / star.area < 1.5e-3

    def test_the_stream_joins_to_the_stars_own_outline(self):
        # The point of one shape function: the outline the stream unions its
        # ribbon to is the star's outline, not a second projection of it.  This
        # is exact, so it is compared with ``array_equal``.
        sys = _transfer_system()
        donor, acc = sys.get_node_by_name("donor"), sys.get_node_by_name("accretor")
        shape = roche_shape(donor, acc)
        stream = StreamArtist(donor, _roche_path, donor.props["mass"].rate(), shape=shape)
        view = _solo(SystemView(sys), stream)
        view.progress.set_value(0.5)
        view.refresh()
        frame = _projected(view)
        radius = float(frame.get_node_state(donor).radius)
        expected = vec3(frame.get_node_state(donor).pos) + flat3(shape(frame, frame.right, frame.up, radius))
        assert np.array_equal(stream._outline(frame), expected)


def _pair(sep=10.0, donor_radius=0.3, acc_radius=0.2, m_donor=2.0, m_acc=1.0):
    """A two-body system with the radii and masses a Roche factory reads."""
    donor = Body("donor", m_donor, radius=donor_radius)
    accretor = Body("accretor", m_acc, radius=acc_radius)
    return System(OrbitGroup(donor, accretor, sep=sep, name="bin"), TimeMap.linear(0.0, 100.0))


def _at(sys, progress=0.5):
    """The frame at ``progress``, in scene units."""
    frame = sys.evaluate(progress)
    frame.scale = 1.0
    return frame


def _resample(pts, n=64):
    """``pts`` resampled to ``n`` points at even arc-length fractions."""
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    u = np.linspace(0.0, arc[-1], n)
    return np.stack([np.interp(u, arc, pts[:, k]) for k in range(pts.shape[1])], axis=1)


class TestRochePath:
    """The stream's path follows the mass ratio and stops where the material does."""

    def test_a_direct_impact_ends_on_the_accretor_surface(self):
        # A large q puts the first periapsis inside the accretor, so the stream
        # stops on its surface instead of passing through it.  At q = 10 the
        # periapsis is 0.143 separations out, so 2.0 scene units swallows it.
        sys = _pair(m_donor=1.0, m_acc=10.0, acc_radius=2.0)
        donor, acc = sys.get_node_by_name("donor"), sys.get_node_by_name("accretor")
        frame = _at(sys)
        pts = roche_path(donor, acc)(frame)
        centre = vec3(frame.get_node_state(acc).pos)
        assert np.isclose(np.linalg.norm(pts[-1] - centre), frame.get_node_state(acc).radius, rtol=1e-3)

    def test_a_disc_case_ends_at_periapsis(self):
        # A small q keeps the periapsis outside the accretor, so the path runs on
        # to its closest approach and no further.
        sys = _pair(m_donor=10.0, m_acc=1.0, acc_radius=0.02)
        donor, acc = sys.get_node_by_name("donor"), sys.get_node_by_name("accretor")
        frame = _at(sys)
        pts = roche_path(donor, acc)(frame)
        centre = vec3(frame.get_node_state(acc).pos)
        reach = np.linalg.norm(pts - centre, axis=1)
        assert reach[-1] == pytest.approx(reach.min())
        assert reach[-1] > frame.get_node_state(acc).radius

    def test_the_end_moves_continuously_with_the_mass_ratio(self):
        # No jump as the impact case takes over: the end is the surface where it
        # is inside, and the periapsis where it is outside, and those meet.
        ends = []
        for m_donor in np.geomspace(20.0, 0.2, 25):
            sys = _pair(m_donor=m_donor, m_acc=1.0, acc_radius=0.2)
            donor, acc = sys.get_node_by_name("donor"), sys.get_node_by_name("accretor")
            frame = _at(sys)
            pts = roche_path(donor, acc)(frame)
            ends.append(np.linalg.norm(pts[-1] - vec3(frame.get_node_state(acc).pos)))
        steps = np.abs(np.diff(ends))
        assert steps.max() < 0.1 * float(np.ptp(ends)) + 0.02

    def test_the_path_follows_the_mass_ratio(self):
        # Same separation, different q: the trajectory is a different shape.
        paths = []
        for m_donor in (10.0, 0.5):
            sys = _pair(m_donor=m_donor, m_acc=1.0)
            donor, acc = sys.get_node_by_name("donor"), sys.get_node_by_name("accretor")
            paths.append(roche_path(donor, acc)(_at(sys)))
        # The lead-in makes the sample count depend on q, so compare the shapes
        # at a common set of arc-length fractions rather than elementwise.
        assert not np.allclose(_resample(paths[0]), _resample(paths[1]))

    def test_coincident_nodes_have_no_path(self):
        sys = _pair(sep=0.0)
        donor, acc = sys.get_node_by_name("donor"), sys.get_node_by_name("accretor")
        assert roche_path(donor, acc)(_at(sys)) is None


class TestRocheWidths:
    """The mouth scales with the orbit and opens as the donor overfills."""

    def test_a_donor_inside_its_lobe_gets_the_orbital_width(self):
        # 2.0 is inside the 4.42-wide lobe, and above the 0.6 * radius cap.
        sys = _pair(donor_radius=2.0)
        donor, acc = sys.get_node_by_name("donor"), sys.get_node_by_name("accretor")
        frame = _at(sys)
        _, sep, _ = binary_frame(frame, donor, acc)
        mouth = roche_widths(donor, acc)[0](frame)
        assert np.isclose(mouth, H0 * sep)

    def test_halving_the_separation_halves_the_mouth(self):
        mouths = []
        for sep in (10.0, 5.0):
            sys = _pair(sep=sep, donor_radius=2.0)
            donor, acc = sys.get_node_by_name("donor"), sys.get_node_by_name("accretor")
            mouths.append(roche_widths(donor, acc)[0](_at(sys)))
        assert np.isclose(mouths[1] / mouths[0], 0.5)

    def test_an_overfilled_donor_is_wider_and_widens_with_the_overfill(self):
        # The lobe is 4.42 wide at q = 0.5, so these radii straddle it.
        mouths = []
        for radius in (0.5, 5.0, 6.0):
            sys = _pair(donor_radius=radius)
            donor, acc = sys.get_node_by_name("donor"), sys.get_node_by_name("accretor")
            mouths.append(roche_widths(donor, acc)[0](_at(sys)))
        assert mouths[0] < mouths[1] < mouths[2]

    def test_the_mouth_never_leaves_the_star(self):
        for radius in (0.5, 5.0, 6.0, 20.0):
            sys = _pair(donor_radius=radius)
            donor, acc = sys.get_node_by_name("donor"), sys.get_node_by_name("accretor")
            mouth = roche_widths(donor, acc)[0](_at(sys))
            assert mouth <= 0.6 * radius + 1e-12

    def test_the_tip_is_a_fixed_fraction_of_the_mouth(self):
        sys = _pair(donor_radius=2.0)
        donor, acc = sys.get_node_by_name("donor"), sys.get_node_by_name("accretor")
        mouth, tip = (f(_at(sys)) for f in roche_widths(donor, acc))
        assert np.isclose(tip / mouth, TIP_RATIO)


def _transfer_artists(sys, **style):
    """The stream, particles and disk a mass transfer gets, on one path.

    ``style`` goes to whichever artist accepts it, so a test can pass
    ``layers=4`` for the disk without the stream rejecting it.
    """
    donor, acc = sys.get_node_by_name("donor"), sys.get_node_by_name("accretor")
    mdot = donor.props["mass"].rate()
    path = roche_path(donor, acc)
    mouth, tip = roche_widths(donor, acc)
    return (
        StreamArtist(donor, path, mdot, mouth=mouth, tip=tip, **_only(StreamArtist, style)),
        StreamParticlesArtist(donor, path, mdot, mouth=mouth, tip=tip, **_only(StreamParticlesArtist, style)),
        AccretionDiskArtist(donor, acc, mdot, **_only(AccretionDiskArtist, style)),
    )


def _only(cls, style):
    """The subset of ``style`` that ``cls`` declares."""
    return {k: v for k, v in style.items() if hasattr(cls, k)}


class TestStreamParticles:
    """The dots riding the stream: where they are, how big, and when they show."""

    def test_particles_are_hidden_outside_the_episode(self):
        sys = _transfer_system()
        parts = _transfer_artists(sys)[1]
        view = _solo(SystemView(sys), parts)
        for s in (0.0, 0.2, 0.8, 1.0):
            view.progress.set_value(s)
            view.refresh()
            assert max(float(d.get_fill_opacity()) for d in parts.dots) == 0.0

    def test_particles_stay_inside_the_ribbon(self):
        # The particles scatter across the stream's width, so they are not all
        # on the centreline -- but none may stray outside the band.
        sys = _transfer_system()
        parts = _transfer_artists(sys)[1]
        view = _solo(SystemView(sys), parts)
        view.progress.set_value(0.5)
        view.refresh()
        donor, acc = sys.get_node_by_name("donor"), sys.get_node_by_name("accretor")
        centre = roche_path(donor, acc)(_projected(view))
        for dot in parts.dots:
            assert np.min(np.linalg.norm(centre - dot.get_center(), axis=1)) < 0.25

    def test_particles_scatter_across_the_width(self):
        # A fixed random lateral offset per particle, so the stream reads as a
        # band of material rather than a single file of dots.
        sys = _transfer_system()
        parts = _transfer_artists(sys)[1]
        view = _solo(SystemView(sys), parts)
        view.progress.set_value(0.5)
        view.refresh()
        donor, acc = sys.get_node_by_name("donor"), sys.get_node_by_name("accretor")
        centre = roche_path(donor, acc)(_projected(view))
        off = np.array([np.min(np.linalg.norm(centre - d.get_center(), axis=1)) for d in parts.dots])
        assert off.max() > 0.02
        # And the scatter is not all on one side.
        assert len(np.unique(np.round(parts.lateral, 6))) > 1

    def test_particles_are_sized_off_the_larger_body(self):
        # Sizing off the smaller body makes the dots sub-pixel whenever the
        # accretor is compact, which is the usual case for a stream.
        sys = _transfer_system()
        parts = _transfer_artists(sys, particle_size=0.09)[1]
        view = _solo(SystemView(sys), parts)
        view.progress.set_value(0.5)
        view.refresh()
        frame = _projected(view)
        donor = sys.get_node_by_name("donor")
        expected = 0.09 * float(frame.get_node_state(donor).radius)
        for dot in parts.dots:
            rad = float(np.linalg.norm(dot.points - dot.get_center(), axis=1).max())
            assert rad > 0.5 * expected

    def test_particles_advance_with_progress(self):
        sys = _transfer_system()
        parts = _transfer_artists(sys)[1]
        view = _solo(SystemView(sys), parts)
        view.progress.set_value(0.45)
        view.refresh()
        before = np.array([d.get_center() for d in parts.dots])
        view.progress.set_value(0.46)
        view.refresh()
        after = np.array([d.get_center() for d in parts.dots])
        assert np.abs(after - before).max() > 1e-4


class TestAccretionDisk:
    """The disk the stream settles into: where it starts, how far, how bright."""

    def test_disk_radius_does_not_depend_on_the_accretor_size(self):
        # The circularisation radius is set by the stream's angular momentum,
        # which is a property of the binary.  A bigger accretor does not make a
        # bigger disk -- it just swallows material that would have circularised
        # inside it.
        small = _disk_circ(acc_radius=0.3)
        large = _disk_circ(acc_radius=2.0)
        assert np.isclose(small, large, rtol=1e-6)

    def test_disk_radius_grows_with_the_mass_ratio(self):
        # More angular momentum arrives when the accretor is heavier, so the
        # material settles further out.
        assert _disk_circ(m_donor=1.0) > _disk_circ(m_donor=5.0)

    def test_disk_radius_matches_the_standard_formula(self):
        # r_circ = b1**4 / m2, with b1 the L1-to-accretor distance, in units of
        # the separation (Lubow & Shu 1975; Flannery 1975).  For q = 1,
        # b1 = 0.5a, so r_circ = 0.5**4 / 0.5 = 0.125a.
        sys = _pair(m_donor=1.0, m_acc=1.0, acc_radius=0.3)
        donor, acc = sys.get_node_by_name("donor"), sys.get_node_by_name("accretor")
        _, frame = _disk(sys)
        _, sep, _ = binary_frame(frame, donor, acc)
        assert np.isclose(_disk_circ(m_donor=1.0, m_acc=1.0, acc_radius=0.3) / sep, 0.125, rtol=1e-6)

    def test_a_stream_absorbed_by_the_star_leaves_only_a_thin_ring(self):
        # When the material would circularise inside the accretor it is
        # swallowed instead, so the disk collapses to a ring at the surface
        # rather than reaching out to ``r_circ``.
        sys = _pair(acc_radius=2.0)
        acc = sys.get_node_by_name("accretor")
        inner, _ = _disk_radii(sys)
        _, frame = _disk(sys)
        # The material would circularise inside the star, so the disk is a ring
        # at the surface instead of reaching out to that radius.
        assert _disk_circ(acc_radius=2.0) < inner
        assert np.isclose(inner, float(frame.get_node_state(acc).radius))

    def test_disk_is_hidden_outside_the_episode(self):
        sys = _transfer_system()
        disk = _transfer_artists(sys)[2]
        view = _solo(SystemView(sys), disk)
        for s in (0.0, 0.2, 0.8, 1.0):
            view.progress.set_value(s)
            view.refresh()
            assert max(float(r.get_fill_opacity()) for r in disk.rings) == 0.0

    def test_disk_sits_on_the_accretor(self):
        sys = _transfer_system()
        disk = _transfer_artists(sys)[2]
        view = _solo(SystemView(sys), disk)
        view.progress.set_value(0.5)
        view.refresh()
        frame = _projected(view)
        acc = sys.get_node_by_name("accretor")
        assert np.allclose(disk.rings[0].get_center(), vec3(frame.get_node_state(acc).pos), atol=1e-6)

    def test_disk_starts_at_the_accretor_surface(self):
        # The disk never reaches inside the star: its inner edge is the
        # accretor's own radius.
        sys = _transfer_system()
        disk = _transfer_artists(sys)[2]
        view = _solo(SystemView(sys), disk)
        view.progress.set_value(0.5)
        view.refresh()
        frame = _projected(view)
        acc = sys.get_node_by_name("accretor")
        centre = disk.rings[0].get_center()
        radii = np.linalg.norm(disk.rings[0].points - centre, axis=1)
        assert np.isclose(radii.min(), float(frame.get_node_state(acc).radius), rtol=1e-3)

    def test_disk_fades_outward(self):
        # Brightest at the inner edge, so the arriving stream blends into the
        # faint outer rim instead of meeting a hard edge.
        sys = _transfer_system()
        disk = _transfer_artists(sys, layers=4)[2]
        view = _solo(SystemView(sys), disk)
        view.progress.set_value(0.5)
        view.refresh()
        ops = [float(r.get_fill_opacity()) for r in disk.rings]
        assert ops[0] > ops[-1]
        assert np.all(np.diff(ops) < 1e-9)


def _disk(sys):
    """The disk for ``sys``, refreshed at mid-progress, and its frame.

    The frame comes from the view, not from ``sys.evaluate``: the view's unit is
    what turns system units into scene units, and the disk works in scene units.
    """
    donor, acc = sys.get_node_by_name("donor"), sys.get_node_by_name("accretor")
    disk = AccretionDiskArtist(donor, acc, Quantity.constant(1.0))
    view = _solo(SystemView(sys), disk)
    view.progress.set_value(0.5)
    view.refresh()
    return disk, _projected(view)


def _disk_radii(sys):
    """The disk's ``(inner, outer)`` drawn radii for ``sys`` at mid-progress."""
    disk, frame = _disk(sys)
    _, inner, outer, _ = disk._geometry(frame)
    return inner, outer


def _disk_circ(**kwargs):
    """The radius the stream's material would circularise at, in scene units."""
    return _disk(_pair(**kwargs))[0].circularisation


class TestMassTransferDefaults:
    """What a mass transfer gives its donor, and that it gives it only once."""

    def test_the_donor_is_drawn_as_a_roche_lobe(self):
        sys = _transfer_event()
        view = SystemView(sys)
        donor = sys.get_node_by_name("donor")
        assert isinstance(view.by_key[(donor, "sphere")], StarArtist)

    def test_the_stream_is_drawn_behind_the_donor(self):
        # The path starts at the donor's centre so the ribbon emerges from
        # inside the star.  That only works if the star is painted over it;
        # drawn in front, the head is a bare stub across the star's face.
        sys = _transfer_event()
        view = SystemView(sys)
        donor = sys.get_node_by_name("donor")
        event = sys.events[0]
        star = view.by_key[(donor, "sphere")]
        assert view.by_key[(event, "stream")].z_index < star.z_index
        assert view.by_key[(event, "particles")].z_index < star.z_index

    def test_a_donor_of_two_events_gets_one_star(self):
        # Two episodes on the same donor must not stack two spheres: the
        # override replaces the entry, it does not add one.
        donor, acc = Body("donor", 2.0, radius=0.3), Body("accretor", 1.0, radius=0.2)
        g = OrbitGroup(donor, acc, sep=10.0, name="bin")
        events = [
            MassTransfer(donor, acc, start=10.0, stop=30.0, amount=0.2, name="first"),
            MassTransfer(donor, acc, start=50.0, stop=70.0, amount=0.2, name="second"),
        ]
        view = SystemView(System(g, TimeMap.linear(0.0, 100.0), events=events))
        spheres = [a for (subject, name), a in view.by_key.items() if subject is donor and name == "sphere"]
        assert len(spheres) == 1
        assert isinstance(spheres[0], StarArtist)

    def test_an_override_of_a_missing_artist_raises(self):
        sys = _transfer_event()
        with pytest.raises(ValueError, match="no such artist"):
            SystemView(sys, overrides={MassTransfer: {"nonesuch": _roche_donor}})

    def test_two_events_on_one_donor_share_the_override(self):
        # Both episodes want the same lobe, so the second must not rebuild it:
        # that would leave a dead artist in the registry.
        donor, acc = Body("donor", 2.0, radius=0.3), Body("accretor", 1.0, radius=0.2)
        g = OrbitGroup(donor, acc, sep=10.0, name="bin")
        events = [
            MassTransfer(donor, acc, start=10.0, stop=30.0, amount=0.2, name="first"),
            MassTransfer(donor, acc, start=50.0, stop=70.0, amount=0.2, name="second"),
        ]
        view = SystemView(System(g, TimeMap.linear(0.0, 100.0), events=events))
        assert isinstance(view.by_key[(donor, "sphere")], StarArtist)

    def test_two_events_naming_different_companions_raise(self):
        # One star cannot be two lobes.  Silently keeping the first event's
        # shape would point the donor at a companion the second event does not
        # name, which is exactly the hidden behaviour the registry forbids.
        donor = Body("donor", 2.0, radius=0.3)
        first, second = Body("first", 1.0, radius=0.2), Body("second", 0.5, radius=0.2)
        g = OrbitGroup(donor, first, sep=10.0, name="bin")
        events = [
            MassTransfer(donor, first, start=10.0, stop=30.0, amount=0.2, name="a"),
            MassTransfer(donor, second, start=50.0, stop=70.0, amount=0.2, name="b"),
        ]
        with pytest.raises(ValueError, match="one star cannot be two lobes"):
            SystemView(System(g, TimeMap.linear(0.0, 100.0), events=events))

    def test_halving_the_separation_halves_the_stream_width(self):
        # The mouth scales with the orbit, so the drawn ribbon does too.  The
        # unit is pinned: ``fit_scale`` normalises the system to the screen, so
        # a free unit would draw both separations at the same size.
        widths = []
        for sep in (10.0, 5.0):
            sys = _pair(sep=sep, donor_radius=2.0)
            donor, acc = sys.get_node_by_name("donor"), sys.get_node_by_name("accretor")
            mouth, tip = roche_widths(donor, acc)
            stream = StreamArtist(donor, roche_path(donor, acc), Quantity.constant(1.0), mouth=mouth, tip=tip)
            view = _solo(SystemView(sys, unit=1.0), stream)
            view.progress.set_value(0.5)
            view.refresh()
            widths.append(Polygon(stream.shells_polys[0].points[:, :2]).buffer(0).area)
        assert np.isclose(widths[1] / widths[0], 0.25, rtol=0.05)

    def test_two_mass_ratios_give_different_paths(self):
        paths = []
        for m_donor in (10.0, 0.5):
            sys = _pair(m_donor=m_donor)
            donor, acc = sys.get_node_by_name("donor"), sys.get_node_by_name("accretor")
            paths.append(roche_path(donor, acc)(_at(sys)))
        assert not np.allclose(_resample(paths[0]), _resample(paths[1]))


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
        assert not bool(frame.get_node_state(star).active)
        assert wave.shown(frame)

    def test_a_plain_orbit_group_keeps_its_artists_visible(self):
        view = SystemView(_binary())
        g = view.system.get_node_by_name("bin")
        assert view.find(g, "guide")[0].shown(view.system.evaluate(1.0))


class TestTheCameraAxes:
    """Step 7: a billboard draws in the plane the viewer actually sees."""

    @staticmethod
    def _tilted(phi_deg):
        from manim import DEGREES, ThreeDCamera

        cam = ThreeDCamera()
        cam.phi_tracker.set_value(phi_deg * DEGREES)
        cam.focal_distance = 1e9
        cam.reset_rotation_matrix()
        return cam

    def test_a_face_on_camera_gives_the_face_on_axes(self):
        from astronim.render.view import camera_axes

        right, up = camera_axes(self._tilted(0.0))
        assert np.allclose(right, [1.0, 0.0, 0.0])
        assert np.allclose(up, [0.0, 1.0, 0.0])

    def test_tilting_the_camera_tilts_the_up_axis(self):
        # The screen's ``up`` is what a billboard projects onto, so it must
        # follow the camera.  Leaving it at ``+y`` drew every flat shape
        # face-on however the camera was tilted.
        from astronim.render.view import camera_axes

        _, up = camera_axes(self._tilted(90.0))
        assert np.allclose(up, [0.0, 0.0, 1.0], atol=1e-6)

    def test_a_camera_without_a_rotation_matrix_gives_the_face_on_axes(self):
        # The plain 2D camera has no rotation to read, and neither has ``None``
        # before the view joins a scene.
        from astronim.render.view import camera_axes

        for camera in (None, object()):
            right, up = camera_axes(camera)
            assert np.allclose(right, [1.0, 0.0, 0.0])
            assert np.allclose(up, [0.0, 1.0, 0.0])

    def test_the_view_writes_the_camera_axes_onto_the_frame(self):
        # Spy on the frame the view hands to its artists: evaluating a fresh
        # one would carry the face-on defaults and prove nothing.
        from manim import Scene, ThreeDCamera

        from astronim.render.base import Artist

        seen = {}

        class Spy(Artist):
            def __init__(self, subject, **style):
                super().__init__(subject, name="spy", **style)

            def update_from_frame(self, frame):
                seen["right"], seen["up"] = frame.right, frame.up

        class Tilted(Scene):
            def __init__(self, **kwargs):
                super().__init__(camera_class=ThreeDCamera, **kwargs)

            def construct(self):
                pass

        scene = Tilted()
        view = _ringed()
        view.add_artist(view, "spy", Spy)
        view.add_to(scene)
        scene.camera.set_phi(90 * np.pi / 180)
        view.refresh()
        assert np.allclose(seen["up"], [0.0, 0.0, 1.0], atol=1e-6)

    def test_a_lobe_foreshortens_under_tilt(self):
        # The lobe is a 3D surface projected onto the screen axes, so tilting
        # the camera must change its outline.  With the axes stuck face-on it
        # was identical at every angle.
        from astronim.render.artists.roche import roche_shape
        from astronim.render.view import camera_axes

        donor, acc = Body("donor", 1.5, radius=0.28), Body("acc", 1.0, radius=0.02)
        sys = System(OrbitGroup(donor, acc, sep=1.0, name="b"), TimeMap.linear(0, 1))
        shape = roche_shape(donor, acc, fill=1.0)
        heights = []
        for phi in (0.0, 90.0):
            frame = sys.evaluate(0.5)
            frame.right, frame.up = camera_axes(self._tilted(phi))
            out = shape(frame, frame.right, frame.up, 0.28)
            heights.append(out[:, 1].max() - out[:, 1].min())
        assert heights[1] < 0.95 * heights[0]

    def test_a_billboard_is_oriented_about_its_anchor(self):
        # The lobe's bounding-box centre is not the donor, so orienting about
        # it would slide the star off its own position under tilt.
        from manim import Scene, ThreeDCamera

        from astronim.render.artists.star import StarArtist

        class Tilted(Scene):
            def __init__(self, **kwargs):
                super().__init__(camera_class=ThreeDCamera, **kwargs)

            def construct(self):
                pass

        scene = Tilted()
        donor = Body("donor", 1.5, radius=0.28)
        star = StarArtist(donor)
        star.anchor = np.array([3.0, 4.0, 0.0])
        acc = Body("acc", 1.0, radius=0.02)
        sys = System(OrbitGroup(donor, acc, sep=1.0, name="b"), TimeMap.linear(0, 1))
        view = SystemView(sys)
        view.add_artist(donor, "star", star)
        view.add_to(scene)
        func = scene.camera.fixed_orientation_mobjects[star]
        assert np.allclose(func(), [3.0, 4.0, 0.0])

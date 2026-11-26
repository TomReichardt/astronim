"""Tests for how SystemView assembles artists from the nodes."""

import copy

import numpy as np
import pytest

from astronim import Body, Moon, OrbitGroup, Planet, Quantity, Star, System, TimeMap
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
)
from astronim.render.artists.stream import _centreline, _ribbon
from astronim.render.base import _vec3
from astronim.render.projection import project, rotation


class _StubArtist(Artist):
    """An artist that does nothing (for assembly tests)."""

    def __init__(self, node, system):
        super().__init__(name="stub")
        self.node = node

    def update_from_frame(self, frame):
        pass


def _binary():
    a = Body("a", mass=2.0)
    b = Body("b", mass=1.0)
    g = OrbitGroup(a, b, sep=10.0, name="bin")
    return System(g, TimeMap.linear(0.0, 100.0))


class TestAssembly:
    def test_auto_build_defaults(self):
        # SystemView with no artists asks each node for its own.
        sys = _binary()
        view = SystemView(sys)
        assert any(isinstance(x, SphereArtist) for x in view.artists)
        assert any(isinstance(x, OrbitGuideArtist) for x in view.artists)
        assert any(isinstance(x, BarycentreArtist) for x in view.artists)
        assert any(isinstance(x, LabelArtist) for x in view.artists)

    def test_two_views_do_not_share_mobjects(self):
        # A node caches its artists, so without a copy two views of one
        # system would share them and redrawing one would move the
        # other's mobjects.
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
        # The copy must keep the node reference, or frame[node] would
        # look up a node that is not in the system.
        sys = _binary()
        a = sys.find("a")
        artist = copy.deepcopy(a.artist("sphere"))
        assert artist.body is a
        artist.update_from_frame(sys.evaluate(0.5))

    def test_plain_list_manual(self):
        # A plain list gives full manual control.
        sys = _binary()
        a = sys.find("a")
        artist = SphereArtist(a)
        view = SystemView(sys, artists=[artist])
        assert view.artists == [artist]

    def test_dict_override(self):
        # A dict overrides specific nodes, the rest supply their own.
        sys = _binary()
        a = sys.find("a")
        view = SystemView(sys, artists={a: []})
        a_artists = [x for x in view.artists if getattr(x, "body", None) is a]
        assert a_artists == []
        # Other nodes still supply theirs.
        assert any(isinstance(x, SphereArtist) for x in view.artists)

    def test_custom_subclass_replaces_inherited(self):
        # Overriding build_artists() in a subclass replaces the inherited set.
        class Quiet(Body):
            def build_artists(self):
                return [_StubArtist(self, None)]

        a = Quiet("a", mass=2.0)
        b = Body("b", mass=1.0)
        g = OrbitGroup(a, b, sep=10.0, name="bin")
        sys = System(g, TimeMap.linear(0.0, 100.0))
        view = SystemView(sys)
        # The subclass gets exactly one _StubArtist, and no SphereArtist.
        stub = [x for x in view.artists if isinstance(x, _StubArtist)]
        assert len(stub) == 1
        assert stub[0].node is a
        assert not any(isinstance(x, SphereArtist) and getattr(x, "body", None) is a for x in view.artists)
        # The plain Body still gets its defaults.
        b_artists = [x for x in view.artists if getattr(x, "body", None) is b]
        assert any(isinstance(x, SphereArtist) for x in b_artists)
        assert any(isinstance(x, LabelArtist) for x in b_artists)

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


class TestNodeArtists:
    """A node declares its own look."""

    def test_body_supplies_its_own_artists(self):
        body = Body("b", mass=1.0)
        artists = body.artists
        assert any(isinstance(a, SphereArtist) for a in artists)
        assert any(isinstance(a, LabelArtist) for a in artists)

    def test_artists_are_cached(self):
        # The list is built once, so it can be edited in place.
        body = Body("b", mass=1.0)
        assert body.artists is body.artists

    def test_artist_looks_up_by_name(self):
        star = Star("s", mass=1.0)
        assert isinstance(star.artist("sphere"), SphereArtist)
        assert isinstance(star.artist("label"), LabelArtist)
        with pytest.raises(KeyError):
            star.artist("nope")

    def test_restyling_one_artist_leaves_the_other_alone(self):
        # Each artist owns its attributes, so nothing is guessed.
        star = Star("s", mass=1.0)
        star.artist("sphere").glow = 0.9
        star.artist("label").font_size = 28
        assert star.artist("sphere").glow == 0.9
        assert star.artist("label").font_size == 28

    def test_two_artists_of_the_same_class_are_independent(self):
        # The reason style is not a dict: a node may have two of a kind.
        star = Star("s", mass=1.0)
        star.artists = [SphereArtist(star, glow=0.9), SphereArtist(star, glow=0.2)]
        assert [a.glow for a in star.artists] == [0.9, 0.2]

    def test_assigning_artists_replaces_them(self):
        star = Star("s", mass=1.0)
        star.artists = []
        assert star.artists == []

    def test_drop_removes_every_artist_with_that_name(self):
        star = Star("s", mass=1.0)
        star.drop("label")
        assert not any(isinstance(a, LabelArtist) for a in star.artists)
        assert any(isinstance(a, SphereArtist) for a in star.artists)

    def test_style_attributes_may_be_quantities(self):
        # A time-varying look: the attribute is resolved per frame.
        from astronim.render.base import resolve

        star = Star("s", mass=1.0)
        star.artist("sphere").glow = Quantity.ramp(0.0, 100.0, 0.2, 1.0)
        sys = System(OrbitGroup(star, Body("b"), sep=10.0, name="bin"), TimeMap.linear(0.0, 100.0))
        assert np.isclose(resolve(star.artist("sphere").glow, sys.evaluate(0.0)), 0.2)
        assert np.isclose(resolve(star.artist("sphere").glow, sys.evaluate(1.0)), 1.0)

    def test_visible_may_be_a_quantity(self):
        # An artist can fade in with the physics.
        star = Star("s", mass=1.0)
        star.artist("label").visible = Quantity.ramp(0.0, 100.0, 0.0, 1.0)
        sys = System(OrbitGroup(star, Body("b"), sep=10.0, name="bin"), TimeMap.linear(0.0, 100.0))
        assert not star.artist("label").shown(sys.evaluate(0.0))
        assert star.artist("label").shown(sys.evaluate(1.0))

    def test_group_artists_are_styled_individually(self):
        g = OrbitGroup(Body("a"), Body("b"), sep=10.0, name="bin")
        g.artist("guide").stroke_width = 2.0
        g.artist("guide").opacity = 0.6
        g.artist("barycentre").opacity = 0.6
        assert g.artist("guide").stroke_width == 2.0
        assert g.artist("guide").opacity == 0.6
        assert g.artist("barycentre").opacity == 0.6

    def test_star_overrides_body_with_a_glow(self):
        star = Star("s", mass=1.0)
        spheres = [a for a in star.artists if isinstance(a, SphereArtist)]
        assert len(spheres) == 1 and spheres[0].glow > 0

    def test_orbit_group_supplies_a_guide(self):
        g = OrbitGroup(Body("a"), Body("b"), sep=10.0, name="bin")
        artists = g.artists
        assert any(isinstance(a, OrbitGuideArtist) for a in artists)
        assert any(isinstance(a, BarycentreArtist) for a in artists)

    def test_plain_node_supplies_nothing(self):
        from astronim.nodes import Node

        assert Node().artists == []

    def test_subclass_can_extend_rather_than_replace(self):
        class Loud(Body):
            def build_artists(self):
                return super().build_artists() + [_StubArtist(self, None)]

        loud = Loud("loud", mass=1.0)
        artists = loud.artists
        assert any(isinstance(a, SphereArtist) for a in artists)
        assert any(isinstance(a, _StubArtist) for a in artists)

    def test_physics_modules_do_not_import_the_renderer_at_module_level(self):
        # The artists() methods import lazily, so the tree stays free of
        # manim.  A module-level import would make every physics module
        # depend on the renderer.
        import ast
        import pathlib

        root = pathlib.Path(__file__).resolve().parents[1] / "src" / "astronim"
        for pkg in ("nodes", "bodies", "orbit", "systems"):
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
    s = float(np.asarray(frame.s).reshape(-1)[0])
    zoom = view.zoom_at(s)
    frame.pos = {n: project(p, zoom=zoom) for n, p in frame.pos.items()}
    frame.radius = {b: r * view.body_scale * zoom for b, r in frame.radius.items()}
    frame.project = view._projection(rotation(view.camera))
    return frame


def _disk_line(r_acc, q=0.5, with_sep=False):
    """The stream centreline for a binary with the given accretor radius.

    ``q`` is the accretor-to-donor mass ratio at the midpoint of the
    episode; the donor starts at 2 solar masses and loses 0.5.  With
    ``with_sep`` the projected separation is returned too, so callers can
    work in units of the separation.
    """
    done = Quantity.ramp(30.0, 70.0, 0.0, 1.0)
    donor = Body("donor", 2.0 - 0.5 * done, radius=0.3)
    accretor = Body("accretor", q * (2.0 - 0.5 * done), radius=r_acc)
    g = OrbitGroup(donor, accretor, sep=10.0, name="bin")
    sys = System(g, TimeMap.linear(0.0, 100.0))
    view = SystemView(sys, artists=[])
    view.progress.set_value(0.5)
    view.refresh()
    frame = _projected(view)
    line = _centreline(frame, "donor", "accretor")
    if not with_sep:
        return line
    sep = float(np.linalg.norm(_vec3(frame.pos[sys.find("accretor")]) - _vec3(frame.pos[sys.find("donor")])))
    return line, sep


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
            assert max(float(b.get_fill_opacity()) for b in stream.bands) == 0.0

    def test_event_artists_start_hidden(self):
        # The first frame is drawn before ``update`` runs, so every artist
        # must be invisible as constructed.  A dot created opaque would
        # flash as a big red disc at the origin.
        sys = _transfer_system()
        mdot = sys.find("donor").props["mass"].rate()
        stream = StreamArtist("donor", "accretor", mdot)
        parts = StreamParticlesArtist("donor", "accretor", mdot)
        disk = AccretionDiskArtist("donor", "accretor", mdot)
        assert max(float(b.get_fill_opacity()) for b in stream.bands) == 0.0
        assert max(float(d.get_fill_opacity()) for d in parts.dots) == 0.0
        assert max(float(r.get_fill_opacity()) for r in disk.rings) == 0.0

    def test_stream_is_visible_during_the_episode(self):
        sys = _transfer_system()
        mdot = sys.find("donor").props["mass"].rate()
        stream = StreamArtist("donor", "accretor", mdot)
        view = SystemView(sys, artists=[stream])
        view.progress.set_value(0.5)
        view.refresh()
        assert max(float(b.get_fill_opacity()) for b in stream.bands) > 0.3

    def test_stream_ribbon_is_a_closed_band(self):
        # The ribbon is one closed path: out along one offset curve and
        # back along the other, so its first and last points coincide.
        sys = _transfer_system()
        mdot = sys.find("donor").props["mass"].rate()
        stream = StreamArtist("donor", "accretor", mdot, n_points=40)
        view = SystemView(sys, artists=[stream])
        view.progress.set_value(0.5)
        view.refresh()
        line = _centreline(_projected(view), "donor", "accretor")
        pts = line.sample(40)
        half = np.full(40, 0.1)
        band = _ribbon(pts, half, line.axis)
        assert len(band) == 2 * 40 + 1
        assert np.allclose(band[0], band[-1], atol=1e-9)

    def test_stream_ribbon_widens_at_the_source_by_default(self):
        # The band is a wide mouth at the donor narrowing into the
        # accretor, so it is widest at the source end.
        sys = _transfer_system()
        mdot = sys.find("donor").props["mass"].rate()
        stream = StreamArtist("donor", "accretor", mdot, n_points=40, taper=1.0)
        view = SystemView(sys, artists=[stream])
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
        # ``wide="target"`` is the mirror image: narrow at the source,
        # wide at the target.
        sys = _transfer_system()
        mdot = sys.find("donor").props["mass"].rate()
        stream = StreamArtist("donor", "accretor", mdot, n_points=40, taper=1.0, wide="target")
        view = SystemView(sys, artists=[stream])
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
        mdot = sys.find("donor").props["mass"].rate()
        with pytest.raises(ValueError, match="wide must be"):
            StreamArtist("donor", "accretor", mdot, wide="middle")

    def test_stream_ribbon_spans_the_two_bodies(self):
        # The centreline starts at the donor's centre (so the ribbon's flat
        # cap is hidden inside the star) and ends either on the accretor's
        # surface or at the first pericentre, but never inside the star.
        sys = _transfer_system()
        mdot = sys.find("donor").props["mass"].rate()
        stream = StreamArtist("donor", "accretor", mdot)
        view = SystemView(sys, artists=[stream])
        view.progress.set_value(0.5)
        view.refresh()
        frame = _projected(view)
        line = _centreline(frame, "donor", "accretor")
        centre = line.sample(200)
        p0 = _vec3(frame.pos[sys.find("donor")])
        p2 = _vec3(frame.pos[sys.find("accretor")])
        assert np.linalg.norm(centre[0] - p0) < 1e-6
        assert np.linalg.norm(centre[-1] - p2) >= 0.98 * line.r2

    def test_stream_fades_out_inside_the_disk(self):
        # The stream is not cut off where it meets the disk: it runs on to
        # its closest approach and feathers to a point there, so it
        # dissolves into the disk instead of ending on a flat cap.
        sys = _transfer_system()
        mdot = sys.find("donor").props["mass"].rate()
        stream = StreamArtist("donor", "accretor", mdot)
        view = SystemView(sys, artists=[stream])
        view.progress.set_value(0.5)
        view.refresh()
        line = _centreline(_projected(view), "donor", "accretor")
        pts = line.sample(120)
        fade = line.fade(pts)
        d = np.linalg.norm(pts - line.centre, axis=1)
        # Full brightness well outside the disk, nothing at closest approach.
        assert fade[d > line.disk].min() > 0.99
        assert fade[-1] < 0.05
        # And it decreases monotonically as the stream approaches.
        assert np.all(np.diff(fade) <= 1e-9)

    def test_stream_layers_stop_at_different_depths(self):
        # Each layer is a single closed path (so the joins are mitred and
        # the band has no seams) and stops at its own point inside the
        # disk, which is what feathers the end.
        sys = _transfer_system()
        mdot = sys.find("donor").props["mass"].rate()
        stream = StreamArtist("donor", "accretor", mdot, layers=4)
        view = SystemView(sys, artists=[stream])
        view.progress.set_value(0.5)
        view.refresh()
        assert len(stream.bands) == 4
        centre = _vec3(_projected(view).pos[sys.find("accretor")])
        closest = []
        for band in stream.bands:
            assert len(band.points) > 0
            # A closed ribbon: the path returns to where it started.
            assert np.linalg.norm(band.points[0] - band.points[-1]) < 1e-6
            closest.append(float(np.linalg.norm(band.points - centre, axis=1).min()))
        # The outer (widest) layer runs furthest and the thin bright core
        # stops short, so the end is feathered rather than cut off square.
        assert closest == sorted(closest)
        assert closest[-1] - closest[0] > 0.05

    def test_disk_radius_does_not_depend_on_the_accretor_size(self):
        # The circularisation radius is set by the stream's angular
        # momentum, which is a property of the binary.  A bigger accretor
        # does not make a bigger disk -- it just swallows material that
        # would have circularised inside it.
        small = _disk_line(r_acc=0.3)
        large = _disk_line(r_acc=2.0)
        assert np.isclose(small.disk, large.disk, rtol=1e-6)

    def test_disk_radius_grows_with_the_mass_ratio(self):
        # More angular momentum arrives when the accretor is heavier, so
        # the material settles further out.
        assert _disk_line(r_acc=0.3, q=1.0).disk > _disk_line(r_acc=0.3, q=0.2).disk

    def test_disk_radius_matches_the_standard_formula(self):
        # r_circ = b1**4 / m2, with b1 the L1-to-accretor distance, in
        # units of the separation (Lubow & Shu 1975; Flannery 1975).
        # For q = 1, b1 = 0.5a, so r_circ = 0.5**4 / 0.5 = 0.125a.
        line, sep = _disk_line(r_acc=0.3, q=1.0, with_sep=True)
        assert np.isclose(line.disk / sep, 0.125, rtol=1e-6)

    def test_a_stream_absorbed_by_the_star_leaves_only_a_thin_ring(self):
        # When the material would circularise inside the accretor it is
        # swallowed instead, so the disk collapses to a ring at the
        # surface rather than reaching out to ``disk``.
        line = _disk_line(r_acc=2.0)
        assert line.disk < line.r2

    def test_particles_are_hidden_outside_the_episode(self):
        sys = _transfer_system()
        mdot = sys.find("donor").props["mass"].rate()
        parts = StreamParticlesArtist("donor", "accretor", mdot)
        view = SystemView(sys, artists=[parts])
        for s in (0.0, 0.2, 0.8, 1.0):
            view.progress.set_value(s)
            view.refresh()
            assert max(float(d.get_fill_opacity()) for d in parts.dots) == 0.0

    def test_particles_stay_inside_the_ribbon(self):
        # The particles scatter across the stream's width, so they are not
        # all on the centreline -- but none may stray outside the band.
        sys = _transfer_system()
        mdot = sys.find("donor").props["mass"].rate()
        parts = StreamParticlesArtist("donor", "accretor", mdot)
        view = SystemView(sys, artists=[parts])
        view.progress.set_value(0.5)
        view.refresh()
        line = _centreline(_projected(view), "donor", "accretor")
        centre = line.sample(400)
        for dot in parts.dots:
            c = dot.get_center()
            assert np.min(np.linalg.norm(centre - c, axis=1)) < 0.25

    def test_particles_scatter_across_the_width(self):
        # A fixed random lateral offset per particle, so the stream reads as
        # a band of material rather than a single file of dots.
        sys = _transfer_system()
        mdot = sys.find("donor").props["mass"].rate()
        parts = StreamParticlesArtist("donor", "accretor", mdot, n_particles=40)
        view = SystemView(sys, artists=[parts])
        view.progress.set_value(0.5)
        view.refresh()
        line = _centreline(_projected(view), "donor", "accretor")
        centre = line.sample(400)
        # Distance of each dot from the nearest centreline point.
        off = np.array([np.min(np.linalg.norm(centre - d.get_center(), axis=1)) for d in parts.dots])
        assert off.max() > 0.02
        # And the scatter is not all on one side.
        assert len(np.unique(np.round(parts.lateral, 6))) > 1

    def test_particles_are_sized_off_the_larger_body(self):
        # Sizing off the smaller body makes the dots sub-pixel whenever the
        # accretor is compact, which is the usual case for a stream.
        sys = _transfer_system()
        mdot = sys.find("donor").props["mass"].rate()
        parts = StreamParticlesArtist("donor", "accretor", mdot, particle_size=0.09)
        view = SystemView(sys, artists=[parts])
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
        mdot = sys.find("donor").props["mass"].rate()
        parts = StreamParticlesArtist("donor", "accretor", mdot)
        view = SystemView(sys, artists=[parts])
        view.progress.set_value(0.45)
        view.refresh()
        before = np.array([d.get_center() for d in parts.dots])
        view.progress.set_value(0.46)
        view.refresh()
        after = np.array([d.get_center() for d in parts.dots])
        assert np.abs(after - before).max() > 1e-4

    def test_zero_rate_hides_everything(self):
        # A rate that is identically zero must not divide by zero or draw.
        sys = _transfer_system()
        stream = StreamArtist("donor", "accretor", Quantity.constant(0.0))
        parts = StreamParticlesArtist("donor", "accretor", Quantity.constant(0.0))
        disk = AccretionDiskArtist("donor", "accretor", Quantity.constant(0.0))
        view = SystemView(sys, artists=[stream, parts, disk])
        view.progress.set_value(0.5)
        view.refresh()
        assert max(float(b.get_fill_opacity()) for b in stream.bands) == 0.0
        assert max(float(d.get_fill_opacity()) for d in parts.dots) == 0.0
        assert max(float(r.get_fill_opacity()) for r in disk.rings) == 0.0

    def test_disk_is_hidden_outside_the_episode(self):
        sys = _transfer_system()
        mdot = sys.find("donor").props["mass"].rate()
        disk = AccretionDiskArtist("donor", "accretor", mdot)
        view = SystemView(sys, artists=[disk])
        for s in (0.0, 0.2, 0.8, 1.0):
            view.progress.set_value(s)
            view.refresh()
            assert max(float(r.get_fill_opacity()) for r in disk.rings) == 0.0

    def test_disk_sits_on_the_accretor(self):
        sys = _transfer_system()
        mdot = sys.find("donor").props["mass"].rate()
        disk = AccretionDiskArtist("donor", "accretor", mdot)
        view = SystemView(sys, artists=[disk])
        view.progress.set_value(0.5)
        view.refresh()
        frame = sys.evaluate(0.5)
        expected = project(frame.pos[sys.find("accretor")], zoom=view.zoom_at(0.5))
        assert np.allclose(disk.rings[0].get_center(), expected, atol=1e-6)

    def test_disk_starts_at_the_accretor_surface(self):
        # The disk never reaches inside the star: its inner edge is the
        # accretor's own radius.
        sys = _transfer_system()
        mdot = sys.find("donor").props["mass"].rate()
        disk = AccretionDiskArtist("donor", "accretor", mdot)
        view = SystemView(sys, artists=[disk])
        view.progress.set_value(0.5)
        view.refresh()
        line = _centreline(_projected(view), "donor", "accretor")
        centre = disk.rings[0].get_center()
        radii = np.linalg.norm(disk.rings[0].points - centre, axis=1)
        assert np.isclose(radii.min(), line.r2, rtol=1e-3)

    def test_disk_fades_outward(self):
        # Brightest at the inner edge, so the arriving stream blends into
        # the faint outer rim instead of meeting a hard edge.
        sys = _transfer_system()
        mdot = sys.find("donor").props["mass"].rate()
        disk = AccretionDiskArtist("donor", "accretor", mdot, layers=4)
        view = SystemView(sys, artists=[disk])
        view.progress.set_value(0.5)
        view.refresh()
        ops = [float(r.get_fill_opacity()) for r in disk.rings]
        assert ops[0] > ops[-1]
        assert np.all(np.diff(ops) < 1e-9)


def _ringed(*, camera=None):
    """A planet with one ring, viewed through ``camera``."""
    from astronim import ConcentricGroup, Ring

    planet = Body("planet", mass=1.0, radius=0.5)
    ring = Ring("rings", inner=1.0, outer=2.0)
    system = System(ConcentricGroup((planet, ring), name="sys"), TimeMap.linear(0.0, 100.0))
    return SystemView(system, camera=camera)


def _extents(points):
    """The ``(x, y)`` extent of a point cloud, centred on its mean."""
    d = points - points.mean(axis=0)
    return float(d[:, 0].max() - d[:, 0].min()), float(d[:, 1].max() - d[:, 1].min())


class TestRingArtist:
    def test_ring_is_a_circle_from_above(self):
        # The default view looks straight down, so the ring is a circle.
        from astronim.render.artists.ring import RingArtist

        view = _ringed()
        art = next(a for a in view.artists if isinstance(a, RingArtist))
        x, y = _extents(art.ann.points)
        assert np.isclose(x, y)

    def test_ring_is_an_ellipse_when_tilted(self):
        # The ring lies in the system's equatorial plane, so a tilted
        # camera must foreshorten it rather than draw a circle.
        from manim import ThreeDCamera

        from astronim.render.artists.ring import RingArtist

        cam = ThreeDCamera(phi=0.9, theta=-1.2, focal_distance=1e9)
        view = _ringed(camera=cam)
        art = next(a for a in view.artists if isinstance(a, RingArtist))
        x, y = _extents(art.ann.points)
        assert not np.isclose(x, y)
        # Foreshortening shrinks one axis but never grows either.
        assert min(x, y) < max(x, y)

    def test_ring_keeps_its_radii(self):
        # The ellipse is a projection of the same annulus, so its larger
        # extent is still the outer radius times the zoom.
        from astronim.render.artists.ring import RingArtist

        view = _ringed()
        art = next(a for a in view.artists if isinstance(a, RingArtist))
        x, _ = _extents(art.ann.points)
        assert np.isclose(x, 2.0 * 2.0 * view.zoom)


class TestPipeline:
    """The four steps of building a visualisation, each usable alone."""

    def test_assemble_is_a_plain_function(self):
        # Step 2 does not need a SystemView.
        from astronim.render import assemble

        artists = assemble(_binary())
        assert any(isinstance(x, SphereArtist) for x in artists)

    def test_assemble_matches_what_the_view_builds(self):
        from astronim.render import assemble

        sys = _binary()
        assert [type(a) for a in assemble(sys)] == [type(a) for a in SystemView(sys).artists]

    def test_trails_come_from_the_orbit_group(self):
        # Trails are an orbit's artists, not a separate assembly step.
        from astronim.render import TrailArtist, assemble

        sys = _binary()
        assert any(isinstance(a, TrailArtist) for a in assemble(sys))
        sys.find("bin").drop("trail")
        assert not any(isinstance(a, TrailArtist) for a in assemble(sys))

    def test_trail_style_reaches_the_trail(self):
        from astronim.render import TrailArtist, assemble

        sys = _binary()
        bin_ = sys.find("bin")
        # Style the node's own artist: assemble() copies the cache, so a
        # change made to a copy would not survive the next assemble().
        trail = next(a for a in bin_.artists if isinstance(a, TrailArtist))
        trail.relative_to = bin_
        trail.orbits = (bin_, 1.0)
        trail.stroke_width = 3.0
        trail = next(a for a in assemble(sys) if isinstance(a, TrailArtist))
        assert trail.relative_to is bin_
        assert trail.orbits == (bin_, 1.0)
        assert trail.stroke_width == 3.0

    def test_fit_zoom_is_a_plain_function(self):
        # Step 3 does not need a SystemView either.
        from astronim.render import fit_zoom

        zoom = fit_zoom(_binary(), (14.0, 8.0))
        assert zoom > 0

    def test_fit_zoom_matches_the_view_default(self):
        from astronim.render import fit_zoom

        sys = _binary()
        assert np.isclose(fit_zoom(sys, (14.0, 8.0)), SystemView(sys, frame=(14.0, 8.0)).zoom)

    def test_fit_zoom_at_varies_with_progress(self):
        from astronim.render import fit_zoom_at

        sys = _binary()
        assert np.isclose(fit_zoom_at(sys, 0.0, (14.0, 8.0)), fit_zoom_at(sys, 1.0, (14.0, 8.0)))

    def test_frame_to_screen_is_the_identity_without_a_view(self):
        # A frame straight from System.evaluate has no projection, so the
        # mapping is a no-op rather than an error.
        frame = _binary().evaluate(0.0)
        pts = np.array([[1.0, 2.0, 0.0]])
        assert np.allclose(frame.to_screen(pts), pts)

    def test_frame_to_screen_uses_the_frames_projection(self):
        # The view hands the frame a mapping; to_screen is that mapping.
        frame = _binary().evaluate(0.0)
        frame.project = lambda pts, s: np.asarray(pts, dtype=float) * 2.0
        pts = np.array([[1.0, 2.0, 0.0]])
        assert np.allclose(frame.to_screen(pts), pts * 2.0)

    def test_frame_to_screen_matches_the_view(self):
        # An artist drawing a curve must land where the view put the bodies.
        sys = _binary()
        view = SystemView(sys)
        frame = sys.evaluate(0.5)
        frame.project = view._projection(rotation(view.camera))
        p = np.asarray(frame.pos[sys.find("a")], dtype=float)
        expected = project(p, rot=rotation(view.camera), zoom=view.zoom_at(0.5), pan=view.pan_at(0.5))
        assert np.allclose(frame.to_screen(p), expected)

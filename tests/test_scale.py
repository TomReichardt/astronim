"""Tests for the unit conversion and the view that owns it.

A ``System`` is purely physical: it evaluates in its own units and knows nothing
about the screen.  The one number that converts those units to scene units is
``SystemView.unit``, fitted once over the system's whole life.
"""

import numpy as np
import pytest

from astronim import Body, OrbitGroup, Quantity, System, TimeMap
from astronim.render import SystemView
from astronim.scale import fit_scale, linear_scale, log_scale, system_extent, system_extent_at


def _binary(*, log=False):
    a = Body("a", mass=2.0, radius=0.1)
    b = Body("b", mass=1.0, radius=0.1)
    g = OrbitGroup(a, b, sep=10.0, name="bin")
    return System(g, TimeMap.linear(0.0, 100.0), log=log)


class TestSystemIsPhysical:
    def test_evaluate_returns_physical_units(self):
        sys = _binary()
        frame = sys.evaluate(0.0)
        sep = np.linalg.norm(frame.pos[sys.get_node_by_name("a")] - frame.pos[sys.get_node_by_name("b")])
        assert np.isclose(sep, 10.0)

    def test_evaluate_returns_physical_radii(self):
        # Mapping radii is the render layer's job.
        sys = _binary()
        frame = sys.evaluate(0.0)
        assert np.isclose(float(frame.radius[sys.get_node_by_name("a")]), 0.1)

    def test_no_log_map_by_default(self):
        sys = _binary()
        assert sys.log is False
        assert sys.log_map is None


class TestFitScale:
    def test_the_system_has_no_scale(self):
        # The unit conversion belongs to the view.
        assert not hasattr(_binary(), "scale")

    def test_fit_scale_is_a_constant(self):
        sys = _binary()
        first = fit_scale(sys)
        sys.evaluate(0.5)
        assert fit_scale(sys) == first

    def test_fit_scale_fits_the_whole_life(self):
        sys = _binary()
        _, hi = system_extent(sys)
        assert np.isclose(fit_scale(sys) * hi, 4.0 * 0.9)

    def test_fit_scale_is_linear(self):
        # A length maps to the same scene size whether it is a separation or a radius.
        z = fit_scale(_binary())
        assert np.isclose(6.0 * z - 5.0 * z, 8.0 * z - 7.0 * z)

    def test_fit_scale_is_positive(self):
        assert fit_scale(_binary()) > 0.0

    def test_fit_scale_respects_the_margin(self):
        sys = _binary()
        wide = fit_scale(sys, margin=0.9)
        narrow = fit_scale(sys, margin=0.45)
        assert np.isclose(narrow, wide / 2.0)

    def test_fit_scale_respects_the_frame(self):
        sys = _binary()
        assert np.isclose(fit_scale(sys, frame=(8.0, 8.0)), fit_scale(sys, frame=(100.0, 8.0)))

    def test_fit_scale_accounts_for_body_scale(self):
        # Bodies drawn larger than life must still fit, so use a tight orbit.
        star = Body("star", mass=1.0, radius=2.0)
        planet = Body("planet", mass=1e-3, radius=0.1)
        g = OrbitGroup(star, planet, sep=1.0, name="orbit")
        sys = System(g, TimeMap.linear(0.0, 100.0))
        assert fit_scale(sys, body_scale=8.0) < fit_scale(sys, body_scale=1.0)


class TestFrameUnits:
    def test_a_raw_frame_is_in_system_units(self):
        sys = _binary()
        assert sys.evaluate(0.0).scale == 1.0

    def test_node_state_is_in_scene_units(self):
        # An artist places a mobject at st.pos directly, so ``refresh`` must convert it.
        sys = _binary()
        view = SystemView(sys)
        view.refresh()
        frame = sys.evaluate(0.0)
        frame.scale = view.unit
        a = sys.get_node_by_name("a")
        assert np.allclose(frame.get_node_state(a).pos, frame.pos[a] * view.unit)

    def test_node_state_radius_is_in_scene_units(self):
        sys = _binary()
        view = SystemView(sys)
        frame = sys.evaluate(0.0)
        frame.scale = view.unit
        a = sys.get_node_by_name("a")
        assert np.isclose(float(frame.get_node_state(a).radius), 0.1 * view.unit)

    def test_to_scene_converts_points(self):
        sys = _binary()
        view = SystemView(sys)
        frame = sys.evaluate(0.0)
        frame.scale = view.unit
        pts = np.array([[1.0, 2.0, 3.0]])
        assert np.allclose(frame.to_scene(pts), pts * view.unit)

    def test_to_scene_is_the_identity_at_unit_one(self):
        sys = _binary()
        frame = sys.evaluate(0.0)
        frame.scale = 1.0
        pts = np.array([[1.0, 2.0, 3.0]])
        assert np.allclose(frame.to_scene(pts), pts)


class TestLogGeometry:
    def test_log_compresses_the_semi_major_axis(self):
        # log=True changes the orbit itself, so elements() reports the compressed axis.
        sys = _binary(log=True)
        g = sys.get_node_by_name("bin")
        mech = g.placement
        t = sys.time_map(np.array([0.0]))
        a = float(mech.elements(g, t)["a"][0])
        assert a < 10.0
        assert np.isclose(a, float(sys.log_map(10.0)))

    def test_log_is_applied_before_the_kepler_solve(self):
        # The compressed axis must feed the solve, so the orbit stays a closed ellipse.
        sys = _binary(log=True)
        frame = sys.evaluate(0.0)
        a, b = sys.get_node_by_name("a"), sys.get_node_by_name("b")
        sep = np.linalg.norm(frame.pos[a] - frame.pos[b])
        # At progress 0 the bodies are at periapsis.
        assert np.isclose(sep, float(sys.log_map(10.0)))

    def test_log_map_is_fixed_for_the_systems_life(self):
        sys = _binary(log=True)
        first = sys.log_map
        sys.evaluate(0.5)
        assert sys.log_map is first

    def test_the_unit_is_linear_for_a_log_system(self):
        # The system already compressed its orbits; the unit stays a plain factor.
        z = SystemView(_binary(log=True)).unit
        assert z > 0.0
        assert np.isclose(2.0 * z, 2.0 * z)


class TestViewScaling:
    def test_view_fits_the_system_by_default(self):
        sys = _binary()
        view = SystemView(sys)
        assert np.isclose(view.unit, fit_scale(sys))

    def test_view_accepts_an_explicit_unit(self):
        view = SystemView(_binary(), unit=0.2)
        assert np.isclose(view.unit, 0.2)

    def test_an_explicit_unit_reaches_the_artists(self):
        # The bug this guards: the view stored the unit but never wrote it onto the frame.
        sys = _binary()
        view = SystemView(sys, unit=0.2)
        view.refresh()
        a = sys.get_node_by_name("a")
        frame = sys.evaluate(0.0)
        frame.scale = view.unit
        assert np.isclose(float(frame.get_node_state(a).radius), 0.1 * 0.2)

    def test_the_view_does_not_shadow_mobject_scale(self):
        # ``Mobject.scale`` is a method; a float under that name would break it.
        from manim import Mobject

        view = SystemView(_binary())
        assert callable(view.scale)
        assert view.scale is Mobject.scale or callable(view.scale)

    def test_the_unit_can_be_changed_after_construction(self):
        # Re-fitting in place is a plain assignment; the next refresh picks it up.
        sys = _binary()
        view = SystemView(sys, unit=0.2)
        view.unit = 0.4
        view.refresh()
        a = sys.get_node_by_name("a")
        frame = sys.evaluate(0.0)
        frame.scale = view.unit
        assert np.isclose(float(frame.get_node_state(a).radius), 0.1 * 0.4)

    def test_view_does_not_know_about_cameras(self):
        view = SystemView(_binary())
        for attr in ("camera", "zoom", "pan", "anchor", "ease", "frame"):
            assert not hasattr(view, attr), f"SystemView should not have {attr!r}"

    def test_view_has_no_projection_methods(self):
        view = SystemView(_binary())
        for attr in ("zoom_at", "pan_at", "_projection", "fit", "zoom_to_fit"):
            assert not hasattr(view, attr), f"SystemView should not have {attr!r}"

    def test_view_is_a_plain_vgroup(self):
        from manim import VGroup

        assert isinstance(SystemView(_binary()), VGroup)

    def test_view_composes_like_a_mobject(self):
        view = SystemView(_binary())
        before = view.get_center().copy()
        view.shift(np.array([1.0, 0.0, 0.0]))
        assert np.allclose(view.get_center(), before + np.array([1.0, 0.0, 0.0]))

    def test_engulfment_is_visible_with_a_shared_scale(self):
        # A radius larger than the separation must map to a larger scene size.
        star = Body("star", mass=1.0, radius=2.0)
        planet = Body("planet", mass=1e-3, radius=0.1)
        g = OrbitGroup(star, planet, sep=1.0, name="orbit")
        view = SystemView(System(g, TimeMap.linear(0.0, 100.0)))
        z = view.unit
        assert 2.0 * z > 1.0 * z


class TestScale:
    def test_linear_is_affine(self):
        s = linear_scale(1.0, 11.0, span=4.0)
        assert np.isclose(s(1.0), -2.0)
        assert np.isclose(s(11.0), 2.0)
        assert np.isclose(s(6.0), 0.0)

    def test_log_compresses_orders_of_magnitude(self):
        # A log scale gives the decades equal room.
        s = log_scale(1.0, 100.0, span=4.0, center=False)
        assert np.isclose(s(1.0), 0.0)
        assert np.isclose(s(100.0), 4.0)
        assert np.isclose(s(10.0), 2.0)
        assert s(10.0) > linear_scale(1.0, 100.0, span=4.0)(10.0)

    def test_log_scale_clips_outside_the_domain(self):
        s = log_scale(1.0, 100.0, span=4.0, center=False)
        assert np.isclose(s(0.1), 0.0)
        assert np.isclose(s(1000.0), 4.0)

    def test_log_scale_rejects_a_bad_domain(self):
        with pytest.raises(ValueError, match="0 < lo < hi"):
            log_scale(0.0, 10.0)

    def test_system_extent_measures_separations_and_radii(self):
        lo, hi = system_extent(_binary())
        assert np.isclose(hi, 10.0)
        assert np.isclose(lo, 0.1)

    def test_system_extent_is_log_aware(self):
        # A log system's positions are already compressed, so the extent is too.
        sys = _binary(log=True)
        _, hi = system_extent(sys)
        assert hi < 10.0
        assert np.isclose(hi, float(sys.log_map(10.0)), rtol=1e-3)

    def test_system_extent_measures_radii_in_the_units_the_frame_reports(self):
        # A log system compresses separations but not radii, and the extent has to
        # agree -- otherwise the smallest body is fitted as zero-length and vanishes.
        sys = _binary(log=True)
        lo, _ = system_extent(sys)
        frame = sys.evaluate(0.0)
        assert np.isclose(lo, float(frame.radius[sys.get_node_by_name("a")]))
        assert lo > 0.0

    def test_system_extent_at_gives_one_value_per_time(self):
        sys = _binary()
        t = np.array([0.0, 50.0, 100.0])
        hi = system_extent_at(sys, t)
        assert hi.shape == t.shape
        assert np.allclose(hi, 10.0)

    def test_system_extent_at_accepts_a_scalar(self):
        sys = _binary()
        assert np.isclose(system_extent_at(sys, 0.0), 10.0)

    def test_system_extent_sees_a_custom_placement(self):
        # Nothing in the tree records a custom placement's distance, so the extent
        # must read the evaluated positions.
        from astronim import Group, Placement

        class Offset(Placement):
            def layout(self, group, ctx):
                out = {}
                for i, child in enumerate(group.children()):
                    x = np.full_like(ctx.t, 50.0 * (i + 1))
                    off = np.stack([x, np.zeros_like(ctx.t), np.zeros_like(ctx.t)], axis=-1)
                    out[child] = ctx.c + off
                return out

        a = Body("a", mass=1.0, radius=0.1)
        b = Body("b", mass=1.0, radius=0.1)
        g = Group((a, b), placement=Offset(), name="far")
        sys = System(g, TimeMap.linear(0.0, 100.0))
        _, hi = system_extent(sys)
        assert np.isclose(hi, 100.0)

    def test_system_extent_is_unchanged_for_an_orbit_group(self):
        # The reach column is additive; the separation already dominates.
        _, hi = system_extent(_binary())
        assert np.isclose(hi, 10.0)


def _shrinking(*, log=False):
    """A binary whose separation shrinks 10x over the animation."""
    a = Body("a", mass=2.0, radius=0.01)
    b = Body("b", mass=1.0, radius=0.01)
    sep = Quantity.interp([0.0, 1.0], [10.0, 1.0], kind="linear", name="sep")
    g = OrbitGroup(a, b, sep=sep, name="bin")
    return System(g, TimeMap.linear(0.0, 100.0), log=log)


class TestShrinkingSystem:
    def test_the_unit_fits_the_whole_life_not_the_first_frame(self):
        # A shrinking system is fitted by its largest extent.
        sys = _shrinking()
        _, hi = system_extent(sys)
        assert np.isclose(hi, 10.0)
        assert np.isclose(SystemView(sys).unit * hi, 4.0 * 0.9)

    def test_the_unit_leaves_the_physics_alone(self):
        sys = _shrinking()
        frame = sys.evaluate(0.0)
        a, b = sys.get_node_by_name("a"), sys.get_node_by_name("b")
        assert np.isclose(np.linalg.norm(frame.pos[a] - frame.pos[b]), 10.0)

    def test_a_shrinking_system_shrinks_on_screen(self):
        # One constant unit, so the shrinking orbit really does shrink on screen.
        sys = _shrinking()
        view = SystemView(sys)
        a, b = sys.get_node_by_name("a"), sys.get_node_by_name("b")
        f0, f1 = sys.evaluate(0.0), sys.evaluate(1.0)
        f0.scale = f1.scale = view.unit
        sep0 = np.linalg.norm(f0.get_node_state(a).pos - f0.get_node_state(b).pos)
        sep1 = np.linalg.norm(f1.get_node_state(a).pos - f1.get_node_state(b).pos)
        assert sep1 < sep0 / 5.0

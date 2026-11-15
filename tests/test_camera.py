"""Tests for the render Camera and the view-owned length scaling."""

import numpy as np
import pytest

from astronim import Body, LengthScale, OrbitGroup, System, TimeMap
from astronim.orbit.group import OrbitPlacement
from astronim.render import Camera, SystemView


def _binary(*, log=False):
    a = Body("a", mass=2.0, radius=0.1)
    b = Body("b", mass=1.0, radius=0.1)
    g = OrbitGroup(a, b, sep=10.0, name="bin")
    return System(g, TimeMap.linear(0.0, 100.0), log=log)


class TestCamera:
    def test_default_is_identity(self):
        # The default top-down camera leaves x, y unchanged.
        cam = Camera()
        pos = np.array([[1.0, 2.0, 3.0], [-1.0, 0.5, 0.0]])
        out = cam.project(pos)
        assert np.allclose(out, pos[:, :2])

    def test_rotation_is_orthonormal(self):
        # The screen basis should be orthonormal: projecting a point
        # lying in the screen plane preserves its distance from origin.
        cam = Camera(direction=(0.0, 1.0, 0.0))  # look along +y
        # A point in the plane perpendicular to the view direction.
        pos = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        out = cam.project(pos)
        # Both points lie in the screen plane, so their projected
        # distance from the origin equals their 3D distance.
        assert np.allclose(np.linalg.norm(out, axis=1), np.linalg.norm(pos, axis=1))

    def test_systemview_accepts_camera(self):
        sys = _binary()
        cam = Camera(direction=(0.0, 1.0, 0.0))
        view = SystemView(sys, camera=cam)
        assert view.camera is cam


class TestSystemIsPhysical:
    def test_evaluate_returns_physical_units(self):
        # A System is purely physical: no scale means no scene conversion.
        sys = _binary()
        frame = sys.evaluate(0.0)
        # The two bodies sit at +/- half the 10-unit separation.
        sep = np.linalg.norm(frame.pos[sys.find("a")] - frame.pos[sys.find("b")])
        assert np.isclose(sep, 10.0)

    def test_evaluate_returns_physical_radii(self):
        # Radii are always physical; mapping them is the render layer's job.
        sys = _binary()
        frame = sys.evaluate(0.0)
        assert np.isclose(float(frame.radius[sys.find("a")]), 0.1)

    def test_frame_scale_is_none_without_a_view(self):
        sys = _binary()
        assert sys.evaluate(0.0).scale is None

    def test_no_log_map_by_default(self):
        sys = _binary()
        assert sys.log is False
        assert sys.log_map is None


class TestLogGeometry:
    def test_log_compresses_the_semi_major_axis(self):
        # log=True changes the orbit itself, so elements() reports the
        # compressed semi-major axis.
        sys = _binary(log=True)
        mech = sys.mechanics_for(OrbitPlacement)
        g = sys.find("bin")
        t = sys.time_map(np.array([0.0]))
        a = float(mech.elements(g, np.array([0.0]), t)["a"][0])
        assert a < 10.0
        assert np.isclose(a, float(sys.log_map(10.0)))

    def test_log_is_applied_before_the_kepler_solve(self):
        # The compressed axis must feed the solve, so the orbit stays a
        # closed ellipse rather than a warped one.
        sys = _binary(log=True)
        frame = sys.evaluate(0.0)
        a, b = sys.find("a"), sys.find("b")
        sep = np.linalg.norm(frame.pos[a] - frame.pos[b])
        # At progress 0 the bodies are at periapsis, so the separation is
        # exactly the compressed semi-major axis.
        assert np.isclose(sep, float(sys.log_map(10.0)))

    def test_log_map_is_fixed_for_the_systems_life(self):
        sys = _binary(log=True)
        first = sys.log_map
        sys.evaluate(0.5)
        assert sys.log_map is first

    def test_view_rejects_log_on_top_of_log(self):
        # The system already compressed; a second log would compress twice.
        with pytest.raises(ValueError, match="always linear"):
            SystemView(_binary(log=True), scale="log")

    def test_view_defaults_to_linear_for_a_log_system(self):
        view = SystemView(_binary(log=True))
        assert view.scale.kind == "linear"


class TestViewScaling:
    def test_view_owns_a_fitted_scale(self):
        sys = _binary()
        view = SystemView(sys, frame=(14.222, 8.0))
        assert view.scale.domain is not None and view.scale.range is not None
        # The largest orbit (sep=10) maps to <= half the frame height.
        assert view.scale.sep(10.0) <= 4.0
        assert view.scale.sep(10.0) > 0.0

    def test_view_fit_method(self):
        sys = _binary()
        view = SystemView(sys)
        view.fit(frame=(14.222, 8.0))
        assert view.scale.sep(10.0) <= 4.0
        assert view.scale.sep(10.0) > 0.0

    def test_shared_scale_is_linear_and_consistent(self):
        # Separations and radii share one linear factor, so a length maps
        # to the same scene size whether it is a separation or a radius.
        view = SystemView(_binary(), frame=(14.222, 8.0))
        assert np.isclose(view.scale.sep(5.0), view.scale.radius(5.0))
        # Linear (affine): equal physical steps map to equal scene steps.
        step_a = view.scale.sep(6.0) - view.scale.sep(5.0)
        step_b = view.scale.sep(8.0) - view.scale.sep(7.0)
        assert np.isclose(step_a, step_b)

    def test_body_scale_enlarges_bodies_only(self):
        # body_scale multiplies radii but leaves separations unchanged.
        sys = _binary()
        v1 = SystemView(sys, frame=(14.222, 8.0), body_scale=1.0)
        v2 = SystemView(sys, frame=(14.222, 8.0), body_scale=2.0)
        assert np.isclose(v1.scale.sep(10.0), v2.scale.sep(10.0))
        assert np.isclose(v2.scale.radius(1.0), 2.0 * v1.scale.radius(1.0))

    def test_engulfment_is_visible_with_shared_scale(self):
        # A body whose physical radius exceeds an orbit's separation must
        # map to a larger scene size than that separation.
        star = Body("star", mass=1.0, radius=2.0)
        planet = Body("planet", mass=1e-3, radius=0.1)
        g = OrbitGroup(star, planet, sep=1.0, name="orbit")
        view = SystemView(System(g, TimeMap.linear(0.0, 100.0)))
        assert float(view.scale.radius(2.0)) > float(view.scale.sep(1.0))

    def test_view_rejects_a_log_scale(self):
        # Log compression is geometry, not rendering; the view is linear only.
        with pytest.raises(ValueError, match="always linear"):
            SystemView(_binary(), scale="log")

    def test_view_accepts_explicit_length_scale(self):
        s = LengthScale("linear", domain=(0.0, 10.0), range=(0.0, 2.0))
        view = SystemView(_binary(), scale=s)
        assert view.scale is s
        assert np.isclose(view.scale.sep(10.0), 2.0)

    def test_log_scale_is_applied_before_the_kepler_solve(self):
        # A log scale must be applied to the semi-major axis, not to the
        # finished positions: the orbit stays a closed ellipse.
        sys = _binary(log=True)
        frame = sys.evaluate(0.0)
        a, b = sys.find("a"), sys.find("b")
        sep = np.linalg.norm(frame.pos[a] - frame.pos[b])
        # At progress 0 the bodies are at periapsis, so the separation is
        # exactly the compressed semi-major axis.
        assert np.isclose(sep, float(sys.log_map(10.0)))


class TestLengthScale:
    def test_linear_is_affine(self):
        # A linear scale maps equal physical steps to equal scene steps.
        s = LengthScale("linear", domain=(1.0, 11.0), range=(0.0, 4.0))
        assert np.isclose(s.sep(1.0), 0.0)
        assert np.isclose(s.sep(11.0), 4.0)
        assert np.isclose(s.sep(6.0), 2.0)

    def test_log_compresses_orders_of_magnitude(self):
        # A log scale gives the decades equal room, so a value 100x larger
        # is not 100x further out.
        s = LengthScale("log", domain=(1.0, 100.0), range=(0.0, 4.0))
        assert np.isclose(s.sep(1.0), 0.0)
        assert np.isclose(s.sep(100.0), 4.0)
        assert np.isclose(s.sep(10.0), 2.0)
        # Linear would put 10 at ~0.36; log puts it at the midpoint.
        assert s.sep(10.0) > LengthScale("linear", domain=(1.0, 100.0), range=(0.0, 4.0)).sep(10.0)

    def test_explicit_domain_and_range_are_respected(self):
        s = LengthScale("linear", domain=(0.0, 10.0), range=(0.0, 5.0))
        assert np.isclose(s.sep(10.0), 5.0)
        assert np.isclose(s.sep(0.0), 0.0)

    def test_body_scale_scales_radii_only(self):
        s = LengthScale("linear", domain=(0.0, 10.0), range=(0.0, 5.0), body_scale=2.0)
        assert np.isclose(s.sep(5.0), 2.5)
        # radius(5) == sep(5 * body_scale) == sep(10) == 5.0
        assert np.isclose(s.radius(5.0), 5.0)

    def test_fit_fills_domain_and_range(self):
        sys = _binary()
        s = LengthScale("linear").fit(sys, frame=(14.222, 8.0))
        assert s.domain is not None and s.range is not None
        assert s.range == (0.0, 4.0 * 0.9)
        assert s.sep(10.0) <= 4.0

    def test_pos_preserves_all_quadrants(self):
        # sep() clips to the domain because lengths are non-negative, so it
        # must not be used on signed position vectors: doing so folds every
        # negative coordinate onto zero and squashes the scene into one
        # quadrant.
        s = LengthScale("linear", domain=(0.0, 30.0), range=(0.0, 3.6))
        q = np.array([[10.0, 10.0, 0.0], [-10.0, 10.0, 0.0], [-10.0, -10.0, 0.0], [10.0, -10.0, 0.0]])
        out = s.pos(q)
        # Each quadrant keeps its sign pattern.
        assert np.allclose(np.sign(out[:, :2]), np.sign(q[:, :2]))
        # And the magnitudes are all equal, as they were on input.
        assert np.allclose(np.linalg.norm(out, axis=-1), np.linalg.norm(out[0]))

    def test_pos_matches_sep_on_magnitude(self):
        # A position's mapped distance from the origin equals sep() of its
        # physical distance.
        s = LengthScale("linear", domain=(0.0, 30.0), range=(0.0, 3.6))
        p = np.array([-5.0, 3.0, 0.0])
        assert np.isclose(np.linalg.norm(s.pos(p)), float(s.sep(np.linalg.norm(p))))

    def test_pos_handles_the_origin(self):
        s = LengthScale("linear", domain=(0.0, 30.0), range=(0.0, 3.6))
        assert np.allclose(s.pos(np.zeros(3)), 0.0)

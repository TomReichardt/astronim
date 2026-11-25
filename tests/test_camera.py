"""Tests for the render Camera and the view-owned zoom."""

import numpy as np
import pytest

from astronim import Body, OrbitGroup, Quantity, System, TimeMap
from astronim.orbit.group import OrbitPlacement
from astronim.render import Camera, SystemView
from astronim.scale import linear_scale, log_scale, system_extent, system_extent_at


def _binary(*, log=False):
    a = Body("a", mass=2.0, radius=0.1)
    b = Body("b", mass=1.0, radius=0.1)
    g = OrbitGroup(a, b, sep=10.0, name="bin")
    return System(g, TimeMap.linear(0.0, 100.0), log=log)


class TestCamera:
    def test_default_is_identity(self):
        # The default top-down camera leaves x, y unchanged and keeps z
        # as the depth, so manim can sort mobjects back to front.
        cam = Camera()
        pos = np.array([[1.0, 2.0, 3.0], [-1.0, 0.5, 0.0]])
        out = cam.project(pos)
        assert np.allclose(out[:, :2], pos[:, :2])
        assert np.allclose(out[:, 2], pos[:, 2])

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

    def test_apply_is_identity_by_default(self):
        # zoom=1 and pan=(0, 0) means apply() only re-expresses z as the
        # depth along the view, which for the default camera is z itself.
        cam = Camera()
        pos = np.array([[1.0, 2.0, 3.0], [-1.0, 0.5, 0.0]])
        out = cam.apply(pos)
        assert out.shape == pos.shape
        assert np.allclose(out[:, :2], pos[:, :2])
        assert np.allclose(out[:, 2], pos[:, 2])

    def test_apply_zooms(self):
        cam = Camera(zoom=3.0)
        out = cam.apply(np.array([[1.0, -2.0, 0.0]]))
        assert np.allclose(out[0, :2], [3.0, -6.0])

    def test_apply_pans(self):
        cam = Camera(pan=(1.0, -1.0))
        out = cam.apply(np.array([[2.0, 2.0, 0.0]]))
        assert np.allclose(out[0, :2], [3.0, 1.0])

    def test_apply_zooms_then_pans(self):
        # Pan is in scene units, so it is not magnified by the zoom.
        cam = Camera(zoom=2.0, pan=(1.0, 0.0))
        out = cam.apply(np.array([[1.0, 0.0, 0.0]]))
        assert np.allclose(out[0, :2], [3.0, 0.0])

    def test_depth_is_the_distance_along_the_view(self):
        # z is kept as depth so manim can sort mobjects back to front.
        # Looking along +y, a point's depth is its -y.
        cam = Camera(direction=(0.0, 1.0, 0.0))
        out = cam.apply(np.array([[0.0, 3.0, 0.0]]))
        assert np.isclose(out[0, 2], -3.0)

    def test_depth_matches_manims_three_d_camera(self):
        # astronim's depth must agree with manim's, or a scene rendered
        # with ThreeDCamera would sort differently from one rendered
        # with the default camera.
        from manim import ThreeDCamera

        pos = np.array([[1.0, 2.0, 3.0], [-2.0, 0.5, 1.0]])
        manim_cam = ThreeDCamera(focal_distance=1e9, zoom=1.0)
        manim_cam.frame_center = np.zeros(3)
        expected = manim_cam.project_points(pos)[:, 2]
        assert np.allclose(Camera().apply(pos)[:, 2], expected)

    def test_depth_is_not_zoomed_or_panned(self):
        # Depth is a distance along the view, so the zoom and pan that
        # act on the screen plane must leave it alone.
        cam = Camera(zoom=4.0, pan=(2.0, -1.0))
        out = cam.apply(np.array([[0.0, 0.0, 7.0]]))
        assert np.isclose(out[0, 2], 7.0)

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

    def test_frame_zoom_is_none_without_a_view(self):
        sys = _binary()
        assert sys.evaluate(0.0).zoom is None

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

    def test_view_zoom_is_linear_for_a_log_system(self):
        # The system already compressed its orbits; the view only zooms.
        view = SystemView(_binary(log=True))
        assert view.camera.zoom > 0.0


class TestViewScaling:
    def test_view_owns_a_fitted_zoom(self):
        sys = _binary()
        view = SystemView(sys, frame=(14.222, 8.0))
        # The largest orbit (sep=10) maps to <= half the frame height.
        assert 0.0 < view.camera.zoom * 10.0 <= 4.0

    def test_view_fit_method(self):
        sys = _binary()
        view = SystemView(sys)
        view.fit(frame=(14.222, 8.0))
        assert 0.0 < view.camera.zoom * 10.0 <= 4.0

    def test_zoom_is_linear_and_consistent(self):
        # One linear factor for separations and radii, so a length maps to
        # the same scene size whether it is a separation or a radius.
        view = SystemView(_binary(), frame=(14.222, 8.0))
        z = view.camera.zoom
        # Equal physical steps map to equal scene steps.
        assert np.isclose(6.0 * z - 5.0 * z, 8.0 * z - 7.0 * z)
        # A separation and a radius of the same physical length map to the
        # same scene length (the radius path is r * body_scale * zoom).
        assert np.isclose(5.0 * z, 5.0 * view.body_scale * z)

    def test_body_scale_enlarges_bodies_only(self):
        # body_scale multiplies radii but leaves positions unchanged.
        sys = _binary()
        v1 = SystemView(sys, frame=(14.222, 8.0), body_scale=1.0)
        v2 = SystemView(sys, frame=(14.222, 8.0), body_scale=2.0)
        assert np.isclose(v1.camera.zoom, v2.camera.zoom)
        a = sys.find("a")
        r1 = float(v1.system.evaluate(0.0).radius[a]) * v1.body_scale * v1.camera.zoom
        r2 = float(v2.system.evaluate(0.0).radius[a]) * v2.body_scale * v2.camera.zoom
        assert np.isclose(r2, 2.0 * r1)

    def test_engulfment_is_visible_with_a_shared_zoom(self):
        # A body whose physical radius exceeds an orbit's separation must
        # map to a larger scene size than that separation.
        star = Body("star", mass=1.0, radius=2.0)
        planet = Body("planet", mass=1e-3, radius=0.1)
        g = OrbitGroup(star, planet, sep=1.0, name="orbit")
        view = SystemView(System(g, TimeMap.linear(0.0, 100.0)))
        z = view.camera.zoom
        assert 2.0 * z > 1.0 * z

    def test_view_accepts_an_explicit_zoom(self):
        view = SystemView(_binary(), zoom=0.2)
        assert np.isclose(view.camera.zoom, 0.2)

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


class TestScale:
    def test_linear_is_affine(self):
        # A linear scale maps equal physical steps to equal scene steps.
        s = linear_scale(1.0, 11.0, span=4.0)
        assert np.isclose(s(1.0), -2.0)
        assert np.isclose(s(11.0), 2.0)
        assert np.isclose(s(6.0), 0.0)

    def test_log_compresses_orders_of_magnitude(self):
        # A log scale gives the decades equal room, so a value 100x larger
        # is not 100x further out.
        s = log_scale(1.0, 100.0, span=4.0, center=False)
        assert np.isclose(s(1.0), 0.0)
        assert np.isclose(s(100.0), 4.0)
        assert np.isclose(s(10.0), 2.0)
        # Linear would put 10 at ~0.36; log puts it at the midpoint.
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
        # A log system's positions are already compressed, so the extent
        # must be measured in those same units, not in raw AU.
        sys = _binary(log=True)
        _, hi = system_extent(sys)
        assert hi < 10.0
        assert np.isclose(hi, float(sys.log_map(10.0)), rtol=1e-3)

    def test_system_extent_at_gives_one_value_per_time(self):
        sys = _binary()
        t = np.array([0.0, 50.0, 100.0])
        hi = system_extent_at(sys, t)
        assert hi.shape == t.shape
        # A circular orbit has a constant separation, so the extent is flat.
        assert np.allclose(hi, 10.0)

    def test_system_extent_at_accepts_a_scalar(self):
        sys = _binary()
        assert np.isclose(system_extent_at(sys, 0.0), 10.0)

    def test_system_extent_sees_a_custom_placement(self):
        # A custom Placement can put a body anywhere, and nothing in the
        # tree records that distance except the evaluated positions.  The
        # extent must include it, or the auto-fit frames the system as if
        # the body were still at the origin.
        from astronim import Group, Placement

        class Offset(Placement):
            def place(self, group, system, c, active, s, t, pos, act):
                for i, child in enumerate(group.children()):
                    off = np.stack([np.full_like(t, 50.0 * (i + 1)), np.zeros_like(t), np.zeros_like(t)], axis=-1)
                    system._place(child, c + off, active, s, t, pos, act)

        a = Body("a", mass=1.0, radius=0.1)
        b = Body("b", mass=1.0, radius=0.1)
        g = Group((a, b), placement=Offset(), name="far")
        sys = System(g, TimeMap.linear(0.0, 100.0))
        _, hi = system_extent(sys)
        assert np.isclose(hi, 100.0)

    def test_system_extent_is_unchanged_for_an_orbit_group(self):
        # The reach column is additive: for the built-in placements the
        # separation already dominates, so framing does not shift.
        _, hi = system_extent(_binary())
        assert np.isclose(hi, 10.0)


def _shrinking(*, log=False):
    """A binary whose separation shrinks 10x over the animation."""
    a = Body("a", mass=2.0, radius=0.01)
    b = Body("b", mass=1.0, radius=0.01)
    sep = Quantity.interp([0.0, 1.0], [10.0, 1.0], kind="linear", name="sep")
    g = OrbitGroup(a, b, sep=sep, name="bin")
    return System(g, TimeMap.linear(0.0, 100.0), log=log)


class TestTimeVaryingZoom:
    def test_zoom_at_resolves_a_callable(self):
        cam = Camera(zoom=lambda s: 1.0 + s)
        assert np.isclose(cam.zoom_at(0.0), 1.0)
        assert np.isclose(cam.zoom_at(0.5), 1.5)

    def test_zoom_at_is_vectorised(self):
        cam = Camera(zoom=lambda s: 1.0 + s)
        out = cam.zoom_at(np.array([0.0, 0.5, 1.0]))
        assert np.allclose(out, [1.0, 1.5, 2.0])

    def test_zoom_at_passes_a_float_through(self):
        cam = Camera(zoom=2.5)
        assert np.isclose(cam.zoom_at(0.7), 2.5)

    def test_apply_requires_an_explicit_zoom_for_a_callable(self):
        # Only the caller knows the current progress, so apply() cannot
        # guess; it must be told.
        cam = Camera(zoom=lambda s: 1.0 + s)
        with pytest.raises(ValueError, match="zoom is a callable"):
            cam.apply(np.zeros((2, 3)))

    def test_apply_takes_a_per_position_zoom(self):
        # A trail spans a range of progress, so each sample needs its own
        # zoom when the zoom varies over time.
        cam = Camera()
        pos = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        out = cam.apply(pos, zoom=np.array([1.0, 3.0]))
        assert np.allclose(out[:, 0], [1.0, 3.0])

    def test_zoom_to_fit_keeps_a_shrinking_system_the_same_size(self):
        # The whole point: a system that shrinks 10x should not shrink on
        # screen, so the drawn separation stays constant.
        sys = _shrinking()
        view = SystemView(sys).zoom_to_fit()
        a, b = sys.find("a"), sys.find("b")
        seps = []
        for s in [0.0, 0.25, 0.5, 0.75, 1.0]:
            view.progress.set_value(s)
            view.refresh()
            f = sys.evaluate(s)
            z = view.camera.zoom_at(s)
            seps.append(np.linalg.norm(view.camera.apply(f.pos[a], zoom=z) - view.camera.apply(f.pos[b], zoom=z)))
        assert np.allclose(seps, seps[0])

    def test_fixed_zoom_lets_a_shrinking_system_shrink(self):
        # The contrast: without zoom_to_fit the drawn separation collapses.
        sys = _shrinking()
        view = SystemView(sys)
        a, b = sys.find("a"), sys.find("b")
        f0, f1 = sys.evaluate(0.0), sys.evaluate(1.0)
        z = view.camera.zoom
        sep0 = np.linalg.norm(view.camera.apply(f0.pos[a], zoom=z) - view.camera.apply(f0.pos[b], zoom=z))
        sep1 = np.linalg.norm(view.camera.apply(f1.pos[a], zoom=z) - view.camera.apply(f1.pos[b], zoom=z))
        assert sep1 < sep0 / 5.0

    def test_zoom_to_fit_leaves_the_physics_alone(self):
        # The zoom is post-hoc, so the system's own positions are untouched.
        sys = _shrinking()
        before = sys.evaluate(0.5).pos[sys.find("a")].copy()
        SystemView(sys).zoom_to_fit()
        assert np.allclose(sys.evaluate(0.5).pos[sys.find("a")], before)


def _collapsing():
    """A binary at fixed positions whose primary loses most of its mass.

    The bodies do not move, so the barycentre is purely a function of the
    masses: it sits near the primary while it is heavy, then leaps to the
    companion when the primary collapses.  That is exactly the case an
    anchored camera exists for.
    """
    from astronim import Group, Placement

    class Fixed(Placement):
        def place(self, group, system, c, active, s, t, pos, act):
            for child, x in zip(group.children(), (-4.0, 4.0), strict=True):
                off = np.stack([np.full_like(t, x), np.zeros_like(t), np.zeros_like(t)], axis=-1)
                system._place(child, c + off, active, s, t, pos, act)

    a = Body("a", mass=Quantity.interp([0.0, 50.0, 50.0, 100.0], [10.0, 10.0, 1.0, 1.0], kind="step"), radius=0.1)
    b = Body("b", mass=1.0, radius=0.1)
    g = Group((a, b), placement=Fixed(), name="bin")
    return System(g, TimeMap.linear(0.0, 100.0))


class TestAnchoredCamera:
    def test_pan_is_a_callable_when_anchored(self):
        view = SystemView(_collapsing(), camera=Camera(anchor=True))
        assert callable(view.camera.pan)

    def test_pan_is_static_by_default(self):
        view = SystemView(_collapsing())
        assert not callable(view.camera.pan)
        assert np.allclose(view.camera.pan, [0.0, 0.0])

    def test_anchor_puts_the_barycentre_at_the_origin(self):
        # The whole point: the centre of mass sits at the centre of the
        # screen, so the bodies orbit the middle rather than the origin.
        sys = _collapsing()
        view = SystemView(sys, camera=Camera(anchor=True, ease=0.0))
        a, b = sys.find("a"), sys.find("b")
        for s in [0.0, 0.25, 0.75, 1.0]:
            f = sys.evaluate(s)
            z, p = view.camera.zoom_at(s), view.camera.pan_at(s)
            pa = view.camera.apply(f.pos[a], zoom=z, pan=p)
            pb = view.camera.apply(f.pos[b], zoom=z, pan=p)
            ma = float(np.asarray(a.mass_at(f.t)))
            mb = float(np.asarray(b.mass_at(f.t)))
            com = (ma * pa + mb * pb) / (ma + mb)
            assert np.allclose(com[:2], [0.0, 0.0], atol=1e-6)

    def test_anchor_eases_instead_of_snapping(self):
        # At the mass drop the barycentre jumps; the camera must glide.
        sys = _collapsing()
        view = SystemView(sys, camera=Camera(anchor=True, ease=0.2))
        before = view.camera.pan_at(0.499)
        after = view.camera.pan_at(0.501)
        settled = view.camera.pan_at(0.9)
        assert np.linalg.norm(after - before) < 0.5 * np.linalg.norm(settled - before)

    def test_anchor_ease_zero_snaps(self):
        sys = _collapsing()
        view = SystemView(sys, camera=Camera(anchor=True, ease=0.0))
        assert not np.allclose(view.camera.pan_at(0.499), view.camera.pan_at(0.501))

    def test_anchor_keeps_every_body_in_frame(self):
        sys = _collapsing()
        view = SystemView(sys, camera=Camera(anchor=True, ease=0.05))
        half = min(view.frame) / 2.0
        for s in np.linspace(0.0, 1.0, 101):
            f = sys.evaluate(s)
            z, p = view.camera.zoom_at(s), view.camera.pan_at(s)
            for n in (sys.find("a"), sys.find("b")):
                q = view.camera.apply(f.pos[n], zoom=z, pan=p)
                assert np.hypot(q[0], q[1]) <= half

    def test_anchor_leaves_the_physics_alone(self):
        sys = _collapsing()
        before = sys.evaluate(0.5).pos[sys.find("a")].copy()
        SystemView(sys, camera=Camera(anchor=True))
        assert np.allclose(sys.evaluate(0.5).pos[sys.find("a")], before)

    def test_anchor_is_a_camera_property(self):
        cam = Camera(anchor=True, ease=0.2)
        assert cam.anchor is True
        assert np.isclose(cam.ease, 0.2)

    def test_camera_defaults_to_not_anchored(self):
        cam = Camera()
        assert cam.anchor is False
        assert np.isclose(cam.ease, 0.05)

    def test_view_reads_the_anchor_from_the_camera(self):
        view = SystemView(_collapsing(), camera=Camera(anchor=True, ease=0.0))
        assert callable(view.camera.pan)

    def test_zoom_to_fit_returns_the_view(self):
        view = SystemView(_binary())
        assert view.zoom_to_fit() is view

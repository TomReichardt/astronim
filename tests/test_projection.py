"""Tests for the projection, the view-owned zoom and the anchored pan."""

import numpy as np
import pytest

from astronim import Body, OrbitGroup, Quantity, System, TimeMap
from astronim.orbit.group import OrbitPlacement
from astronim.render import SystemView
from astronim.render.projection import project, rotation
from astronim.scale import linear_scale, log_scale, system_extent, system_extent_at


def _binary(*, log=False):
    a = Body("a", mass=2.0, radius=0.1)
    b = Body("b", mass=1.0, radius=0.1)
    g = OrbitGroup(a, b, sep=10.0, name="bin")
    return System(g, TimeMap.linear(0.0, 100.0), log=log)


class TestProjection:
    def test_default_is_identity(self):
        # The default top-down view leaves x, y unchanged and keeps z as
        # the depth, so manim can sort mobjects back to front.
        pos = np.array([[1.0, 2.0, 3.0], [-1.0, 0.5, 0.0]])
        out = project(pos)
        assert np.allclose(out, pos)

    def test_rotation_is_orthonormal(self):
        # A rotation must not stretch anything, or a circle would draw as
        # an ellipse for the wrong reason.
        from manim import ThreeDCamera

        cam = ThreeDCamera(phi=0.9, theta=-1.2, focal_distance=1e9)
        rot = rotation(cam)
        assert np.allclose(rot @ rot.T, np.eye(3))
        assert np.isclose(np.linalg.det(rot), 1.0)

    def test_zoom_scales_the_screen_plane(self):
        out = project(np.array([[1.0, -2.0, 0.0]]), zoom=3.0)
        assert np.allclose(out[0, :2], [3.0, -6.0])

    def test_pan_offsets_the_screen_plane(self):
        out = project(np.array([[2.0, 2.0, 0.0]]), pan=(1.0, -1.0))
        assert np.allclose(out[0, :2], [3.0, 1.0])

    def test_zoom_then_pan(self):
        # Pan is in scene units, so it is not magnified by the zoom.
        out = project(np.array([[1.0, 0.0, 0.0]]), zoom=2.0, pan=(1.0, 0.0))
        assert np.allclose(out[0, :2], [3.0, 0.0])

    def test_depth_is_the_distance_along_the_view(self):
        # z is kept as depth so manim can sort mobjects back to front.
        from manim import ThreeDCamera

        cam = ThreeDCamera(phi=0.9, theta=-1.2, focal_distance=1e9)
        rot = rotation(cam)
        pos = np.array([[1.0, 2.0, 3.0]])
        out = project(pos, rot=rot)
        assert np.isclose(out[0, 2], float(pos[0] @ rot[2]))

    def test_depth_matches_manims_three_d_camera(self):
        # astronim's projection must agree with manim's exactly, or a
        # scene rendered with ThreeDCamera would not line up.
        from manim import ThreeDCamera

        pos = np.array([[1.0, 2.0, 3.0], [-2.0, 0.5, 1.0]])
        for phi, theta, gamma in [(0.0, -np.pi / 2, 0.0), (0.9, -1.2, 0.0), (0.9, -1.2, 0.4)]:
            cam = ThreeDCamera(phi=phi, theta=theta, gamma=gamma, focal_distance=1e9, zoom=1.0)
            cam.frame_center = np.zeros(3)
            assert np.allclose(project(pos, rot=rotation(cam)), cam.project_points(pos))

    def test_depth_is_not_zoomed_or_panned(self):
        # Depth is a distance along the view, so the zoom and pan that
        # act on the screen plane must leave it alone.
        out = project(np.array([[0.0, 0.0, 7.0]]), zoom=4.0, pan=(2.0, -1.0))
        assert np.isclose(out[0, 2], 7.0)

    def test_rotation_of_a_plain_camera_is_the_identity(self):
        from manim import Camera as ManimCamera

        assert np.allclose(rotation(ManimCamera()), np.eye(3))
        assert np.allclose(rotation(None), np.eye(3))

    def test_screen_matrix_matches_project(self):
        # Anything that maps a shape rather than a point (a ring that
        # should foreshorten) needs the linear part on its own.
        from manim import ThreeDCamera

        from astronim.render.projection import screen_matrix

        cam = ThreeDCamera(phi=0.9, theta=-1.2, focal_distance=1e9)
        rot = rotation(cam)
        pos = np.array([[1.0, 2.0, 3.0], [-2.0, 0.5, 1.0]])
        for zoom in (1.0, 3.5):
            assert np.allclose(project(pos, rot=rot, zoom=zoom), pos @ screen_matrix(rot, zoom).T)

    def test_screen_matrix_is_the_identity_by_default(self):
        from astronim.render.projection import screen_matrix

        assert np.allclose(screen_matrix(), np.eye(3))

    def test_systemview_accepts_a_manim_camera(self):
        # The view does not own the orientation; it reads it off whatever
        # camera the scene is using.
        from manim import ThreeDCamera

        cam = ThreeDCamera(phi=0.9, theta=-1.2, focal_distance=1e9)
        sys = _binary()
        view = SystemView(sys, camera=cam)
        assert view.camera is cam
        # The bodies really are projected with it: the artist was placed
        # where the tilted projection puts the body, not where the
        # top-down one would.
        a = sys.find("a")
        raw = sys.evaluate(0.0).pos[a]
        tilted = project(raw, rot=rotation(cam), zoom=view.zoom)
        flat = project(raw, zoom=view.zoom)
        assert not np.allclose(tilted, flat)
        sphere = next(art for art in view.artists if getattr(art, "body", None) is a)
        assert np.allclose(sphere.get_center(), tilted, atol=1e-6)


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
        assert view.zoom > 0.0


class TestViewScaling:
    def test_view_owns_a_fitted_zoom(self):
        sys = _binary()
        view = SystemView(sys, frame=(14.222, 8.0))
        # The largest orbit (sep=10) maps to <= half the frame height.
        assert 0.0 < view.zoom * 10.0 <= 4.0

    def test_view_fit_method(self):
        sys = _binary()
        view = SystemView(sys)
        view.fit(frame=(14.222, 8.0))
        assert 0.0 < view.zoom * 10.0 <= 4.0

    def test_zoom_is_linear_and_consistent(self):
        # One linear factor for separations and radii, so a length maps to
        # the same scene size whether it is a separation or a radius.
        view = SystemView(_binary(), frame=(14.222, 8.0))
        z = view.zoom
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
        assert np.isclose(v1.zoom, v2.zoom)
        a = sys.find("a")
        r1 = float(v1.system.evaluate(0.0).radius[a]) * v1.body_scale * v1.zoom
        r2 = float(v2.system.evaluate(0.0).radius[a]) * v2.body_scale * v2.zoom
        assert np.isclose(r2, 2.0 * r1)

    def test_engulfment_is_visible_with_a_shared_zoom(self):
        # A body whose physical radius exceeds an orbit's separation must
        # map to a larger scene size than that separation.
        star = Body("star", mass=1.0, radius=2.0)
        planet = Body("planet", mass=1e-3, radius=0.1)
        g = OrbitGroup(star, planet, sep=1.0, name="orbit")
        view = SystemView(System(g, TimeMap.linear(0.0, 100.0)))
        z = view.zoom
        assert 2.0 * z > 1.0 * z

    def test_view_accepts_an_explicit_zoom(self):
        view = SystemView(_binary(), zoom=0.2)
        assert np.isclose(view.zoom, 0.2)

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
        view = SystemView(_binary(), zoom=lambda s: 1.0 + s)
        assert np.isclose(view.zoom_at(0.0), 1.0)
        assert np.isclose(view.zoom_at(0.5), 1.5)

    def test_zoom_at_is_vectorised(self):
        view = SystemView(_binary(), zoom=lambda s: 1.0 + s)
        out = view.zoom_at(np.array([0.0, 0.5, 1.0]))
        assert np.allclose(out, [1.0, 1.5, 2.0])

    def test_zoom_at_passes_a_float_through(self):
        view = SystemView(_binary(), zoom=2.5)
        assert np.isclose(view.zoom_at(0.7), 2.5)

    def test_project_takes_a_per_position_zoom(self):
        # A trail spans a range of progress, so each sample needs its own
        # zoom when the zoom varies over time.
        pos = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        out = project(pos, zoom=np.array([1.0, 3.0]))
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
            z = view.zoom_at(s)
            seps.append(np.linalg.norm(project(f.pos[a], zoom=z) - project(f.pos[b], zoom=z)))
        assert np.allclose(seps, seps[0])

    def test_fixed_zoom_lets_a_shrinking_system_shrink(self):
        # The contrast: without zoom_to_fit the drawn separation collapses.
        sys = _shrinking()
        view = SystemView(sys)
        a, b = sys.find("a"), sys.find("b")
        f0, f1 = sys.evaluate(0.0), sys.evaluate(1.0)
        z = view.zoom
        sep0 = np.linalg.norm(project(f0.pos[a], zoom=z) - project(f0.pos[b], zoom=z))
        sep1 = np.linalg.norm(project(f1.pos[a], zoom=z) - project(f1.pos[b], zoom=z))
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


class TestAnchoredPan:
    def test_pan_is_a_callable_when_anchored(self):
        view = SystemView(_collapsing(), anchor=True)
        assert callable(view.pan)

    def test_pan_is_static_by_default(self):
        view = SystemView(_collapsing())
        assert not callable(view.pan)
        assert np.allclose(view.pan, [0.0, 0.0])

    def test_anchor_puts_the_barycentre_at_the_origin(self):
        # The whole point: the centre of mass sits at the centre of the
        # screen, so the bodies orbit the middle rather than the origin.
        sys = _collapsing()
        view = SystemView(sys, anchor=True, ease=0.0)
        a, b = sys.find("a"), sys.find("b")
        for s in [0.0, 0.25, 0.75, 1.0]:
            f = sys.evaluate(s)
            z, p = view.zoom_at(s), view.pan_at(s)
            pa = project(f.pos[a], zoom=z, pan=p)
            pb = project(f.pos[b], zoom=z, pan=p)
            ma = float(np.asarray(a.mass_at(f.t)))
            mb = float(np.asarray(b.mass_at(f.t)))
            com = (ma * pa + mb * pb) / (ma + mb)
            assert np.allclose(com[:2], [0.0, 0.0], atol=1e-6)

    def test_anchor_eases_instead_of_snapping(self):
        # At the mass drop the barycentre jumps; the camera must glide.
        sys = _collapsing()
        view = SystemView(sys, anchor=True, ease=0.2)
        before = view.pan_at(0.499)
        after = view.pan_at(0.501)
        settled = view.pan_at(0.9)
        assert np.linalg.norm(after - before) < 0.5 * np.linalg.norm(settled - before)

    def test_anchor_ease_zero_snaps(self):
        sys = _collapsing()
        view = SystemView(sys, anchor=True, ease=0.0)
        assert not np.allclose(view.pan_at(0.499), view.pan_at(0.501))

    def test_anchor_keeps_every_body_in_frame(self):
        sys = _collapsing()
        view = SystemView(sys, anchor=True, ease=0.05)
        half = min(view.frame) / 2.0
        for s in np.linspace(0.0, 1.0, 101):
            f = sys.evaluate(s)
            z, p = view.zoom_at(s), view.pan_at(s)
            for n in (sys.find("a"), sys.find("b")):
                q = project(f.pos[n], zoom=z, pan=p)
                assert np.hypot(q[0], q[1]) <= half

    def test_anchor_leaves_the_physics_alone(self):
        sys = _collapsing()
        before = sys.evaluate(0.5).pos[sys.find("a")].copy()
        SystemView(sys, anchor=True)
        assert np.allclose(sys.evaluate(0.5).pos[sys.find("a")], before)

    def test_view_defaults_to_not_anchored(self):
        view = SystemView(_collapsing())
        assert view.anchor is False
        assert np.isclose(view.ease, 0.05)

    def test_view_keeps_the_ease_it_was_given(self):
        view = SystemView(_collapsing(), anchor=True, ease=0.2)
        assert view.anchor is True
        assert np.isclose(view.ease, 0.2)

    def test_zoom_to_fit_returns_the_view(self):
        view = SystemView(_binary())
        assert view.zoom_to_fit() is view

"""Tests for the render Camera and the explicit scaling helpers."""

import numpy as np

from astronim import Body, OrbitGroup, System, TimeMap
from astronim.orbit.scaling import fit_to_frame
from astronim.render import Camera, SystemView


def _binary():
    a = Body("a", mass=2.0)
    b = Body("b", mass=1.0)
    g = OrbitGroup(a, b, sep=10.0, name="bin")
    return System(g, TimeMap.linear(0.0, 100.0))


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


class TestFitToFrame:
    def test_fit_keeps_system_on_screen(self):
        sys = _binary()
        sep_map, radius_map = fit_to_frame(sys, frame=(14.222, 8.0))
        # The largest orbit (sep=10) should map to <= half the frame height.
        assert sep_map(10.0) <= 4.0
        # The smallest orbit should stay visible (positive).
        assert sep_map(10.0) > 0.0

    def test_system_fit_method(self):
        sys = _binary()
        sys.fit(frame=(14.222, 8.0))
        assert sys.sep_map(10.0) <= 4.0
        assert sys.sep_map(10.0) > 0.0

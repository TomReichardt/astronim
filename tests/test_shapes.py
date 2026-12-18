"""Tests for the pure 2D geometry in ``render/shapes.py``.

Everything here is arrays, so no manim is needed -- except
:func:`from_mobject`, which reads a mobject's outline once.
"""

import numpy as np
import pytest
from shapely import Polygon

from astronim.render.artists.roche import silhouette
from astronim.render.artists.stream import union_outline
from astronim.render.shapes import (
    ANCHORS,
    bezier_points,
    from_mobject,
    project,
    resample_n,
    ribbon_edges,
    smooth01,
)


def circle(n=200, r=1.0):
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.stack([r * np.cos(t), r * np.sin(t)], axis=-1)


def square(h=1.0):
    return np.array([[-h, -h], [h, -h], [h, h], [-h, h]], dtype=float)


def signed_area(poly):
    return 0.5 * np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1])


def _distance_to_polygon(points, poly):
    """Distance from each point to the nearest edge of ``poly``."""
    a = np.asarray(poly, dtype=float)
    ab = np.roll(a, -1, axis=0) - a
    ap = np.atleast_2d(points)[:, None, :] - a[None, :, :]
    t = np.clip((ap * ab[None]).sum(-1) / (ab * ab).sum(-1)[None], 0.0, 1.0)
    return np.linalg.norm(ap - t[..., None] * ab[None], axis=-1).min(axis=1)


def _max_turn(poly):
    """The largest turning angle per vertex of a closed polygon."""
    d = np.diff(np.vstack([poly, poly[:2]]), axis=0)
    return np.degrees(np.abs(np.diff(np.unwrap(np.arctan2(d[:, 1], d[:, 0]))))).max()


def _sample_bezier(points, per_curve=24):
    """Sample the cubics that ``bezier_points`` produced, as a closed polygon."""
    p = np.asarray(points, dtype=float).reshape(-1, 4, 2)
    t = np.linspace(0.0, 1.0, per_curve, endpoint=False)[None, :, None]
    b = (1 - t) ** 3 * p[:, :1] + 3 * (1 - t) ** 2 * t * p[:, 1:2] + 3 * (1 - t) * t**2 * p[:, 2:3] + t**3 * p[:, 3:4]
    return b.reshape(-1, 2)


def _max_turn_at_neck(poly, n=2000):
    """The largest turning angle per vertex within a window around the neck.

    The outline is resampled first: shapely spaces its vertices unevenly, so a
    raw turning angle measures the spacing as much as the curvature.
    """
    p = resample_n(poly, n)
    d = np.diff(np.vstack([p, p[:2]]), axis=0)
    turn = np.degrees(np.abs(np.diff(np.unwrap(np.arctan2(d[:, 1], d[:, 0])))))
    mid = 0.5 * (p + np.roll(p, -1, axis=0))
    neck = (np.abs(mid[:, 0] - 0.98) < 0.30) & (np.abs(mid[:, 1]) < 0.30)
    return turn[neck].max()


def inside_polygon(points, poly):
    """Ray-casting point-in-polygon, for outlines that are not convex."""
    pts = np.atleast_2d(np.asarray(points, dtype=float))
    a = np.asarray(poly, dtype=float)
    b = np.roll(a, -1, axis=0)
    out = np.zeros(len(pts), dtype=bool)
    for n, p in enumerate(pts):
        hit = False
        for (x0, y0), (x1, y1) in zip(a, b, strict=True):
            if (y0 > p[1]) != (y1 > p[1]):
                x = x0 + (p[1] - y0) * (x1 - x0) / (y1 - y0)
                if p[0] < x:
                    hit = not hit
        out[n] = hit
    return out


class TestProject:
    def test_it_drops_the_axis_the_axes_do_not_span(self):
        pts = np.array([[1.0, 2.0, 3.0], [-1.0, 0.5, 9.0]])
        out = project(pts, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
        assert np.allclose(out, [[1.0, 2.0], [-1.0, 0.5]])

    def test_it_accepts_a_single_point(self):
        out = project(np.array([1.0, 2.0, 3.0]), [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
        assert out.shape == (1, 2)

    def test_it_uses_the_axes_it_is_given(self):
        # Looking down +z, the screen axes are x and y; looking down +x they are
        # y and z.  The projection must follow the axes, not assume a plane.
        pts = np.array([[1.0, 2.0, 3.0]])
        out = project(pts, [0.0, 1.0, 0.0], [0.0, 0.0, 1.0])
        assert np.allclose(out, [[2.0, 3.0]])


class TestResampleN:
    def test_it_returns_exactly_n_points(self):
        for n in (8, 110, 200):
            assert len(resample_n(circle(), n)) == n

    def test_a_circle_resamples_to_equal_spacing(self):
        out = resample_n(circle(), 110)
        d = np.linalg.norm(np.diff(np.vstack([out, out[:1]]), axis=0), axis=1)
        assert np.allclose(d, d.mean(), rtol=0.02)

    def test_a_circle_stays_circular(self):
        # Resampling interpolates along chords, which cut very slightly inside
        # the true arc; the error is a few parts in 1e4.
        out = resample_n(circle(r=2.0), 110)
        assert np.allclose(np.linalg.norm(out, axis=1), 2.0, rtol=1e-3)

    def test_it_does_not_repeat_the_first_point(self):
        out = resample_n(circle(), 110)
        assert not np.allclose(out[0], out[-1])

    def test_it_matches_shapelys_arc_length_interpolation(self):
        # The numpy version replaced shapely's line_interpolate_point for speed.
        # It must be the same curve, not merely a similar one: the two agree to
        # 2e-16, so any drift here means the interpolation changed.
        from shapely import get_coordinates, line_interpolate_point
        from shapely.geometry import LinearRing

        poly = circle(r=1.7)
        ring = LinearRing(np.vstack([poly, poly[:1]]))
        expected = get_coordinates(line_interpolate_point(ring, np.linspace(0.0, ring.length, 110, endpoint=False)))
        assert np.allclose(resample_n(poly, 110), expected, atol=1e-12)

    def test_it_puts_a_point_on_every_vertex_it_can(self):
        # A square resampled to 4 points must land on the corners, not halfway
        # along the edges -- that is what "evenly spaced by arc length" means
        # when the count divides the vertex count.
        out = resample_n(square(), 4)
        corners = square()
        assert all(np.isclose(np.linalg.norm(corners - p, axis=1).min(), 0.0, atol=1e-12) for p in out)


class TestSilhouette:
    def test_it_is_counter_clockwise(self):
        assert signed_area(silhouette(circle())) > 0.0

    def test_it_is_counter_clockwise_for_a_square_given_clockwise(self):
        assert signed_area(silhouette(square()[::-1])) > 0.0

    def test_it_contains_every_input_point(self):
        # Resampling walks chords, which cut inside the true hull by the
        # sagitta r*theta^2/8: 2.7e-5 for 110 points on a unit circle.
        pts = circle()
        hull = silhouette(pts)
        d = np.roll(hull, -1, axis=0) - hull
        margin = d[None, :, 0] * (pts[:, None, 1] - hull[None, :, 1]) - d[None, :, 1] * (
            pts[:, None, 0] - hull[None, :, 0]
        )
        assert margin.min() > -1e-4

    def test_it_has_equal_spacing(self):
        hull = silhouette(circle())
        d = np.linalg.norm(np.diff(np.vstack([hull, hull[:1]]), axis=0), axis=1)
        assert np.allclose(d, d.mean(), rtol=0.02)


class TestBezierPoints:
    def test_it_returns_four_points_per_anchor(self):
        for n in (8, 110, 200):
            assert len(bezier_points(circle(n=n))) == 4 * n

    def test_each_curve_starts_and_ends_on_an_anchor(self):
        # The curve must pass through every anchor, so the first and last
        # control points of each cubic are the anchors themselves.
        poly = circle(n=12)
        p = bezier_points(poly).reshape(-1, 4, 2)
        assert np.allclose(p[:, 0], poly)
        assert np.allclose(p[:, 3], np.roll(poly, -1, axis=0))

    def test_the_curve_stays_close_to_the_anchors(self):
        # Catmull-Rom overshoots slightly between anchors; on a circle of
        # radius 1 the error is a few parts in 1e4.
        poly = circle(n=110)
        curve = _sample_bezier(bezier_points(poly))
        assert np.allclose(np.linalg.norm(curve, axis=1), 1.0, rtol=5e-3)

    def test_it_is_smoother_than_the_same_anchors_as_corners(self):
        # This is the point of the step: 110 anchors as corners turn 3.4 deg
        # per vertex, which shows as facets; as cubics they turn 0.15 deg.
        poly = circle(n=110)
        assert _max_turn(_sample_bezier(bezier_points(poly))) < 0.5 * _max_turn(poly)

    def test_it_closes(self):
        # The last curve must end where the first began, or the outline has a
        # gap at the seam.
        p = bezier_points(circle(n=20)).reshape(-1, 4, 2)
        assert np.allclose(p[-1, 3], p[0, 0])


class TestRibbonEdges:
    def test_the_edges_are_symmetric_about_the_centre(self):
        c = np.stack([np.linspace(0.0, 1.0, 50), np.zeros(50)], axis=-1)
        w = np.full(50, 0.1)
        left, right = ribbon_edges(c, w)
        assert np.allclose(left + right, 2.0 * c)

    def test_the_edges_are_perpendicular_to_the_path(self):
        c = np.stack([np.linspace(0.0, 1.0, 50), np.zeros(50)], axis=-1)
        left, right = ribbon_edges(c, np.full(50, 0.1))
        # A horizontal path has vertical offsets.
        assert np.allclose(left[:, 0], c[:, 0])
        assert np.allclose(np.abs(left[:, 1]), 0.1)


class TestUnionOutline:
    def _setup(self):
        hull = silhouette(circle(r=1.0))
        # A ribbon leaving the circle to the right.
        c = np.stack([np.linspace(0.0, 2.0, 80), np.zeros(80)], axis=-1)
        w = np.linspace(0.2, 0.05, 80)
        left, right = ribbon_edges(c, w)
        return hull, np.vstack([left, right[::-1]]), w[-1]

    def test_it_returns_a_closed_outline(self):
        hull, ribbon, _ = self._setup()
        out = union_outline(hull, ribbon, 0.14)
        assert out.ndim == 2 and out.shape[1] == 2
        assert len(out) > 20

    def test_it_is_counter_clockwise(self):
        hull, ribbon, _ = self._setup()
        assert signed_area(union_outline(hull, ribbon, 0.14)) > 0.0

    def test_it_contains_the_interior_of_the_hull(self):
        # The outline is not convex (a star with a ribbon), so this needs a real
        # point-in-polygon test.  Sample strictly inside the hull: points on the
        # boundary are ambiguous for ray casting.
        hull, ribbon, _ = self._setup()
        out = union_outline(hull, ribbon, 0.14)
        assert np.all(inside_polygon(0.95 * hull, out))

    def test_it_contains_the_ribbon_end_cap(self):
        hull, ribbon, _ = self._setup()
        out = union_outline(hull, ribbon, 0.14)
        # Just inside the cap, not on its boundary.
        assert inside_polygon(ribbon[len(ribbon) // 4][None], out)[0]

    def test_rounding_only_moves_points_near_the_junctions(self):
        # The fillet must not distort the star's silhouette or the ribbon's
        # sides, so away from the neck the outline is the unrounded union.
        hull, ribbon, _ = self._setup()
        out = union_outline(hull, ribbon, 0.14)
        raw = union_outline(hull, ribbon, 1e-9)
        d = _distance_to_polygon(out, raw)
        far = np.linalg.norm(out - np.array([0.98, 0.0]), axis=1) > 0.5
        assert far.sum() > 100
        assert d[far].max() < 1e-3
        assert d[~far].max() > 1e-2

    def test_a_ribbon_inside_the_hull_is_absorbed(self):
        # A ribbon wholly inside the star is part of the same polygon, so it
        # simply disappears into it rather than becoming a second piece.
        hull = silhouette(circle(r=1.0))
        c = np.stack([np.linspace(-0.2, 0.2, 40), np.zeros(40)], axis=-1)
        left, right = ribbon_edges(c, np.full(40, 0.05))
        out = union_outline(hull, np.vstack([left, right[::-1]]), 0.14)
        assert np.allclose(np.linalg.norm(out, axis=1).max(), 1.0, atol=0.02)

    def test_it_raises_when_the_ribbon_does_not_touch_the_hull(self):
        # A star that does not fill its lobe stops short of L1, so the stream
        # starts outside it.  The union is then two pieces, and returning the
        # larger one would silently drop the ribbon.
        hull = silhouette(circle(r=1.0))
        c = np.stack([np.linspace(1.5, 3.0, 60), np.zeros(60)], axis=-1)
        left, right = ribbon_edges(c, np.full(60, 0.08))
        with pytest.raises(ValueError, match="does not touch the hull"):
            union_outline(hull, np.vstack([left, right[::-1]]), 0.14)

    def test_a_wider_fillet_is_smoother(self):
        # shapely splits a quarter circle into quad_segs chords, so the default
        # of 8 turns 11.25 degrees per vertex.  A wide fillet needs more.
        hull, ribbon, _ = self._setup()
        coarse = _max_turn_at_neck(union_outline(hull, ribbon, 0.30, quad_segs=8))
        fine = _max_turn_at_neck(union_outline(hull, ribbon, 0.30, quad_segs=32))
        assert fine < 0.5 * coarse

    def test_the_closing_does_not_cut_into_the_star(self):
        # The closing is a dilate-then-erode, and shapely re-approximates the
        # whole boundary at ``quad_segs`` chords per quarter circle, capping the
        # output at about 500 vertices.  The star's arc is most of that
        # boundary, so a coarse ``quad_segs`` leaves it with too few vertices
        # and the erode step cuts inside it.
        #
        # Measured on this case: 2.24e-3 of the star's area at quad_segs=16,
        # 5.32e-4 at 64.  The budget is 1e-3, not the 1e-4 the closing alone
        # would allow, because the floor is ``HULL_POINTS``: the star is
        # resampled to 100 points before the union, which loses 6.6e-4 of a
        # circle on its own.
        R = 0.15
        star = circle(n=2000, r=R)
        # A ribbon crossing the star's edge and running well past it.
        xs = np.linspace(0.5 * R, 4.0 * R, 60)
        half = np.full(len(xs), 0.25 * R)
        ribbon = np.concatenate(
            [
                np.stack([xs, half], axis=-1),
                np.stack([xs[::-1], -half[::-1]], axis=-1),
                np.stack([xs[:1], half[:1]], axis=-1),
            ]
        )
        star_poly = Polygon(star).buffer(0)
        # No ``quad_segs``: this test is about the default.
        out = union_outline(star, ribbon, 3.6 * R)
        lost = star_poly.difference(Polygon(out).buffer(0)).area / star_poly.area
        assert lost < 1e-3


class TestSmooth01:
    def test_it_is_clamped(self):
        assert smooth01(-1.0) == 0.0
        assert smooth01(2.0) == 1.0

    def test_it_is_symmetric_about_the_midpoint(self):
        assert np.isclose(smooth01(0.5), 0.5)
        assert np.isclose(smooth01(0.25) + smooth01(0.75), 1.0)

    def test_it_is_monotone(self):
        x = np.linspace(0.0, 1.0, 50)
        assert np.all(np.diff(smooth01(x)) >= 0.0)


class TestFromMobject:
    """Any manim mobject can be a star's shape, with no new artist."""

    def test_a_circle_agrees_with_the_default_disc(self):
        # ``disc`` is the shape every star gets by default, so a Circle must
        # draw the same outline or swapping one for the other would jump.
        from manim import Circle

        from astronim.render.artists.star import disc

        out = from_mobject(Circle())(None, None, None, 1.0)
        assert np.abs(out - disc(None, None, None, 1.0)).max() < 0.01

    def test_a_square_stays_inside_its_bounding_box(self):
        # The outline is scaled so its furthest point is at the radius, so a
        # square's corners sit on the circle and its edges inside it.
        from manim import Square

        out = from_mobject(Square())(None, None, None, 1.0)
        assert np.abs(out).max() <= 1.0 + 1e-9
        assert np.isclose(np.linalg.norm(out, axis=1).max(), 1.0)

    def test_it_has_the_shared_anchor_count_and_scales_linearly(self):
        from manim import RegularPolygon

        shape = from_mobject(RegularPolygon(5))
        one = shape(None, None, None, 1.0)
        assert one.shape == (ANCHORS, 2)
        assert np.allclose(shape(None, None, None, 3.0), 3.0 * one)

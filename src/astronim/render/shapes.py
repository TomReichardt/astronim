"""Pure 2D geometry for the billboard artists.

Everything here works on plain arrays in the polygon's own units.  The artist
projects 3D points to the screen with :func:`project`, takes the silhouette with
:func:`silhouette`, and joins a ribbon to it with :func:`union_outline`.
:func:`from_mobject` is the one exception: it reads a manim mobject's outline
once, so any mobject can be a star's shape.
"""

import numpy as np
from scipy.spatial import ConvexHull
from shapely import Polygon, unary_union
from shapely.geometry.polygon import orient

__all__ = [
    "ANCHORS",
    "HULL_POINTS",
    "RIBBON_POINTS",
    "project",
    "resample_n",
    "silhouette",
    "unit_circle",
    "bezier_points",
    "from_mobject",
    "ribbon_edges",
    "union_outline",
    "smooth01",
]

#: Anchors in a drawn outline.  Outlines are cubic Béziers through these, so the
#: count is set by how far the spline may round a sharp feature: the L1 cusp of
#: a full Roche lobe.  Measured as the worst miss of the drawn curve from the
#: true tip, over 1500 random views and 60 mass ratios in ``[0.1, 10]``, as a
#: fraction of the L1 distance: 100 anchors miss by 1.15%, 110 by 1.07%, 115 by
#: 1.02%, 120 by 0.98%, 150 by 0.79%, 300 by 0.35%.  The budget is 1%, so 120 is
#: the first count with margin.  A single face-on view is much kinder -- it
#: misses by 0.16% at 200 -- which is why the count is set from the worst case.
#:
#: The union of a star and a ribbon needs more, because the star is only a small
#: part of the outline's perimeter: at 10% fill the star is 11% of it, so 120
#: anchors give its arc about 8 points and cut its corners.  Measured on that
#: case, the drawn shell misses 1.06e-3 of the star at 120 and 2.73e-4 at 240
#: (``quad_segs=64``).  At 120 the miss is 1.20e-3 with ``quad_segs=16``, so the
#: two knobs are not separable there and the containment test cannot tell them
#: apart; at 240 they are (1.20e-3 against 2.73e-4).  240 costs nothing
#: measurable -- the stream's own update is 4.34 ms/frame at 120 and 4.45 at 240,
#: and a whole frame of ``mass_transfer`` is 48 ms at both.
ANCHORS = 120

#: Points per input to :func:`union_outline`.  The union is resampled to
#: ``ANCHORS`` afterwards, so its inputs only need enough points to place the
#: neck: the star's outline is smooth and 100 points resolve it, and each ribbon
#: edge is a gentle curve that 60 samples follow.  Coarse inputs are what make
#: the union cheap -- shapely's cost is in the vertex count, not the area.
HULL_POINTS = 100
RIBBON_POINTS = 60


def project(points3d, right, up):
    """Project 3D points onto the screen axes ``right`` and ``up``.

    ``right`` and ``up`` are plain unit vectors supplied by the artist from the
    camera, so this module never needs to know about manim.
    """
    p = np.atleast_2d(np.asarray(points3d, dtype=float))
    return np.stack([p @ np.asarray(right, dtype=float), p @ np.asarray(up, dtype=float)], axis=-1)


def resample_n(poly, n):
    """Resample a closed polygon to exactly ``n`` points, evenly spaced by arc length.

    Linear interpolation along the chords, which is what shapely's
    ``line_interpolate_point`` does too -- to 2e-16 -- but 13x faster, and the
    stream resamples several shells a frame.
    """
    p = np.vstack([poly, poly[:1]])
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    t = np.linspace(0.0, s[-1], int(n), endpoint=False)
    return np.stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], axis=-1)


def silhouette(points2d, n=ANCHORS):
    """The convex hull of ``points2d``, resampled to ``n`` points counter-clockwise."""
    pts = np.asarray(points2d, dtype=float)
    return resample_n(pts[ConvexHull(pts).vertices], n)


def unit_circle(n=ANCHORS):
    """``n`` points evenly spaced around the unit circle, counter-clockwise."""
    t = np.linspace(0.0, 2.0 * np.pi, int(n), endpoint=False)
    return np.stack([np.cos(t), np.sin(t)], axis=-1)


def from_mobject(mobject, n=ANCHORS):
    """A shape function drawing ``mobject``'s outline, centred and scaled to the radius.

    Any manim mobject works, so a star can be a square or a pentagon without a
    new artist.  The outline is sampled once, here, and only scaled per frame.
    """
    t = np.linspace(0.0, 1.0, int(n), endpoint=False)
    pts = np.array([mobject.point_from_proportion(float(u))[:2] for u in t])
    pts -= pts.mean(axis=0)
    pts /= np.linalg.norm(pts, axis=1).max()

    def shape(frame, right, up, radius):
        return radius * pts

    return shape


def bezier_points(poly):
    """A closed polygon of ``n`` anchors as the ``4n`` points manim's ``set_points`` wants.

    Each anchor becomes the end of one cubic, with Catmull-Rom control points
    taken from its neighbours, so the curve passes through every anchor and the
    join is smooth.  Four points per curve, ``n`` curves, and the last ends where
    the first began, so the outline closes.

    The neighbours come from one padded copy rather than three ``np.roll`` calls,
    which is 2.5 times faster and is the hot path of every frame.
    """
    p = np.asarray(poly, dtype=float)
    q = np.concatenate([p[-2:], p, p[:2]])
    prev, nxt, after = q[1:-3], q[3:-1], q[4:]
    return np.stack([p, p + (nxt - prev) / 6.0, nxt - (after - p) / 6.0, nxt], axis=1).reshape(-1, 2)


def ribbon_edges(centre, half_width):
    """The two offset curves of a band of ``half_width`` around ``centre``."""
    c = np.asarray(centre, dtype=float)
    tg = np.gradient(c, axis=0)
    tg /= np.linalg.norm(tg, axis=1, keepdims=True) + 1e-12
    n = np.stack([-tg[:, 1], tg[:, 0]], axis=-1)
    return c + n * half_width[:, None], c - n * half_width[:, None]


def union_outline(hull, ribbon, round_r, quad_segs=64):
    """One closed outline for the star and the ribbon, with the neck filleted.

    A closing (dilate, then erode) fills the concave notch where the ribbon meets
    the star, so the join reads as a neck rather than a paste.  ``round_r`` is in
    the polygon's own units.  A ribbon that self-intersects on a tight bend is
    repaired by ``buffer(0)``.

    Both inputs are resampled to :data:`HULL_POINTS` and :data:`RIBBON_POINTS`
    first.  The result is resampled to ``ANCHORS`` by the caller, so finer inputs
    would only cost time.

    ``quad_segs`` is how many chords shapely uses per quarter circle.  It does
    not set a sagitta: shapely's ``buffer`` re-approximates the whole boundary
    and caps the output at about 500 vertices, so ``quad_segs`` decides how many
    of those the star's arc gets.  The star is most of the boundary here, so a
    coarse value leaves its arc too few vertices and the erode step cuts inside
    it.  Measured on a star of radius 0.15 with a closing radius of 3.6 times
    that: 2.24e-3 of the star's area lost at 16, 5.32e-4 at 64.  The floor is
    not the closing but :data:`HULL_POINTS`, which loses 6.6e-4 on its own.

    Raises
    ------
    ValueError
        If the ribbon does not touch the hull, so there is no neck to round.
        The two would otherwise come back as a ``MultiPolygon`` and the ribbon
        would be silently dropped.
    """
    hull = resample_n(hull, HULL_POINTS)
    ribbon = resample_n(ribbon, RIBBON_POINTS)
    shape = unary_union([Polygon(hull), Polygon(ribbon).buffer(0)])
    if shape.geom_type != "Polygon":
        raise ValueError("the ribbon does not touch the hull, so there is no neck to round")
    shape = shape.buffer(round_r, quad_segs=quad_segs).buffer(-round_r, quad_segs=quad_segs)
    return np.asarray(orient(shape, 1.0).exterior.coords)[:-1]


def smooth01(x):
    """Smoothstep on ``[0, 1]``."""
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)

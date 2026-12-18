import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.spatial import ConvexHull

from ...roche import roche_curve, roche_lobe
from ..base import binary_frame, resolve, vec3
from ..shapes import ANCHORS, resample_n
from .star import disc

__all__ = ["roche_path", "roche_shape", "roche_widths"]

#: The orbit normal.  The lobe is built with the companion along ``+x`` and this
#: as ``+z``, then rotated onto the binary's own frame.
_Z = np.array([0.0, 0.0, 1.0])

#: Mouth half-width in separations.  Physically about 0.01 (the donor's scale
#: height); exaggerated to be visible.
H0 = 0.09
#: How much of a donor's overfill depth opens the nozzle.
K_OVERFILL = 1.0
#: Tip / mouth, so the ribbon tapers to a point at the accretor.
TIP_RATIO = 0.067
#: How far past ``L1`` the lead-in joins the ballistic path, in separations.
#: Joining at ``L1`` itself gives a straight shaft: the trajectory's curvature
#: is zero there and grows immediately after.
JOIN_DISTANCE = 0.05
#: Tangent magnitude of the lead-in, as a multiple of its chord.
LEAD_IN_SCALE = 1.0


def _blend_to_circle(outline, radius, w):
    """Blend a star-shaped outline towards a circle of ``radius`` by ``w``.

    Polar interpolation about the donor, which is the outline's origin: the lobe
    is star-shaped about it, so every ray meets the boundary once.  Runs after
    the projection, so it works under tilt.

    The radii are sampled at the outline's *own* angles, so ``w = 0`` returns
    the outline unchanged and the blend is continuous where it starts.
    """
    theta = np.mod(np.arctan2(outline[:, 1], outline[:, 0]), 2.0 * np.pi)
    r = np.hypot(outline[:, 0], outline[:, 1])
    order = np.argsort(theta)
    ang, r = theta[order], r[order]
    # Wrap one point either side, so the interpolation covers the whole circle.
    ang = np.concatenate([[ang[-1] - 2.0 * np.pi], ang, [ang[0] + 2.0 * np.pi]])
    r = np.concatenate([[r[-1]], r, [r[0]]])
    blended = (1.0 - w) * np.interp(theta, ang, r) + w * radius
    return np.stack([np.cos(theta), np.sin(theta)], axis=-1) * blended[:, None]


def _lobe_outline(frame, donor, companion, right, up, fill=None, radius=None):
    """``donor``'s lobe as ``(M, 2)`` offsets: the one projection both factories use."""
    e1, sep, q = binary_frame(frame, donor, companion)
    if sep < 1e-9:
        return None
    lobe = roche_lobe(q)
    f = max(float(resolve(fill, frame)), 0.0) if fill is not None else radius / (sep * lobe.r_full)
    if f <= 0.0:
        return None
    # All three components: dropping z would flatten the lobe under any tilt,
    # since the surface is not symmetric about the orbital plane.
    axes = np.stack([e1, np.cross(_Z, e1), _Z])
    flat = lobe.surface(min(f, 1.0) * lobe.r_full) @ axes @ np.stack([right, up], axis=1)
    outline = silhouette(flat, n=ANCHORS) * sep
    if f <= 1.0:
        return outline
    # A star bigger than its lobe keeps its own size instead of being clamped to
    # a lobe that shrinks with the separation.  The teardrop blends into a
    # circle as the radius reaches L1, where the star has swallowed the nozzle.
    reach = f * lobe.r_full
    w = np.clip((reach - lobe.r_full) / max(lobe.x2 - lobe.x1 - lobe.r_full, 1e-9), 0.0, 1.0)
    return _blend_to_circle(outline, reach * sep, w * w * (3.0 - 2.0 * w))


def _companion_is_there(frame, companion):
    """Whether ``companion`` is drawn and has mass, so the donor has a lobe.

    A companion that has gone -- a supernova, a ``Switch`` stage -- pulls on
    nothing.  There is then no L1 and no lobe, and the donor is a plain disc.
    The stream's path already returns ``None`` here; the shape must agree.
    """
    state = frame.get_node_state(companion)
    return bool(state.active) and float(frame.system.resolve(companion).mass_at(frame.now)) > 0.0


def roche_shape(donor, companion, fill=None):
    """A shape function ``(frame, right, up, radius) -> (M, 2)`` for ``donor``'s lobe.

    With no companion to pull on there is no lobe, and the donor is drawn as a
    plain disc of its own radius: a star must not keep pointing at a companion
    that is no longer there.

    Parameters
    ----------
    donor, companion : Node
        The two bodies; the lobe is the donor's.
    fill : float, Quantity, ValueTracker or callable, optional
        Fraction of the full lobe, resolved each frame. ``None`` uses the radius.

    Returns
    -------
    callable
        ``(frame, right, up, radius) -> (M, 2)`` offsets in scene units.
    """

    def shape(frame, right, up, radius):
        if not _companion_is_there(frame, companion):
            return disc(frame, right, up, radius)
        return _lobe_outline(frame, donor, companion, right, up, fill, radius)

    return shape


def _lead_in(centre, out_dir, point, in_dir, scale=1.0, n=40):
    """A cubic Hermite curve from ``centre`` to ``point``, as ``(n, 2)`` points.

    Leaves ``centre`` along ``out_dir`` and arrives at ``point`` along
    ``in_dir``, with tangent magnitudes ``scale`` times the chord.  Used to
    replace the straight stub the ballistic path starts with: matching the
    tangent at ``L1`` alone is not enough, because the path's curvature jumps
    from zero there and the shaft reads as straight.
    """
    chord = np.linalg.norm(point - centre)
    curve = CubicHermiteSpline([0.0, 1.0], [centre, point], [scale * chord * out_dir, scale * chord * in_dir])
    return curve(np.linspace(0.0, 1.0, n, endpoint=False))


def roche_path(donor, companion, n=200):
    """A ``frame -> (N, 3)`` path along the ballistic stream, in scene units.

    The shape comes from :func:`~astronim.roche.roche_curve`, scaled by the
    separation and rotated so the donor-to-accretor direction is the
    trajectory's ``+x`` axis.  The path ends at the first periapsis, or earlier
    if that periapsis is inside the accretor: a direct impact stops the stream
    on the accretor's surface instead of passing through it.

    The ballistic trajectory starts at ``L1``, so a lead-in from the donor's
    centre is prepended.  It joins the trajectory ``JOIN_DISTANCE`` past ``L1``
    rather than at ``L1`` itself: the trajectory's curvature is zero at ``L1``
    and grows immediately after, so a curve matched there is a straight shaft
    followed by a bend.

    Parameters
    ----------
    donor, companion : Node
        The two ends of the stream.
    n : int, optional
        Samples along the trajectory.

    Returns
    -------
    callable
        ``frame -> (N, 3)`` world points, or ``None`` when the two nodes
        coincide.
    """

    def path(frame):
        e1, sep, q = binary_frame(frame, donor, companion)
        if sep < 1e-9:
            return None
        p0 = vec3(frame.get_node_state(donor).pos)
        r0 = max(float(frame.get_node_state(donor).radius or 0.0), 0.02) / sep
        r2 = max(float(frame.get_node_state(companion).radius or 0.0), 0.02) / sep
        curve = roche_curve(q, r0, r2, n=n)
        # ``roche_curve`` shifts the donor to the origin, which puts the
        # accretor at ``x = 1``: the separation is the unit of length.
        reach = np.hypot(curve.pts[:, 0] - 1.0, curve.pts[:, 1])
        inside = np.flatnonzero(reach <= r2)
        pts = curve.pts[: inside[0] + 1] if inside.size else curve.pts
        if inside.size:
            # Land on the surface rather than on the nearest sample: solve
            # ``|a + t (b - a)| = r2`` for the crossing on the last segment.
            # Two terms, so the quadratic is shorter than the call that would
            # replace it.
            a, b = curve.pts[inside[0] - 1], curve.pts[inside[0]]
            u, v = a - np.array([1.0, 0.0]), b - a
            qa, qb, qc = v @ v, 2.0 * (u @ v), u @ u - r2**2
            t = (-qb - np.sqrt(max(qb**2 - 4.0 * qa * qc, 0.0))) / (2.0 * qa)
            pts = np.vstack([pts[:-1], a + t * v])
        pts = _join_lead_in(pts)
        e2 = np.array([-e1[1], e1[0], 0.0])
        return p0 + pts[:, :1] * sep * e1 + pts[:, 1:2] * sep * e2

    return path


def _join_lead_in(pts):
    """Replace the straight stub at the start of ``pts`` with a curved lead-in.

    ``roche_curve`` prepends a straight line from the donor's centre to ``L1``.
    That line is tangent to the trajectory at ``L1`` but the trajectory's
    curvature jumps from zero there, so the shaft reads as straight and then
    bends.  Cutting the trajectory ``JOIN_DISTANCE`` past ``L1`` and bridging
    the gap with a Hermite curve spreads the turn over the whole lead-in.
    """
    # The stub is the run of samples with ``y == 0`` before the trajectory
    # leaves the axis; the first sample past it is the join point.
    off_axis = np.flatnonzero(np.abs(pts[:, 1]) > 1e-12)
    if off_axis.size == 0:
        return pts
    first = int(off_axis[0])
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts[first - 1 :], axis=0), axis=1))])
    j = first - 1 + int(np.searchsorted(arc, JOIN_DISTANCE))
    j = min(max(j, first + 1), len(pts) - 2)
    point = pts[j]
    in_dir = pts[j + 1] - pts[j - 1]
    in_dir = in_dir / max(np.linalg.norm(in_dir), 1e-12)
    head = _lead_in(np.zeros(2), np.array([1.0, 0.0]), point, in_dir, LEAD_IN_SCALE)
    return np.vstack([head, pts[j:]])


def roche_widths(donor, companion):
    """Two ``frame -> float`` half-widths, ``(mouth, tip)``, in scene units.

    The mouth scales with the orbit, and opens further as the donor overfills
    its lobe, so a runaway transfer looks fat for a physical reason rather than
    through a special case.  It is capped at ``0.6 * donor_radius`` to stay
    inside the star, and the tip is a fixed fraction of it.

    Both are returned as callables because a factory runs before any frame
    exists, and both are style attributes the artist resolves per frame.

    Parameters
    ----------
    donor, companion : Node
        The two ends of the stream.

    Returns
    -------
    tuple of callable
        ``(mouth, tip)``, each ``frame -> float``.
    """

    def mouth(frame):
        _, sep, q = binary_frame(frame, donor, companion)
        radius = float(frame.get_node_state(donor).radius or 0.0)
        overfill = max(0.0, radius - roche_lobe(q).r_full * sep)
        return min(H0 * sep + K_OVERFILL * overfill, 0.6 * radius)

    return mouth, lambda frame: TIP_RATIO * mouth(frame)


def silhouette(points2d, n=ANCHORS):
    """The convex hull of ``points2d``, resampled to ``n`` points counter-clockwise."""
    pts = np.asarray(points2d, dtype=float)
    return resample_n(pts[ConvexHull(pts).vertices], n)

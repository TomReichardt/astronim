"""Material flowing between two nodes, and the glow where it lands.

An *event* in Astronim is just a :class:`~astronim.quantities.Quantity` that is
non-zero only while something is happening (see ``Quantity.window``).  These
artists turn such a quantity into pictures:

* :class:`StreamArtist` draws the stream itself as a filled ribbon following a
  ballistic Roche-lobe trajectory.
* :class:`StreamParticlesArtist` overlays particles riding the same centreline.
* :class:`AccretionDiskArtist` draws the disk the material settles into, sized
  by the angular momentum the stream arrives with.

All of them are stateless: a particle's position along the stream is the
cumulative integral of the rate over the animation, so any progress value gives
the same picture and scrubbing is exact.
"""

import numpy as np
from manim import Circle, VMobject
from shapely import Polygon, unary_union
from shapely.geometry.polygon import orient

from ...quantities import as_quantity, parse_color
from ...roche import roche_curve
from ..base import Artist, binary_frame, flat3, to_manim_color, vec3
from ..shapes import ANCHORS, bezier_points, resample_n
from .disk import DiskArtist

__all__ = ["StreamArtist", "StreamParticlesArtist", "AccretionDiskArtist"]

#: Default ``mouth`` and ``tip`` as fractions of the path's length, used when the
#: style is ``None``.  Calibrated so a typical Roche path matches the prototype's
#: 0.09 and 0.006 in units of the separation: the path is 1.06 to 1.15
#: separations long across ``q`` 0.2 to 5, so those divide to these.
_MOUTH_FRACTION = 0.082
_TIP_FRACTION = 0.0055


def _rate_profile(system, rate, n=401):
    """Normalised ``|rate|`` and its cumulative flow on a progress grid.

    Parameters
    ----------
    system : System
        The system, used for its time map.
    rate : Quantity or coercible
        The event rate (e.g. a mass transfer rate).
    n : int, optional
        Number of grid points.

    Returns
    -------
    tuple of ndarray
        ``(s_grid, strength, flow)``.  ``strength`` is ``|rate|`` divided by its
        peak, in ``[0, 1]``; ``flow`` is the running integral of ``strength``
        over progress, normalised to end at 1.  A particle's position along the
        stream is ``flow``, so it moves only while the rate is non-zero.
    """
    sg = np.linspace(0.0, 1.0, n)
    r = np.abs(np.asarray(as_quantity(rate)(system.time_map(sg)), dtype=float))
    peak = float(r.max()) if r.size else 0.0
    if not np.isfinite(peak) or peak <= 0.0:
        return sg, np.zeros(n), np.zeros(n)
    strength = r / peak
    flow = np.concatenate([[0.0], np.cumsum(0.5 * (strength[1:] + strength[:-1]) * np.diff(sg))])
    if flow[-1] > 0.0:
        flow /= flow[-1]
    return sg, strength, flow


def _arc(pts):
    """Arc length along ``pts``, starting at 0."""
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])


def _at(pts, cum, u):
    """Points on a polyline at arc-length fractions ``u``."""
    u = np.asarray(u, dtype=float)
    if cum[-1] <= 0.0:
        return np.repeat(pts[:1], u.size, axis=0)
    return np.column_stack([np.interp(u, cum / cum[-1], pts[:, i]) for i in range(pts.shape[1])])


def _normal(pts, cum, u, eps=1e-3):
    """In-plane unit normals at arc-length fractions ``u``.

    Taken from a central difference, so the normal is perpendicular to the path
    the ribbon is drawn along.
    """
    u = np.asarray(u, dtype=float)
    t = _at(pts, cum, np.clip(u + eps, 0.0, 1.0)) - _at(pts, cum, np.clip(u - eps, 0.0, 1.0))
    t = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    n = np.cross(np.array([0.0, 0.0, 1.0]), t)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def _level(profile, progress):
    """The normalised rate at ``progress``, from a :func:`_rate_profile`."""
    sg, strength, _ = profile
    return float(np.interp(progress, sg, strength))


def _width(value, frame, default):
    """One half-width for this frame: ``default`` when the style is ``None``.

    A width may be a plain number or a ``frame -> float`` callable, which is what
    :func:`~astronim.render.artists.roche.roche_widths` returns.
    """
    if value is None:
        return default
    return float(value(frame) if callable(value) else value)


def _half_width(v, mouth, tip, taper):
    """Half-width along a stream at fractions ``v`` of its length.

    ``v`` runs 0 at the mouth to 1 at the tip.  Shared by the ribbon and the
    particle overlay so the two agree.
    """
    return tip + (mouth - tip) * (1.0 - np.asarray(v, dtype=float)) ** taper


def _ribbon(pts, half_width):
    """Closed polygon outlining a band of ``half_width`` around ``pts``.

    Walks the centreline offset by ``+half_width`` along the in-plane normal,
    then back along ``-half_width``, and closes the loop.  The result is a
    single closed path, so a ``VMobject`` filled from it is exactly the region
    between the two offset curves.
    """
    n = _normal(pts, _arc(pts), np.linspace(0.0, 1.0, len(pts)))
    left = pts + n * half_width[:, None]
    right = pts - n * half_width[:, None]
    return np.concatenate([left, right[::-1], left[:1]])


def _join(outline, band, round_r):
    """The union of a star's outline and a ribbon, with the neck rounded.

    Both are world points.  A ribbon that does not reach the outline is drawn
    alone: that is a stream leaving a star it no longer touches, not misuse, so
    it must not reach :func:`union_outline`'s ``ValueError``.
    """
    if not Polygon(outline).intersects(Polygon(band)):
        return band
    return union_outline(outline, band, round_r)


class StreamArtist(Artist):
    """A stream drawn as translucent shells around a thin opaque core.

    The centreline comes from ``path``, so this artist knows nothing about Roche
    lobes: a comet tail or a jet uses it with its own path.  Each shell is a
    ribbon of the centreline, narrower and brighter than the one outside it;
    manim fills are flat, so that is how the stream gets a soft edge.

    When ``shape`` is given and the stream is still attached, each shell is the
    union of the ribbon and that outline, so the stream leaves the star without
    a seam.  The star draws its own opaque polygon on top.

    Parameters
    ----------
    subject : Node
        What the stream leaves from; the billboard anchor is its position.
    path : callable
        ``frame -> (N, 3)`` world points, or ``None`` for nothing to draw.
    rate : Quantity or coercible
        The event rate.  Only its magnitude matters; it is normalised by its peak.
    shape : callable, optional
        ``(frame, right, up, radius) -> (M, 2)`` offsets from the subject, or
        ``None``.  The same function the star is drawn with, so the two cannot
        disagree; it is called with the subject's current radius.  A
        ``radius_scale`` or ``min_radius`` on the star is not seen here.
    mouth, tip : float or callable, optional
        Half-widths in scene units at the start and end of the path.  Either may
        be a number or a function of the frame, ``frame -> float``, which is what
        :func:`~astronim.render.artists.roche.roche_widths` returns.  ``None``
        means a fraction of the path's length, so any path looks reasonable.
    taper : float, optional
        Exponent in ``tip + (mouth - tip) * (1 - v) ** taper``.
    shells : tuple of (float, float), optional
        ``(width fraction, opacity)`` per shell, outermost first.
    core : float, optional
        Core width as a fraction of the local half-width; ``0`` draws no core.
    blend : float, optional
        Fraction of the path over which the core's colour runs from the
        subject's colour to ``stroke_color``.
    detach : float, optional
        Level below which a stream that was attached starts to drain.
    drain : float, optional
        Progress over which the draining stream's upstream end travels the path.
    feather : float, optional
        Length over which the draining end tapers to a point, as a fraction of
        the path.
    join : float, optional
        Closing radius of the neck where the ribbon meets the shape, in units
        of the path's length.
    stroke_color : str or tuple, optional
        Colour of the stream's far end and of the shells.
    opacity : float, optional
        Opacity of the innermost shell at the peak rate.
    threshold : float, optional
        Fraction of the peak rate below which the stream is hidden.
    n_points : int, optional
        Samples along the centreline.  The ribbon is resampled to ``ANCHORS``
        before it is drawn, so this only has to follow the path's curvature.
    z_index : int, optional
        Manim z-index for the whole artist.
    """

    mouth = None
    tip = None
    taper = 0.85
    shells = ((1.0, 0.11), (0.8, 0.14), (0.62, 0.19), (0.46, 0.28))
    core = 0.30
    blend = 0.25
    detach = 0.15
    drain = 0.05
    feather = 0.15
    join = 0.14
    stroke_color = "#ffd27a"
    opacity = 0.5
    threshold = 1e-3
    n_points = 60
    fill_key = "color"
    dynamic = ("taper", "stroke_color", "opacity", "threshold")

    def __init__(self, subject, path, rate, *, shape=None, name="stream", z_index=None, **style):
        super().__init__(subject, name=name, **style)
        self.path, self.rate, self.shape = path, rate, shape
        self.n_points = int(self.n_points)
        self.stroke_color = to_manim_color(parse_color(self.stroke_color))
        # The billboard anchor, set for real on the first frame.  It exists now
        # because the camera reads it as soon as the artist is pinned.
        self.anchor = np.zeros(3)
        # Every submobject is built here: manim fixes the family once, so an
        # artist may never add or remove one later.
        self.shells_polys = [VMobject(stroke_width=0) for _ in self.shells]
        self.core_poly = VMobject(stroke_width=0)
        self.add(*self.shells_polys, self.core_poly)
        if z_index is not None:
            self.set_z_index(z_index)
        self._profile = None

    def _widths(self, frame, length):
        """``(mouth, tip)`` half-widths in scene units for this frame.

        Resolved here rather than through :meth:`now`, because a width callable
        takes the whole frame: it needs the separation and the mass ratio, not
        just the time.
        """
        return (
            _width(self.mouth, frame, _MOUTH_FRACTION * length),
            _width(self.tip, frame, _TIP_FRACTION * length),
        )

    def _cut(self, frame, sg, strength):
        """How far along the path the stream still exists, and its taper length.

        ``0`` means fully attached.  A stream that has never been attached is
        hidden outright; one that was attached and has since fallen below
        ``detach`` drains from the start of the path.
        """
        level = float(np.interp(frame.progress, sg, strength))
        if level >= self.detach:
            return 0.0, level
        # The last progress at which the stream was still attached.  Reading it
        # from the profile keeps the artist stateless, so scrubbing is exact.
        above = np.nonzero(strength >= self.detach)[0]
        if above.size == 0 or sg[above[-1]] > frame.progress:
            return None, level
        since = (frame.progress - sg[above[-1]]) / max(self.drain, 1e-9)
        return min(since, 1.0 + self.feather), level

    def update_from_frame(self, frame):
        if self._profile is None:
            self._profile = _rate_profile(frame.system, self.rate)
        sg, strength, _ = self._profile
        cut, level = self._cut(frame, sg, strength)
        if cut is None or level < self.threshold:
            self._hide()
            return
        pts = self.path(frame)
        if pts is None or len(pts) < 2:
            self._hide()
            return
        pts = np.asarray(pts, dtype=float)
        self.anchor = vec3(pts[0])
        length = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
        mouth, tip = self._widths(frame, length)
        self._draw(frame, pts, length, mouth, tip, cut, level)

    def _draw(self, frame, pts, length, mouth, tip, cut, level):
        """Place every shell and the core for one frame."""
        style = self.now(frame)
        taper = float(style["taper"])
        # ``v`` runs 0 at the start of the path to 1 at the end.  The stream
        # exists only downstream of ``cut``, and its upstream end tapers to a
        # point over ``feather``.
        cum = _arc(pts)
        v = np.linspace(0.0, 1.0, self.n_points)
        keep = v >= cut
        if keep.sum() < 2:
            self._hide()
            return
        v = v[keep]
        pts = _at(pts, cum, v)
        half = _half_width(v, mouth, tip, taper)
        ramp = np.clip((v - cut) / max(self.feather, 1e-9), 0.0, 1.0)
        half = half * np.sqrt(ramp * (2.0 - ramp))
        # The width follows the root of the rate: the cross-section scales with
        # the transfer rate, so the width goes as its root.
        half = half * np.sqrt(max(level, 0.0))
        outline = self._outline(frame)
        for poly, (frac, alpha) in zip(self.shells_polys, self.shells, strict=True):
            band = _ribbon(pts, half * frac)
            shape = _join(outline, band, self.join * length) if outline is not None else band
            poly.set_points(flat3(bezier_points(resample_n(shape, ANCHORS))))
            poly.set_fill(self.stroke_color, opacity=alpha * level)
        self._draw_core(frame, pts, half, level, outline, length)

    def _outline(self, frame):
        """The subject's outline as world points, or ``None`` when not attached."""
        if self.shape is None:
            return None
        radius = float(frame.get_node_state(self.subject).radius)
        offsets = self.shape(frame, frame.right, frame.up, radius)
        if offsets is None:
            return None
        return self.anchor + flat3(offsets)

    def _draw_core(self, frame, pts, half, level, outline, length):
        """The thin opaque core, coloured by position along the path.

        Joined to the outline like the shells: a bare ribbon would cut the
        star's edge at a corner, which is the one seam the shells do not have.
        """
        if self.core <= 0.0:
            self.core_poly.set_fill(opacity=0.0)
            return
        band = _ribbon(pts, half * self.core)
        shape = _join(outline, band, self.join * length) if outline is not None else band
        self.core_poly.set_points(flat3(bezier_points(resample_n(shape, ANCHORS))))
        start = to_manim_color(frame.get_node_state(self.subject).props[self.fill_key])
        self.core_poly.set_fill([start, self.stroke_color], opacity=self.opacity * level)


class StreamParticlesArtist(Artist):
    """Particles riding a stream, driven by a rate.

    An overlay for :class:`StreamArtist`: the particles follow the same path and
    the same half-width, so they line up with the ribbon exactly.  A particle's
    position along the stream is the cumulative integral of ``rate``, so they
    move only while the event is happening.

    Parameters
    ----------
    subject : Node
        What the stream leaves from.
    path : callable
        ``frame -> (N, 3)`` world points, or ``None`` for nothing to draw.
    rate : Quantity or coercible
        The event rate.  Only its magnitude matters; it is normalised by its own
        peak.
    mouth, tip : float or callable, optional
        Half-widths in scene units at the start and end of the path.  Pass the
        same values as the :class:`StreamArtist` you are overlaying, or the
        scatter will not stay inside the ribbon.
    taper : float, optional
        Exponent in ``tip + (mouth - tip) * (1 - v) ** taper``.  Match the
        :class:`StreamArtist` you are overlaying.
    n_particles : int, optional
        Number of particles in the stream.
    cycles : float, optional
        How many times a particle traverses the stream over the whole animation
        (concentrated in the episode, since the flow follows the rate).
    stroke_color : str or tuple, optional
        Particle colour.  Keep it clearly brighter than the ribbon: a particle
        only a shade lighter than the stream it rides is invisible.
    particle_size : float, optional
        Particle radius as a fraction of the larger body's radius.
    min_size : float, optional
        Smallest particle radius in scene units.
    spread : float, optional
        How far across the stream's width the particles scatter, as a fraction
        of the local half-width.  ``0`` keeps them all on the centreline; ``1``
        (default) lets them reach the ribbon's edge.
    seed : int, optional
        Seed for the lateral offsets.  Fixed by default so the scatter is the
        same on every frame and scrubbing stays exact.
    opacity : float, optional
        Particle opacity at the peak rate.
    threshold : float, optional
        Fraction of the peak rate below which the particles are hidden.
    z_index : int, optional
        Manim z-index for the particles.
    """

    mouth = None
    tip = None
    taper = 0.85
    n_particles = 40
    cycles = 8.0
    stroke_color = "#ffffff"
    particle_size = 0.01
    min_size = 0.006
    spread = 1.0
    seed = 0
    opacity = 0.9
    threshold = 1e-3
    dynamic = (
        "taper",
        "cycles",
        "stroke_color",
        "particle_size",
        "min_size",
        "spread",
        "opacity",
        "threshold",
    )

    def __init__(self, subject, path, rate, *, name="particles", z_index=None, **style):
        super().__init__(subject, name=name, **style)
        self.path, self.rate = path, rate
        self.stroke_color = to_manim_color(parse_color(self.stroke_color))
        self.offsets = np.arange(self.n_particles, dtype=float) / max(self.n_particles, 1)
        # Fixed lateral offsets, so the scatter is identical on every frame and
        # scrubbing stays exact.
        rng = np.random.default_rng(self.seed)
        self.lateral = rng.uniform(-1.0, 1.0, size=self.n_particles)
        # Start hidden: the first frame is drawn before ``update`` runs, so a dot
        # created opaque would flash as a big disc at the origin.
        self.dots = [Circle(radius=1.0, stroke_width=0, fill_opacity=0.0) for _ in range(self.n_particles)]
        self._unit = self.dots[0].points.copy() if self.dots else np.zeros((0, 3))
        for dot in self.dots:
            dot.set_fill(self.stroke_color, opacity=0.0)
            self.add(dot)
        if z_index is not None:
            self.set_z_index(z_index)
        self._profile = None

    def update_from_frame(self, frame):
        if self._profile is None:
            self._profile = _rate_profile(frame.system, self.rate)
        sg, strength, flow = self._profile
        level = _level(self._profile, frame.progress)
        if level < self.threshold:
            self._hide()
            return
        pts = self.path(frame)
        if pts is None or len(pts) < 2:
            self._hide()
            return
        pts = np.asarray(pts, dtype=float)
        cum = _arc(pts)
        length = float(cum[-1])
        mouth = _width(self.mouth, frame, _MOUTH_FRACTION * length)
        tip = _width(self.tip, frame, _TIP_FRACTION * length)
        phase = float(np.interp(frame.progress, sg, flow))
        u = np.mod(self.offsets + self.cycles * phase, 1.0)
        # Scatter each particle across the ribbon's width, using the same
        # half-width profile the ribbon uses.
        half = _half_width(u, mouth, tip, float(self.now(frame)["taper"]))
        at = _at(pts, cum, u) + _normal(pts, cum, u) * (self.lateral * self.spread * half)[:, None]
        # Size the dots off the *larger* body: the donor is the big star, so
        # using the smaller one makes them sub-pixel.
        rad = max(self.particle_size * self._largest_radius(frame), self.min_size)
        for dot, p in zip(self.dots, at, strict=True):
            dot.set_points(self._unit * rad + p)
            dot.set_fill(self.stroke_color, opacity=self.opacity * level)

    def _largest_radius(self, frame):
        """The larger of the two bodies' drawn radii, in scene units."""
        return max(float(frame.get_node_state(n).radius or 0.0) for n in frame.system.nodes)


class AccretionDiskArtist(DiskArtist):
    """The disk that stream material settles into around the accretor.

    The stream does not simply stop at the accretor: whatever angular momentum
    it arrives with decides where it circularises, and that radius is what this
    draws.  A stream that hits the surface head-on carries little angular
    momentum and makes a thin ring hugging the star; one that swings past a
    compact accretor keeps enough to settle into a wide disk.  Both cases come
    out of the same trajectory, so pass the same ``subject``, ``target`` and
    ``rate`` as the :class:`StreamArtist` and the two agree.

    The drawing itself is :class:`~astronim.render.DiskArtist`; this subclass
    only works out the radii and the brightness from the stream.

    Parameters
    ----------
    subject : Node
        Where the material comes from (used to compute the trajectory).
    target : Node
        The accretor the disk forms around.
    rate : Quantity or coercible
        The event rate.  Only its magnitude matters; it is normalised by its own
        peak.
    stroke_color : str or tuple, optional
        Disk colour.
    layers : int, optional
        Number of concentric annuli.  More rings give a smoother falloff.
    opacity : float, optional
        Opacity of the innermost ring at the peak rate.
    threshold : float, optional
        Fraction of the peak rate below which the disk is hidden.
    z_index : int, optional
        Manim z-index for the disk.
    """

    stroke_color = "#ffb347"
    layers = 8
    opacity = 0.5
    threshold = 1e-3
    dynamic = ("stroke_color", "opacity", "threshold")

    def __init__(self, subject, target, rate, *, z_index=None, **style):
        super().__init__(target, z_index=z_index, **style)
        self.subject, self.target, self.rate = subject, target, rate
        self._profile = None

    def _geometry(self, frame):
        """Work the disk's radii and brightness out from the stream.

        Returns ``None`` when the disk should not be drawn at all (the event is
        not happening, or the stream has no path yet).
        """
        sysm = frame.system
        src, tgt = sysm.resolve(self.subject), sysm.resolve(self.target)
        if not (bool(frame.get_node_state(src).active) and bool(frame.get_node_state(tgt).active)):
            return None
        if self._profile is None:
            self._profile = _rate_profile(sysm, self.rate)
        level = _level(self._profile, frame.progress)
        if level < self.threshold:
            return None
        _, sep, q = binary_frame(frame, self.subject, self.target)
        if sep < 1e-9:
            return None
        # ``r_circ`` is where the material would circularise, a property of the
        # binary and not of the accretor's size.  If it falls inside the star
        # the material is swallowed instead, leaving only a thin hot ring; keep
        # a minimum width so that ring is still visible.
        inner = max(float(frame.get_node_state(tgt).radius or 0.0), 0.02)
        # Exposed so a test can check the physics without reading the drawing.
        self.circularisation = roche_curve(q, 0.0, 0.0).r_circ * sep
        outer = max(self.circularisation, inner * 1.3)
        return vec3(frame.get_node_state(tgt).pos), inner, outer, level


#: Points per input to :func:`union_outline`.  The union is resampled to
#: ``ANCHORS`` afterwards, so its inputs only need enough points to place the
#: neck: the star's outline is smooth and 100 points resolve it, and each ribbon
#: edge is a gentle curve that 60 samples follow.  Coarse inputs are what make
#: the union cheap -- shapely's cost is in the vertex count, not the area.
HULL_POINTS = 100


RIBBON_POINTS = 60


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

"""Material flowing between two nodes, and the glow where it lands.

An *event* in Astronim is just a :class:`~astronim.quantities.Quantity`
that is non-zero only while something is happening (see
``Quantity.window``).  These artists turn such a quantity into pictures:

* :class:`StreamArtist` draws the stream itself as a filled ribbon
  between two offset curves, tapering from a narrow nozzle at the
  source to a wide mouth at the target.
* :class:`StreamParticlesArtist` overlays particles riding the same
  centreline, for a sense of motion.
* :class:`HotspotArtist` draws a soft halo around a node whose
  brightness follows the rate.  Use it for the impact point of a
  stream, a flare, a burst.

All three are stateless: a particle's position along the stream is the
cumulative integral of the rate over the animation, so any progress
value gives the same picture.  There is no hidden per-frame state to
drift, and scrubbing to an arbitrary progress is exact.
"""

from typing import NamedTuple

import numpy as np
from manim import Annulus, Circle, VMobject
from scipy.special import fresnel

from ...quantities import as_quantity, parse_color
from ..base import Artist, _vec3, to_manim_color

__all__ = ["StreamArtist", "StreamParticlesArtist", "HotspotArtist"]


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
        ``(s_grid, strength, flow)``.  ``strength`` is ``|rate|`` divided
        by its peak, in ``[0, 1]``; ``flow`` is the running integral of
        ``strength`` over progress, normalised to end at 1.  A particle's
        position along the stream is ``flow``, so it moves only while the
        rate is non-zero and always completes the same number of
        traversals however the rate is shaped.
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


def _cornu_frame(p0, p1, p2):
    """Orthonormal in-plane basis: e1 along p0 -> p2, e2 toward the bow side of p1."""
    d = p2 - p0
    sep = float(np.linalg.norm(d))
    e1 = d / sep
    off = p1 - 0.5 * (p0 + p2)
    off = off - (off @ e1) * e1
    n = float(np.linalg.norm(off))
    if n < 1e-9:  # bow == 0: fall back to a z-based side
        off = np.cross([0.0, 0.0, 1.0], e1)
        n = float(np.linalg.norm(off))
        if n < 1e-9:
            off, n = np.cross([1.0, 0.0, 0.0], e1), 1.0
            n = float(np.linalg.norm(off))
    return e1, off / n, sep


def _bezier_cornu(p0, p1, p2, u, T=1.2, split=0.5, jfrac=0.4, aim=0.5):
    """Cubic Bezier (first half) joined to a Cornu spiral (second half).

    Goes ``p0 -> p2`` exactly. ``p1`` only picks the bow side. The stream
    leaves ``p0`` heading at ``p2`` and bows toward ``p1``'s side; the Cornu
    half starts straight and curls progressively tighter as it arrives.

    T      : Cornu extent.  The total turn is roughly ``T**2`` radians, so
             ``1.2`` (default) curls about 90 degrees into the target,
             ``0.6`` is a gentle 20 degrees, and ``2.5`` is a full loop.
    split  : fraction of ``u`` spent on the Bezier half.
    jfrac  : junction position along the chord p0 -> p2.
    aim    : Bezier handle length as a fraction of the junction distance
             (0 = nearly straight).
    """
    p0, p1, p2 = (np.asarray(a, dtype=float) for a in (p0, p1, p2))
    u = np.asarray(u, dtype=float)
    e1, e2, sep = _cornu_frame(p0, p1, p2)

    # Plane coordinates as complex numbers: p0 = 0, p2 = sep
    J = jfrac * sep
    S, C = fresnel(T)
    m = (sep - J) / complex(C, -S)  # maps Cornu t=0 -> J, t=T -> p2
    d = m / abs(m)  # heading at J

    # Bezier half: heads along the chord first, ends aligned with d
    P0, P1, P2, P3 = 0.0, aim * J, J - aim * J * d, J
    s = np.clip(u / split, 0.0, 1.0)
    bez = (1 - s) ** 3 * P0 + 3 * (1 - s) ** 2 * s * P1 + 3 * (1 - s) * s**2 * P2 + s**3 * P3

    t = T * np.clip((u - split) / (1.0 - split), 0.0, 1.0)
    S, C = fresnel(t)
    cor = J + m * (C - 1j * S)

    Z = np.where(u < split, bez, cor)
    return p0 + Z.real[..., None] * e1 + Z.imag[..., None] * e2


def _trim_cornu(p0, p1, p2, r0, r2, n=256, **kw):
    """Parameter range of the curve that lies outside the two bodies.

    Samples the curve and finds where it first leaves ``p0``'s sphere and
    last stays outside ``p2``'s. Clamped like ``_trim``.
    """
    pts = _bezier_cornu(p0, p1, p2, np.linspace(0.0, 1.0, n), **kw)
    out0 = np.linalg.norm(pts - p0, axis=1) >= r0
    out2 = np.linalg.norm(pts - p2, axis=1) >= r2
    u0 = np.argmax(out0) / (n - 1) if out0.any() else 0.0
    u1 = (n - 1 - np.argmax(out2[::-1])) / (n - 1) if out2.any() else 1.0
    return min(0.45, u0), max(0.55, u1)


def _bezier(p0, p1, p2, u):
    """Quadratic Bezier through ``p0 -> p1 -> p2`` at parameters ``u``."""
    u = np.asarray(u, dtype=float)[..., None]
    return (1.0 - u) ** 2 * p0 + 2.0 * (1.0 - u) * u * p1 + u**2 * p2


def _spiral(p0, p1, center, u, turns=0, axis=(0.0, 0.0, 1.0)):
    """Log spiral from ``p0`` to ``p1`` winding about ``axis`` through ``center``.

    Points are 3-vectors; returns an array of shape ``u.shape + (3,)``.
    Radius is measured perpendicular to ``axis``; height along it varies linearly.
    ``turns`` adds whole extra revolutions (negative reverses direction).
    """
    p0, p1, c, n = (np.asarray(a, dtype=float) for a in (p0, p1, center, axis))
    n = n / np.linalg.norm(n)
    u = np.asarray(u, dtype=float)[..., None]

    v0, v1 = p0 - c, p1 - c
    h0, h1 = v0 @ n, v1 @ n  # heights along the axis
    w0, w1 = v0 - h0 * n, v1 - h1 * n  # in-plane components
    r0, r1 = np.linalg.norm(w0), np.linalg.norm(w1)

    e1 = w0 / r0  # in-plane basis, e1 points at p0
    e2 = np.cross(n, e1)
    sweep = np.arctan2(w1 @ e2, w1 @ e1) + 2 * np.pi * turns

    r = r0 * (r1 / r0) ** u
    h = h0 + u * (h1 - h0)
    ang = u * sweep
    return c + r * (np.cos(ang) * e1 + np.sin(ang) * e2) + h * n


def _trim(p0, p1, p2, r0, r2):
    """Parameter range of the Bezier that lies outside the two bodies.

    The curve leaves ``p0`` with speed ``2|p1 - p0|``, so a body of
    radius ``r0`` covers roughly the first ``r0 / (2|p1 - p0|)`` of it.
    The result is clamped so the stream never collapses when the bodies
    are large compared with their separation.
    """
    d0 = 2.0 * float(np.linalg.norm(p1 - p0))
    d1 = 2.0 * float(np.linalg.norm(p2 - p1))
    u0 = min(0.45, r0 / d0) if d0 > 1e-12 else 0.0
    u1 = max(0.55, 1.0 - r2 / d1) if d1 > 1e-12 else 1.0
    return u0, u1


class _Centreline(NamedTuple):
    """A stream centreline: the curve plus the geometry needed to draw it.

    ``at(u)`` evaluates the curve at arbitrary parameters, so the ribbon
    and the particle overlay share exactly the same path.
    """

    p0: np.ndarray
    p1: np.ndarray
    p2: np.ndarray
    u0: float
    u1: float
    axis: np.ndarray
    r0: float
    r2: float
    shape: dict

    def at(self, u):
        """Points on the centreline at parameters ``u``."""
        return _bezier_cornu(self.p0, self.p1, self.p2, u, **self.shape)

    def sample(self, n):
        """``n`` points evenly spaced in parameter between the two bodies."""
        return self.at(np.linspace(self.u0, self.u1, n))


def _centreline(frame, source, target, bow, shape=None):
    """Build the stream centreline between two nodes.

    ``shape`` is passed to :func:`_bezier_cornu` (``T``, ``split``,
    ``jfrac``, ``aim``).  Returns ``None`` when the two nodes coincide
    (nothing to draw).
    """
    shape = {} if shape is None else dict(shape)
    sysm = frame.system
    src, tgt = sysm.resolve(source), sysm.resolve(target)
    p0, p2 = _vec3(frame.pos[src]), _vec3(frame.pos[tgt])
    r0 = max(float(frame.radius.get(src, 0.0)), 0.02)
    r2 = max(float(frame.radius.get(tgt, 0.0)), 0.02)
    d = p2 - p0
    sep = float(np.linalg.norm(d))
    if sep < 1e-9:
        return None
    perp = np.array([-d[1], d[0], 0.0]) / sep
    p1 = 0.5 * (p0 + p2) + perp * bow * sep
    u0, u1 = _trim_cornu(p0, p1, p2, r0, r2, **shape)
    e1, e2, _ = _cornu_frame(p0, p1, p2)
    return _Centreline(p0, p1, p2, u0, u1, np.cross(e1, e2), r0, r2, shape)


def _ribbon(pts, half_width, axis):
    """Closed polygon outlining a band of ``half_width`` around ``pts``.

    Walks the centreline offset by ``+half_width`` along the in-plane
    normal, then back along ``-half_width``, and closes the loop.  The
    result is a single closed path, so a ``VMobject`` filled from it is
    exactly the region between the two offset curves.
    """
    d = np.gradient(pts, axis=0)
    t = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    n = np.cross(axis, t)
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    left = pts + n * half_width[:, None]
    right = pts - n * half_width[:, None]
    return np.concatenate([left, right[::-1], left[:1]])


class StreamArtist(Artist):
    """A stream drawn as a filled ribbon between two offset curves.

    The centreline is a cubic Bezier joined to a Cornu spiral (see
    :func:`_bezier_cornu`), trimmed to start and end at the two bodies'
    surfaces.  The ribbon is the region between that centreline offset
    by ``+half_width`` and by ``-half_width``, where the half-width is
    ``width`` at the wide end and tapers to a point at the other — by
    default a wide mouth at the source narrowing into the target.

    ``layers`` nested ribbons are drawn, each narrower and brighter than
    the last.  Manim fills are flat, so this is how the stream gets a
    soft edge instead of a hard outline.

    Parameters
    ----------
    source : str or Node
        Where the material comes from.
    target : str or Node
        Where it goes.
    rate : Quantity or coercible
        The event rate (e.g. ``donor.props["mass"].rate()``).  Only its
        magnitude matters; it is normalised by its own peak.
    width : float, optional
        Half-width at the wide end, as a fraction of that body's radius.
    taper : float, optional
        Growth exponent of the half-width along the stream.  ``0`` gives
        a parallel-sided band, ``1`` grows linearly, and ``0.5``
        (default) widens quickly near the wide end then more gently.
    wide : str, optional
        Which end is wide.  ``"source"`` (default) gives a wide mouth at
        the donor narrowing into the accretor; ``"target"`` is the
        mirror image.
    layers : int, optional
        Number of nested ribbons (``1`` = a flat band).
    bow : float, optional
        Sideways bulge of the centreline, as a fraction of the
        separation.  Pass the same value to a
        :class:`StreamParticlesArtist` overlay so the particles ride the
        ribbon.
    shape : dict, optional
        Overrides for the centreline geometry, passed to
        :func:`_bezier_cornu`: ``T`` (Cornu extent; the total turn is
        roughly ``T**2`` radians, so ``1.2`` curls about 90 degrees into
        the target and ``2.5`` is a full loop), ``split`` (fraction of
        the curve spent on the Bezier half), ``jfrac`` (junction
        position along the chord) and ``aim`` (Bezier handle length).
    color : str or tuple, optional
        Ribbon colour.
    opacity : float, optional
        Opacity of the innermost ribbon at the peak rate.
    threshold : float, optional
        Fraction of the peak rate below which the stream is hidden.
    n_points : int, optional
        Number of samples along the centreline.
    z_index : int, optional
        Manim z-index for the ribbon.
    """

    def __init__(
        self,
        source,
        target,
        rate,
        *,
        width=0.65,
        taper=0.5,
        wide="source",
        layers=3,
        bow=0.22,
        shape=None,
        color="#ffd27a",
        opacity=0.5,
        threshold=1e-3,
        n_points=120,
        z_index=None,
    ):
        super().__init__()
        if wide not in ("source", "target"):
            raise ValueError("wide must be 'source' or 'target'")
        self.source, self.target, self.rate = source, target, rate
        self.width, self.taper, self.wide = float(width), float(taper), wide
        self.layers, self.bow = max(int(layers), 1), float(bow)
        self.shape = {} if shape is None else dict(shape)
        self.opacity, self.threshold = float(opacity), float(threshold)
        self.n_points = int(n_points)
        self.color = to_manim_color(parse_color(color))
        self.bands = [VMobject() for _ in range(self.layers)]
        for band in self.bands:
            band.set_stroke(width=0)
            self.mob.add(band)
        if z_index is not None:
            self.mob.set_z_index(z_index)
        self._profile = None

    def _half_width(self, v, r0, r2):
        """Half-width along the stream at normalised positions ``v``.

        ``v`` runs 0 at the source to 1 at the target.  The band is
        ``width`` times the wide body's radius at the wide end and tapers
        to a point at the other.
        """
        if self.wide == "source":
            return self.width * r0 * (1.0 - v) ** self.taper
        return self.width * r2 * v**self.taper

    def _hide(self):
        for band in self.bands:
            band.set_fill(opacity=0.0)

    def update(self, frame):
        sysm = frame.system
        src, tgt = sysm.resolve(self.source), sysm.resolve(self.target)
        if not (bool(frame.active[src]) and bool(frame.active[tgt])):
            self._hide()
            return
        if self._profile is None:
            self._profile = _rate_profile(sysm, self.rate)
        sg, strength, _ = self._profile
        s = float(np.asarray(frame.s).reshape(-1)[0])
        level = float(np.interp(s, sg, strength))
        if level < self.threshold:
            self._hide()
            return
        line = _centreline(frame, self.source, self.target, self.bow, self.shape)
        if line is None:
            self._hide()
            return
        pts = line.sample(self.n_points)
        v = np.linspace(0.0, 1.0, self.n_points)
        half = self._half_width(v, line.r0, line.r2)
        for i, band in enumerate(self.bands):
            frac = 1.0 - i / self.layers
            band.set_points_as_corners(_ribbon(pts, half * frac, line.axis))
            band.set_fill(self.color, opacity=self.opacity * level * (i + 1) / self.layers)


class StreamParticlesArtist(Artist):
    """Particles riding a stream, driven by a rate.

    An overlay for :class:`StreamArtist`: the particles follow the same
    centreline, so pass the same ``bow`` to both and they line up.  A
    particle's position along the stream is the cumulative integral of
    ``rate``, so they move only while the event is happening and the
    stream disappears entirely when it is not.

    Parameters
    ----------
    source : str or Node
        Where the material comes from.
    target : str or Node
        Where it goes.
    rate : Quantity or coercible
        The event rate.  Only its magnitude matters; it is normalised by
        its own peak.
    n_particles : int, optional
        Number of particles in the stream.
    cycles : float, optional
        How many times a particle traverses the stream over the whole
        animation (concentrated in the episode, since the flow follows
        the rate).
    bow : float, optional
        Sideways bulge of the centreline; match the ribbon's ``bow``.
    shape : dict, optional
        Overrides for the centreline geometry; match the ribbon's
        ``shape`` so the particles ride the ribbon exactly.
    color : str or tuple, optional
        Particle colour.
    particle_size : float, optional
        Particle radius as a fraction of the smaller body's radius.
    min_size : float, optional
        Smallest particle radius in scene units.
    opacity : float, optional
        Particle opacity at the peak rate.
    threshold : float, optional
        Fraction of the peak rate below which the particles are hidden.
    z_index : int, optional
        Manim z-index for the particles.
    """

    def __init__(
        self,
        source,
        target,
        rate,
        *,
        n_particles=40,
        cycles=8.0,
        bow=0.22,
        shape=None,
        color="#ffe9bd",
        particle_size=0.10,
        min_size=0.006,
        opacity=0.9,
        threshold=1e-3,
        z_index=None,
    ):
        super().__init__()
        self.source, self.target, self.rate = source, target, rate
        self.cycles, self.bow = float(cycles), float(bow)
        self.shape = {} if shape is None else dict(shape)
        self.particle_size, self.min_size = float(particle_size), float(min_size)
        self.opacity, self.threshold = float(opacity), float(threshold)
        self.color = to_manim_color(parse_color(color))
        self.offsets = np.arange(n_particles, dtype=float) / max(n_particles, 1)
        self.dots = [Circle(radius=1.0, stroke_width=0, fill_opacity=1.0) for _ in range(n_particles)]
        self._unit = self.dots[0].points.copy() if self.dots else np.zeros((0, 3))
        for dot in self.dots:
            self.mob.add(dot)
        if z_index is not None:
            self.mob.set_z_index(z_index)
        self._profile = None

    def _hide(self):
        for dot in self.dots:
            dot.set_fill(opacity=0.0)

    def update(self, frame):
        sysm = frame.system
        src, tgt = sysm.resolve(self.source), sysm.resolve(self.target)
        if not (bool(frame.active[src]) and bool(frame.active[tgt])):
            self._hide()
            return
        if self._profile is None:
            self._profile = _rate_profile(sysm, self.rate)
        sg, strength, flow = self._profile
        s = float(np.asarray(frame.s).reshape(-1)[0])
        level = float(np.interp(s, sg, strength))
        if level < self.threshold:
            self._hide()
            return
        line = _centreline(frame, self.source, self.target, self.bow, self.shape)
        if line is None:
            self._hide()
            return
        phase = float(np.interp(s, sg, flow))
        u = line.u0 + (line.u1 - line.u0) * np.mod(self.offsets + self.cycles * phase, 1.0)
        pts = line.at(u)
        rad = max(self.particle_size * min(line.r0, line.r2), self.min_size)
        for dot, p in zip(self.dots, pts, strict=True):
            dot.set_points(self._unit * rad + p)
            dot.set_fill(self.color, opacity=self.opacity * level)


class HotspotArtist(Artist):
    """A soft halo around a node whose brightness follows a rate.

    Draws an annulus hugging the node's surface, so the body itself
    stays visible and the glow reads as light spilling out of it.  The
    halo is hidden when the rate is below ``threshold``.

    Parameters
    ----------
    node : str or Node
        The node to light up (usually the accretor).
    intensity : Quantity or coercible
        The event rate.  Only its magnitude matters; it is normalised by
        its own peak.
    color : str or tuple, optional
        Halo colour.
    spread : float, optional
        Halo width as a fraction of the node's radius.
    opacity : float, optional
        Halo opacity at the peak rate.
    threshold : float, optional
        Fraction of the peak rate below which the halo is hidden.
    z_index : int, optional
        Manim z-index for the halo.
    """

    def __init__(
        self,
        node,
        intensity,
        *,
        color="#ffd27a",
        spread=0.9,
        opacity=0.55,
        threshold=1e-3,
        z_index=None,
    ):
        super().__init__()
        self.node, self.intensity = node, intensity
        self.spread, self.opacity, self.threshold = float(spread), float(opacity), float(threshold)
        self.color = to_manim_color(parse_color(color))
        self.halo = Annulus(
            inner_radius=1.0,
            outer_radius=1.0 + self.spread,
            fill_opacity=0.0,
            stroke_width=0,
        )
        self._unit = self.halo.points.copy()
        self.mob.add(self.halo)
        if z_index is not None:
            self.mob.set_z_index(z_index)
        self._profile = None

    def update(self, frame):
        sysm = frame.system
        n = sysm.resolve(self.node)
        if not bool(frame.active[n]):
            self.halo.set_fill(opacity=0.0)
            return
        if self._profile is None:
            self._profile = _rate_profile(sysm, self.intensity)
        sg, strength, _ = self._profile
        s = float(np.asarray(frame.s).reshape(-1)[0])
        level = float(np.interp(s, sg, strength))
        if level < self.threshold:
            self.halo.set_fill(opacity=0.0)
            return
        r = max(float(frame.radius.get(n, 0.0)), 0.02)
        self.halo.set_points(self._unit * r + _vec3(frame.pos[n]))
        self.halo.set_fill(self.color, opacity=self.opacity * level)

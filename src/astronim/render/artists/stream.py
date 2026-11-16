"""Material flowing between two nodes, and the glow where it lands.

An *event* in Astronim is just a :class:`~astronim.quantities.Quantity`
that is non-zero only while something is happening (see
``Quantity.window``).  These two artists turn such a quantity into
pictures:

* :class:`StreamArtist` draws particles flowing from one node to
  another, with the flow speed, brightness and size following the rate.
  Use it for Roche-lobe overflow, a jet, an accretion stream.
* :class:`HotspotArtist` draws a soft halo around a node whose
  brightness follows the rate.  Use it for the impact point of a
  stream, a flare, a burst.

Both are stateless: a particle's position along the stream is the
cumulative integral of the rate over the animation, so any progress
value gives the same picture.  There is no hidden per-frame state to
drift, and scrubbing to an arbitrary progress is exact.
"""

import numpy as np
from manim import Annulus, Circle

from ...quantities import as_quantity, parse_color
from ..base import Artist, _vec3, to_manim_color

__all__ = ["StreamArtist", "HotspotArtist"]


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


def _bezier(p0, p1, p2, u):
    """Quadratic Bezier through ``p0 -> p1 -> p2`` at parameters ``u``."""
    u = np.asarray(u, dtype=float)[..., None]
    return (1.0 - u) ** 2 * p0 + 2.0 * (1.0 - u) * u * p1 + u**2 * p2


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


class StreamArtist(Artist):
    """Particles flowing from one node to another, driven by a rate.

    The stream is a quadratic Bezier from the source to the target,
    trimmed to start and end at their surfaces.  Particles are spread
    evenly along it and advance by the cumulative integral of ``rate``,
    so they move only while the event is happening and the stream
    disappears entirely when it is not.

    Parameters
    ----------
    source : str or Node
        Where the material comes from.
    target : str or Node
        Where it goes.
    rate : Quantity or coercible
        The event rate (e.g. ``donor.props["mass"].rate()``).  Only its
        magnitude matters; it is normalised by its own peak.
    n_particles : int, optional
        Number of particles in the stream.
    cycles : float, optional
        How many times a particle traverses the stream over the whole
        animation (concentrated in the episode, since the flow follows
        the rate).
    bow : float, optional
        Sideways bulge of the stream, as a fraction of the separation.
        ``0`` is a straight line; positive bows to the left of the
        source-to-target direction.
    color : str or tuple, optional
        Particle colour.
    particle_size : float, optional
        Particle radius as a fraction of the smaller body's radius.
    min_size : float, optional
        Smallest particle radius in scene units.
    opacity : float, optional
        Particle opacity at the peak rate.
    threshold : float, optional
        Fraction of the peak rate below which the stream is hidden.
    z_index : int, optional
        Manim z-index for the particles.
    """

    def __init__(
        self,
        source,
        target,
        rate,
        *,
        n_particles=48,
        cycles=8.0,
        bow=0.22,
        color="#ffd27a",
        particle_size=0.25,
        min_size=0.015,
        opacity=0.9,
        threshold=1e-3,
        z_index=None,
    ):
        super().__init__()
        self.source, self.target, self.rate = source, target, rate
        self.cycles, self.bow = float(cycles), float(bow)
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

        p0, p2 = _vec3(frame.pos[src]), _vec3(frame.pos[tgt])
        r0 = max(float(frame.radius.get(src, 0.0)), 0.02)
        r2 = max(float(frame.radius.get(tgt, 0.0)), 0.02)
        d = p2 - p0
        sep = float(np.linalg.norm(d))
        if sep < 1e-9:
            self._hide()
            return

        perp = np.array([-d[1], d[0], 0.0]) / sep
        p1 = 0.5 * (p0 + p2) + perp * self.bow * sep
        u0, u1 = _trim(p0, p1, p2, r0, r2)
        phase = float(np.interp(s, sg, flow))
        u = u0 + (u1 - u0) * np.mod(self.offsets + self.cycles * phase, 1.0)
        pts = _bezier(p0, p1, p2, u)

        rad = max(self.particle_size * min(r0, r2), self.min_size)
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

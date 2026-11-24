"""Material flowing between two nodes, and the glow where it lands.

An *event* in Astronim is just a :class:`~astronim.quantities.Quantity`
that is non-zero only while something is happening (see
``Quantity.window``).  These artists turn such a quantity into pictures:

* :class:`StreamArtist` draws the stream itself as a filled ribbon
  following a ballistic Roche-lobe trajectory.
* :class:`StreamParticlesArtist` overlays particles riding the same
  centreline, for a sense of motion.
* :class:`AccretionDiskArtist` draws the disk the material settles into,
  sized by the angular momentum the stream arrives with.

All of them are stateless: a particle's position along the stream is the
cumulative integral of the rate over the animation, so any progress
value gives the same picture.  There is no hidden per-frame state to
drift, and scrubbing to an arbitrary progress is exact.
"""

from functools import lru_cache
from typing import NamedTuple

import numpy as np
from manim import Annulus, Circle, VMobject
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from ...quantities import as_quantity, parse_color
from ..base import Artist, _vec3, to_manim_color

__all__ = ["StreamArtist", "StreamParticlesArtist", "AccretionDiskArtist"]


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


def _roche_rhs(t, s, m1, m2, x1, x2):
    """Equations of motion in the corotating frame (Coriolis included)."""
    x, y, vx, vy = s
    r1 = np.hypot(x - x1, y)
    r2 = np.hypot(x - x2, y)
    ax = -m1 * (x - x1) / r1**3 - m2 * (x - x2) / r2**3 + x + 2.0 * vy
    ay = -m1 * y / r1**3 - m2 * y / r2**3 + y - 2.0 * vx
    return [vx, vy, ax, ay]


def _l1_point(m1, m2, x1, x2):
    """x of the inner Lagrange point, between the two stars."""

    def f(x):
        return m1 / (x - x1) ** 2 - m2 / (x2 - x) ** 2 - x

    return brentq(f, x1 + 1e-9, x2 - 1e-9)


class _RochePath(NamedTuple):
    """A ballistic Roche-lobe trajectory and where its material settles.

    ``pts`` is the trajectory in normalised units (donor at the origin,
    accretor along ``+x``).  ``r_circ`` is the radius at which material
    arriving with that trajectory's angular momentum would circularise,
    and ``hit`` says whether the trajectory reached the accretor's
    surface or swung past it.
    """

    pts: np.ndarray
    r_circ: float
    hit: bool


@lru_cache(maxsize=64)
def _roche_curve(q, r_donor, r_acc, v0=0.02, n=400, t_max=80.0):
    """Ballistic Roche-lobe overflow trajectory in the corotating frame.

    Integrated in units where the separation, ``G`` and the total mass are
    all 1, so the orbital angular velocity is also 1.  The donor (mass
    ``m1``) sits at ``x = -m2`` and the accretor (mass ``m2``) at
    ``x = +m1``, putting the centre of mass at the origin.

    Material leaves through the inner Lagrange point ``L1`` with a small
    speed ``v0`` and follows a ballistic trajectory until it reaches the
    disk's outer edge (or the accretor's surface, if the disk would lie
    inside the star).  The trajectory is *not* forced to graze: how far it
    wraps around the accretor is whatever the potential gives, so a
    compact accretor is swept past by a wide arc while a large one is hit
    almost head-on.

    The circularisation radius comes from the angular momentum the
    material carries *as it leaves L1*, which is the standard result
    (Lubow & Shu 1975; Flannery 1975)::

        r_circ = j**2 / m2 = b1**4 / m2

    where ``b1`` is the distance from ``L1`` to the accretor.  This is a
    property of the binary — the mass ratio and the separation — and
    deliberately *not* of the accretor's radius: a bigger star does not
    make a bigger disk, it just swallows the material that would have
    circularised inside it.  So a stream whose ``r_circ`` falls inside the
    star leaves only a thin hot ring at the surface, while one that
    circularises outside it settles into a disk of radius ``r_circ``.

    The angular momentum is taken at ``L1`` rather than further along the
    trajectory because it is *not* conserved in the corotating frame —
    only the Jacobi integral is.  The donor's gravity torques the stream,
    so ``j`` about the accretor oscillates by tens of percent along the
    path, and sampling it at pericentre would give a value that depends on
    where the integration happened to stop.

    Parameters
    ----------
    q : float
        Mass ratio ``m2 / m1`` (accretor over donor).
    r_donor, r_acc : float
        Donor and accretor radii, in units of the separation.
    v0 : float, optional
        Initial speed at ``L1``, in units of the orbital speed.
    n : int, optional
        Number of samples along the trajectory.
    t_max : float, optional
        Integration time limit, in units of ``1 / Omega``.

    Returns
    -------
    _RochePath
        The trajectory, the circularisation radius and whether the
        accretor's surface was reached.
    """
    m1 = 1.0 / (1.0 + q)
    m2 = q / (1.0 + q)
    x1, x2 = -m2, m1
    xl1 = _l1_point(m1, m2, x1, x2)

    # Angular momentum at L1, where the material actually leaves the donor.
    # In the inertial frame the stream starts at rest in the corotating
    # frame, so j = Omega * b1**2 with Omega = 1; dividing by m2 gives the
    # circularisation radius.
    b1 = abs(xl1 - x2)
    r_circ = b1**4 / m2

    # The stream runs on to its closest approach with the accretor.  It is
    # *not* cut off at the disk edge: the part inside the disk is faded out
    # by the artist instead, so the stream dissolves into the disk rather
    # than ending on a flat cap.
    hit = r_circ <= r_acc

    def pericentre(t, s, *args):
        # Radial velocity: zero at closest approach, positive afterwards.
        dx, dy = s[0] - x2, s[1]
        return (dx * s[2] + dy * s[3]) / np.hypot(dx, dy)

    pericentre.terminal = True
    pericentre.direction = 1

    sol = solve_ivp(
        _roche_rhs,
        (0.0, t_max),
        [xl1 + 1e-7, 0.0, v0, 0.0],
        args=(m1, m2, x1, x2),
        events=pericentre,
        dense_output=True,
        rtol=1e-10,
        atol=1e-12,
        max_step=0.01,
    )
    if not np.isfinite(sol.y).all() or sol.t[-1] >= t_max:
        # Never reached the accretor: a straight line is the honest fallback.
        return _RochePath(np.column_stack([np.linspace(x1, x2, n), np.zeros(n)]), r_circ, hit)

    t = np.linspace(0.0, sol.t[-1], n)
    s = sol.sol(t)
    pts = np.column_stack([s[0], s[1]])

    # Prepend the donor's centre so the ribbon emerges from inside the star
    # (the part within the star is hidden by the body drawn on top of it).
    head = np.column_stack([np.linspace(x1, xl1, 8)[:-1], np.zeros(7)])
    pts = np.vstack([head, pts])
    return _RochePath(pts - np.array([x1, 0.0]), r_circ, hit)


class _Centreline(NamedTuple):
    """A sampled stream centreline, in scene units.

    ``at(u)`` interpolates by arc length, so the ribbon and the particle
    overlay share exactly the same path.  ``disk`` is the radius at which
    the arriving material circularises, in scene units; it is never
    smaller than the accretor's own radius.  ``centre`` is the accretor's
    position, used to work out how far inside the disk each point is.
    """

    pts: np.ndarray
    axis: np.ndarray
    r0: float
    r2: float
    disk: float
    centre: np.ndarray

    def at(self, u):
        """Points on the centreline at arc-length fractions ``u``."""
        u = np.asarray(u, dtype=float)
        d = np.linalg.norm(np.diff(self.pts, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(d)])
        if cum[-1] <= 0.0:
            return np.repeat(self.pts[:1], u.size, axis=0)
        return np.column_stack([np.interp(u, cum / cum[-1], self.pts[:, i]) for i in range(self.pts.shape[1])])

    def sample(self, n):
        """``n`` points evenly spaced in arc length."""
        return self.at(np.linspace(0.0, 1.0, n))

    def normal(self, u, eps=1e-3):
        """In-plane unit normals at arc-length fractions ``u``.

        Taken from a central difference of :meth:`at`, so the normal is
        perpendicular to the path the ribbon is drawn along.  Used to
        scatter particles across the stream's width.
        """
        u = np.asarray(u, dtype=float)
        a = self.at(np.clip(u - eps, 0.0, 1.0))
        b = self.at(np.clip(u + eps, 0.0, 1.0))
        t = b - a
        t = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
        n = np.cross(self.axis, t)
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)

    def fade(self, pts):
        """How far each point is from being swallowed by the disk.

        ``1`` everywhere outside the disk, falling linearly to ``0`` at the
        stream's closest approach to the accretor.  The artist uses this as
        a taper ramp: each layer's width is scaled by it, so the stream
        feathers to a point inside the disk instead of being cut off flat
        where the two meet.
        """
        d = np.linalg.norm(pts - self.centre, axis=1)
        d_min = float(d.min())
        if self.disk <= d_min:
            return np.ones(d.size)
        return np.clip((d - d_min) / (self.disk - d_min), 0.0, 1.0)


def _centreline(frame, source, target, n=400):
    """Build the stream centreline between two nodes, in scene units.

    The shape comes from :func:`_roche_curve`, which integrates a ballistic
    trajectory in the corotating frame.  It is scaled by the separation and
    rotated so the donor-to-accretor direction is the trajectory's ``+x``
    axis.  Returns ``None`` when the two nodes coincide.
    """
    sysm = frame.system
    src, tgt = sysm.resolve(source), sysm.resolve(target)
    p0, p2 = _vec3(frame.pos[src]), _vec3(frame.pos[tgt])
    r0 = max(float(frame.radius.get(src, 0.0)), 0.02)
    r2 = max(float(frame.radius.get(tgt, 0.0)), 0.02)
    d = p2 - p0
    sep = float(np.linalg.norm(d))
    if sep < 1e-9:
        return None

    t = float(np.asarray(frame.t).reshape(-1)[0])
    m_donor = float(sysm.resolve(source).mass_at(t))
    m_acc = float(sysm.resolve(target).mass_at(t))
    q = m_acc / m_donor if m_donor > 0 else 1.0

    path = _roche_curve(q, r0 / sep, r2 / sep, n=n)
    # Normalised units -> scene units: scale by the separation, rotate the
    # trajectory's +x onto the donor-to-accretor direction, then translate.
    e1 = d / sep
    e2 = np.array([-e1[1], e1[0], 0.0])
    pts = p0 + path.pts[:, :1] * sep * e1 + path.pts[:, 1:2] * sep * e2
    return _Centreline(pts, np.array([0.0, 0.0, 1.0]), r0, r2, path.r_circ * sep, p2)


def _half_width(v, r0, r2, width, taper, wide):
    """Half-width along a stream at normalised positions ``v``.

    ``v`` runs 0 at the source to 1 at the target.  The band is ``width``
    times the wide body's radius at the wide end and tapers to a point at
    the other.  Shared by the ribbon and the particle overlay so the two
    agree on how wide the stream is at any point.
    """
    if wide == "source":
        return width * r0 * (1.0 - v) ** taper
    return width * r2 * v**taper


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

    The centreline is a ballistic Roche-lobe trajectory (see
    :func:`_roche_curve`): material leaves the donor through ``L1`` and
    follows the potential until it either hits the accretor or reaches
    its first pericentre.  The ribbon is the region between that
    centreline offset by ``+half_width`` and by ``-half_width``, where
    the half-width is ``width`` at the wide end and tapers to a point at
    the other — by default a wide mouth at the source narrowing into the
    target.

    ``layers`` nested ribbons are drawn, each narrower and brighter than
    the last.  Manim fills are flat, so this is how the stream gets a
    soft edge instead of a hard outline.  Each layer also stops at a
    different point inside the disk — the widest first — so the stream
    feathers out into the disk rather than ending on a flat cap.

    The trajectory also reports where its material circularises
    (``line.disk``), which is what sizes an
    :class:`AccretionDiskArtist` fed the same rate.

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
    trim : float, optional
        How much shorter each layer is than the one outside it, as a
        fraction of the stream's length.  The width tapers to a point over
        that last stretch, so the staggered ends feather the stream out.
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

    role = "stream"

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
        trim=0.05,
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
        self.layers = max(int(layers), 1)
        self.trim = float(trim)
        self.opacity, self.threshold = float(opacity), float(threshold)
        self.n_points = int(n_points)
        self.color = to_manim_color(parse_color(color))
        # One closed polygon per layer.  Keeping each layer a single path
        # means the joins are mitred, so the band has no seams; the fade
        # into the disk comes from tapering the width instead (see
        # ``update``).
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
        return _half_width(v, r0, r2, self.width, self.taper, self.wide)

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
        line = _centreline(frame, self.source, self.target)
        if line is None:
            self._hide()
            return
        pts = line.sample(self.n_points)
        v = np.linspace(0.0, 1.0, self.n_points)
        half = self._half_width(v, line.r0, line.r2)
        for i, band in enumerate(self.bands):
            frac = 1.0 - i / self.layers
            # Each layer stops a little short of the one outside it, along
            # the same path, and its width tapers to a point over that last
            # stretch.  The outer (wider, dimmer) layer runs furthest and
            # the thin bright core stops short, so the stream feathers out
            # instead of every layer ending on the same flat cap.
            end = 1.0 - i * self.trim
            ramp = np.clip((end - v) / max(self.trim, 1e-9), 0.0, 1.0)
            ramp = np.sqrt(ramp * (2.0 - ramp))
            keep = np.nonzero(v <= end + 1e-9)[0]
            if keep.size < 2:
                band.set_fill(opacity=0.0)
                continue
            j0, j1 = int(keep[0]), int(keep[-1])
            band.set_points_as_corners(
                _ribbon(pts[j0 : j1 + 1], half[j0 : j1 + 1] * frac * ramp[j0 : j1 + 1], line.axis)
            )
            band.set_fill(self.color, opacity=self.opacity * level * (i + 1) / self.layers)


class StreamParticlesArtist(Artist):
    """Particles riding a stream, driven by a rate.

    An overlay for :class:`StreamArtist`: the particles follow the same
    Roche-lobe centreline, so they line up with the ribbon exactly.  A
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
    color : str or tuple, optional
        Particle colour.  Keep it clearly brighter than the ribbon: a
        particle only a shade lighter than the stream it rides is
        invisible, which is the usual failure mode here.
    particle_size : float, optional
        Particle radius as a fraction of the larger body's radius.
    min_size : float, optional
        Smallest particle radius in scene units.
    width : float, optional
        Half-width at the wide end, as a fraction of that body's radius.
        Match the :class:`StreamArtist` you are overlaying so the scatter
        stays inside the ribbon.
    taper : float, optional
        Growth exponent of the half-width along the stream.  Match the
        :class:`StreamArtist` you are overlaying.
    wide : str, optional
        Which end is wide, ``"source"`` or ``"target"``.  Match the
        :class:`StreamArtist` you are overlaying.
    spread : float, optional
        How far across the stream's width the particles scatter, as a
        fraction of the local half-width.  ``0`` keeps them all on the
        centreline; ``1`` (default) lets them reach the ribbon's edge.
    seed : int, optional
        Seed for the lateral offsets.  Fixed by default so the scatter is
        the same on every frame and scrubbing stays exact.
    opacity : float, optional
        Particle opacity at the peak rate.
    threshold : float, optional
        Fraction of the peak rate below which the particles are hidden.
    z_index : int, optional
        Manim z-index for the particles.
    """

    role = "particles"

    def __init__(
        self,
        source,
        target,
        rate,
        *,
        n_particles=40,
        cycles=8.0,
        color="#ffffff",
        particle_size=0.10,
        min_size=0.006,
        width=0.65,
        taper=0.5,
        wide="source",
        spread=1.0,
        seed=0,
        opacity=0.9,
        threshold=1e-3,
        z_index=None,
    ):
        super().__init__()
        if wide not in ("source", "target"):
            raise ValueError("wide must be 'source' or 'target'")
        self.source, self.target, self.rate = source, target, rate
        self.cycles = float(cycles)
        self.particle_size, self.min_size = float(particle_size), float(min_size)
        self.width, self.taper, self.wide = float(width), float(taper), wide
        self.spread = float(spread)
        self.opacity, self.threshold = float(opacity), float(threshold)
        self.color = to_manim_color(parse_color(color))
        self.offsets = np.arange(n_particles, dtype=float) / max(n_particles, 1)
        # Fixed lateral offsets, drawn once so the scatter is identical on
        # every frame: the artist stays stateless and scrubbing is exact.
        rng = np.random.default_rng(seed)
        self.lateral = rng.uniform(-1.0, 1.0, size=n_particles)
        # Start hidden: the first frame is drawn before ``update`` runs, so
        # a dot created opaque would flash as a big red disc at the origin.
        self.dots = [Circle(radius=1.0, stroke_width=0, fill_opacity=0.0) for _ in range(n_particles)]
        self._unit = self.dots[0].points.copy() if self.dots else np.zeros((0, 3))
        for dot in self.dots:
            dot.set_fill(self.color, opacity=0.0)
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
        line = _centreline(frame, self.source, self.target)
        if line is None:
            self._hide()
            return
        phase = float(np.interp(s, sg, flow))
        u = np.mod(self.offsets + self.cycles * phase, 1.0)
        pts = line.at(u)
        # Scatter each particle across the ribbon's width.  The half-width
        # follows the same profile the ribbon uses, so a particle never
        # strays outside the band it is supposed to be riding.
        half = _half_width(u, line.r0, line.r2, self.width, self.taper, self.wide)
        pts = pts + line.normal(u) * (self.lateral * self.spread * half)[:, None]
        # Size the dots off the *larger* body.  Using the smaller one makes
        # them sub-pixel whenever the accretor is compact, which is the
        # usual case for a stream: the donor is the big star.
        rad = max(self.particle_size * max(line.r0, line.r2), self.min_size)
        for dot, p in zip(self.dots, pts, strict=True):
            dot.set_points(self._unit * rad + p)
            dot.set_fill(self.color, opacity=self.opacity * level)


class AccretionDiskArtist(Artist):
    """The disk that stream material settles into around the accretor.

    The stream does not simply stop at the accretor: whatever angular
    momentum it arrives with decides where it circularises, and that
    radius is what this draws.  A stream that hits the surface head-on
    carries little angular momentum and makes a thin ring hugging the
    star; one that swings past a compact accretor keeps enough to settle
    into a wide disk.  Both cases come out of the same trajectory, so
    there is nothing to tune — pass the same ``source``, ``target`` and
    ``rate`` as the :class:`StreamArtist` and the two agree.

    The disk is drawn as concentric annuli from the accretor's surface
    out to the circularisation radius, brightest at the inner edge and
    fading outward, so the arriving stream blends into its faint outer
    rim instead of meeting a hard edge.

    Parameters
    ----------
    source : str or Node
        Where the material comes from (used to compute the trajectory).
    target : str or Node
        The accretor the disk forms around.
    rate : Quantity or coercible
        The event rate.  Only its magnitude matters; it is normalised by
        its own peak.
    color : str or tuple, optional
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

    role = "disk"

    def __init__(
        self,
        source,
        target,
        rate,
        *,
        color="#ffb347",
        layers=8,
        opacity=0.5,
        threshold=1e-3,
        z_index=None,
    ):
        super().__init__()
        self.source, self.target, self.rate = source, target, rate
        self.layers = max(int(layers), 1)
        self.opacity, self.threshold = float(opacity), float(threshold)
        self.color = to_manim_color(parse_color(color))
        self.rings = [
            Annulus(inner_radius=1.0, outer_radius=1.0, fill_opacity=0.0, stroke_width=0) for _ in range(self.layers)
        ]
        for ring in self.rings:
            self.mob.add(ring)
        if z_index is not None:
            self.mob.set_z_index(z_index)
        self._profile = None

    def _hide(self):
        for ring in self.rings:
            ring.set_fill(opacity=0.0)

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
        line = _centreline(frame, self.source, self.target)
        if line is None:
            self._hide()
            return
        centre = _vec3(frame.pos[tgt])
        inner = line.r2
        # ``line.disk`` is where the material would circularise, which is a
        # property of the binary and not of the accretor's size.  If it
        # falls inside the star the material is swallowed instead, leaving
        # only a thin hot ring at the surface; keep a minimum width so that
        # ring is still visible.
        outer = max(line.disk, inner * 1.3)
        # Exposed so a debug overlay can draw the radius this artist used.
        self.centre, self.disk = centre, outer
        for i, ring in enumerate(self.rings):
            a = inner + (outer - inner) * i / self.layers
            b = inner + (outer - inner) * (i + 1) / self.layers
            ring.set_points(Annulus(inner_radius=a, outer_radius=b, fill_opacity=0.0, stroke_width=0).points)
            ring.move_to(centre)
            # Brightest at the inner edge, fading outward so the stream
            # arriving at the rim blends in rather than meeting a wall.
            # The exponent is gentle on purpose: a steep falloff leaves the
            # outer rings almost invisible, which reads as a transparent
            # disk rather than a bright one with a soft edge.
            x = 1.0 - i / self.layers
            ring.set_fill(self.color, opacity=self.opacity * level * x**0.6)

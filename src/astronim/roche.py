"""Roche-lobe physics: the ballistic stream and the equipotential lobe (no manim).

Everything here works in the corotating frame with the separation, ``G`` and the
total mass all set to 1, so the orbital angular velocity is also 1.  The donor
(mass ``m1``) sits at ``x = -m2`` and the accretor (mass ``m2``) at ``x = +m1``,
which puts the centre of mass at the origin.

The mass ratio is always ``q = m_accretor / m_donor``.  Inverting it silently
mirrors the lobe, so every function here takes it the same way.
"""

from functools import lru_cache
from typing import NamedTuple

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

__all__ = ["RochePath", "RocheLobe", "roche_curve", "roche_lobe"]

#: Smallest mass ratio the lobe table is built for.  ``roche_lobe`` rounds to
#: three decimals, so without a floor a companion of zero mass (after a
#: supernova) would round to ``q = 0`` and the potential would divide by zero.
_Q_FLOOR = 0.001


def _roche_rhs(t, s, m1, m2, x1, x2):
    """Equations of motion in the corotating frame (Coriolis included)."""
    x, y, vx, vy = s
    r1 = np.hypot(x - x1, y)
    r2 = np.hypot(x - x2, y)
    ax = -m1 * (x - x1) / r1**3 - m2 * (x - x2) / r2**3 + x + 2.0 * vy
    ay = -m1 * y / r1**3 - m2 * y / r2**3 + y - 2.0 * vx
    return [vx, vy, ax, ay]


def _l1_point(m1, m2, x1, x2):
    """x of the inner Lagrange point, between the two stars.

    A companion of zero mass has no L1: the donor's own gravity dominates
    everywhere, so the point collapses onto the companion.  That happens after a
    supernova, and the lobe is then meaningless, but it must not raise.
    """
    if m2 <= 0.0:
        return x2

    def f(x):
        return m1 / (x - x1) ** 2 - m2 / (x2 - x) ** 2 - x

    return brentq(f, x1 + 1e-9, x2 - 1e-9)


class RochePath(NamedTuple):
    """A ballistic Roche-lobe trajectory and where its material settles.

    ``pts`` is the trajectory in normalised units (donor at the origin, accretor
    along ``+x``).  ``r_circ`` is the radius at which material arriving with
    that trajectory's angular momentum would circularise, and ``hit`` says
    whether the trajectory reached the accretor's surface.
    """

    pts: np.ndarray
    r_circ: float
    hit: bool


@lru_cache(maxsize=64)
def roche_curve(q, r_donor, r_acc, v0=0.02, n=400, t_max=80.0):
    """Ballistic Roche-lobe overflow trajectory in the corotating frame.

    Integrated in units where the separation, ``G`` and the total mass are all
    1, so the orbital angular velocity is also 1.  The donor (mass ``m1``) sits
    at ``x = -m2`` and the accretor (mass ``m2``) at ``x = +m1``, putting the
    centre of mass at the origin.

    Material leaves through the inner Lagrange point ``L1`` with a small speed
    ``v0`` and follows a ballistic trajectory until it reaches its first
    pericentre.  The trajectory is *not* forced to graze: how far it wraps
    around the accretor is whatever the potential gives.

    The circularisation radius comes from the angular momentum the material
    carries *as it leaves L1*, which is the standard result (Lubow & Shu 1975;
    Flannery 1975)::

        r_circ = j**2 / m2 = b1**4 / m2

    where ``b1`` is the distance from ``L1`` to the accretor.  This is a property
    of the binary -- the mass ratio and the separation -- and deliberately *not*
    of the accretor's radius: a bigger star does not make a bigger disk, it just
    swallows the material that would have circularised inside it.

    The angular momentum is taken at ``L1`` rather than further along the
    trajectory because it is *not* conserved in the corotating frame -- only the
    Jacobi integral is.  The donor's gravity torques the stream, so ``j`` about
    the accretor oscillates by tens of percent along the path.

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
    RochePath
        The trajectory, the circularisation radius and whether the accretor's
        surface was reached.
    """
    m1 = 1.0 / (1.0 + q)
    m2 = q / (1.0 + q)
    x1, x2 = -m2, m1
    xl1 = _l1_point(m1, m2, x1, x2)

    # Angular momentum at L1, where the material actually leaves the donor.  In
    # the inertial frame the stream starts at rest in the corotating frame, so
    # j = Omega * b1**2 with Omega = 1; dividing by m2 gives r_circ.
    b1 = abs(xl1 - x2)
    r_circ = b1**4 / m2

    # The stream runs on to its closest approach.  It is *not* cut off at the
    # disk edge: the part inside the disk is faded out by the artist instead.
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
        return RochePath(np.column_stack([np.linspace(x1, x2, n), np.zeros(n)]), r_circ, hit)

    t = np.linspace(0.0, sol.t[-1], n)
    s = sol.sol(t)
    pts = np.column_stack([s[0], s[1]])

    # Prepend the donor's centre so the ribbon emerges from inside the star (the
    # part within the star is hidden by the body drawn on top of it).
    head = np.column_stack([np.linspace(x1, xl1, 8)[:-1], np.zeros(7)])
    pts = np.vstack([head, pts])
    return RochePath(pts - np.array([x1, 0.0]), r_circ, hit)


def _fibonacci_directions(n):
    """``n`` roughly uniform unit vectors on the sphere (Fibonacci spiral).

    The two poles of the ``x`` axis are prepended.  The lobe's tip is a cusp at
    ``L1``, and a spiral that misses ``+x`` by a few degrees falls several per
    cent short of it, so the tip has to be a direction in its own right.
    """
    i = np.arange(n) + 0.5
    z = 1.0 - 2.0 * i / n
    th = np.pi * (1.0 + 5.0**0.5) * i
    r = np.sqrt(np.maximum(1.0 - z * z, 0.0))
    spiral = np.stack([r * np.cos(th), r * np.sin(th), z], axis=-1)
    return np.vstack([[[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], spiral])


class RocheLobe:
    """The donor's equipotential surfaces for one mass ratio, tabulated once.

    The prototype ray-traced a fresh 2500 by 500 grid for every fill value, which
    is far too slow to do per frame.  Here the potential is evaluated once along
    ``n_dirs`` ray directions by ``n_radii`` radial samples, and the crossing of
    each of ``n_levels`` equipotentials is found by linear interpolation.  A
    lookup is then a single interpolation in the table.

    Levels run from a small round star to the lobe that just touches ``L1``.
    ``r_eq`` is the volume-equivalent radius of each level, ``(mean(r**3))**(1/3)``,
    which is monotone in the level and is what a caller asks for.

    Coordinates have the donor at the origin and the accretor along ``+x``, the
    same frame :func:`roche_curve` returns.
    """

    def __init__(self, q, n_dirs=1200, n_radii=400, n_levels=64, n_fine=128, cluster=1.0):
        self.q = float(q)
        m1 = 1.0 / (1.0 + q)
        m2 = q / (1.0 + q)
        x1, x2 = -m2, m1
        self.m1, self.m2 = m1, m2
        self.x1, self.x2 = x1, x2
        self.l1 = _l1_point(m1, m2, x1, x2)
        self.l1_distance = self.l1 - x1

        def phi(p):
            r1 = np.linalg.norm(p - np.array([x1, 0.0, 0.0]), axis=-1)
            r2 = np.linalg.norm(p - np.array([x2, 0.0, 0.0]), axis=-1)
            return -m1 / r1 - m2 / r2 - 0.5 * (p[..., 0] ** 2 + p[..., 1] ** 2)

        phi_l1 = float(phi(np.array([self.l1, 0.0, 0.0])))
        # A level whose surface is a small, round star on the donor's far side.
        phi_small = float(phi(np.array([x1 - 0.03, 0.0, 0.0])))

        dirs = _fibonacci_directions(n_dirs)
        self.dirs = dirs
        rg = np.linspace(1e-3, 1.5 * self.l1_distance, n_radii)
        ph = phi(np.array([x1, 0.0, 0.0]) + rg[None, :, None] * dirs[:, None, :])
        k = np.arange(dirs.shape[0])

        def radii_at(level):
            idx = np.maximum(np.argmax(ph >= level, axis=1), 1)
            r0, r1 = rg[idx - 1], rg[idx]
            f0, f1 = ph[k, idx - 1], ph[k, idx]
            return r0 + (level - f0) / (f1 - f0) * (r1 - r0)

        # The +x ray is tangent to the lobe at L1, where the potential is a
        # saddle, so a grid crossing is poorly determined for every level near
        # the top.  Along +x the potential is monotone from the donor to L1, so
        # solve that ray exactly instead.
        def x_axis_radius(level):
            if level >= phi_l1:
                return self.l1_distance

            def f(r):
                return float(phi(np.array([x1 + r, 0.0, 0.0]))) - level

            # A level within rounding of ``phi_l1`` has its root at the saddle,
            # where ``f`` is zero to 4e-16 and brentq sees no sign change.
            if abs(f(self.l1_distance)) <= 1e-12 * abs(phi_l1):
                return self.l1_distance
            return brentq(f, 1e-9, self.l1_distance, xtol=1e-14)

        # Levels evenly spaced in potential put the widest r_eq gap exactly where
        # the shape changes fastest, because the potential flattens at the saddle
        # while the tip radius steepens.  Space them by r_eq instead, and cluster
        # towards the top where the cusp still moves quickly.
        fine = np.linspace(phi_small, phi_l1, n_fine)
        r_fine = np.array([radii_at(lv) for lv in fine])
        eq_fine = (np.mean(r_fine**3, axis=1)) ** (1.0 / 3.0)
        u = np.linspace(0.0, 1.0, n_levels)
        u = 1.0 - (1.0 - u) ** (1.0 + cluster)
        targets = eq_fine[0] + u * (eq_fine[-1] - eq_fine[0])
        levels = np.interp(targets, eq_fine, fine)

        radii = np.array([radii_at(lv) for lv in levels])
        radii[:, 0] = [x_axis_radius(lv) for lv in levels]
        self.radii = radii
        self.r_eq = (np.mean(radii**3, axis=1)) ** (1.0 / 3.0)

    @property
    def r_full(self):
        """Volume-equivalent radius of the lobe that touches ``L1``."""
        return float(self.r_eq[-1])

    def surface(self, r_eq_target):
        """Points on the equipotential whose volume-equivalent radius is ``r_eq_target``.

        Works for any ``r_eq_target > 0``.  Below the table's smallest level the
        smallest level is scaled down, which is a sphere to 9 parts in 1e4 --
        so a small star is round and the size is continuous across the boundary.
        Above :attr:`r_full` the full lobe is returned, so an oversized star is
        clamped rather than drawn outside its lobe.
        """
        target = float(r_eq_target)
        if target < self.r_eq[0]:
            return (target / self.r_eq[0]) * self.radii[0][:, None] * self.dirs
        target = min(target, self.r_eq[-1])
        f = np.interp(target, self.r_eq, np.arange(self.r_eq.size))
        i0 = int(np.floor(f))
        i1 = min(i0 + 1, self.r_eq.size - 1)
        w = f - i0
        r = (1.0 - w) * self.radii[i0] + w * self.radii[i1]
        return r[:, None] * self.dirs


@lru_cache(maxsize=256)
def _roche_lobe_cached(q_key):
    return RocheLobe(q_key)


def roche_lobe(q):
    """The :class:`RocheLobe` for mass ratio ``q``, cached to three decimals.

    Masses change during a transfer, so ``q`` changes every frame; rounding keeps
    the cache useful without visibly moving the surface.  ``roche_curve`` is
    deliberately *not* rounded, because that would change the stream.

    A companion of zero mass has no lobe, and rounding would turn a tiny ``q``
    into exactly that.  The floor keeps the table finite: below it the lobe is
    the donor's own sphere, which is what the physics tends to anyway.
    """
    return _roche_lobe_cached(max(round(float(q), 3), _Q_FLOOR))

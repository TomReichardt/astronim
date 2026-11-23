"""Kepler orbital mechanics (no manim dependency).

:class:`OrbitMechanics` is a :class:`~astronim.systems.mechanics.Mechanics`
that provides the global Kepler physics for an
:class:`~astronim.systems.base.System`.  It is attached to a ``System``
(keyed by :class:`~astronim.orbit.group.OrbitPlacement`) and supplies:

* the orbital phase accumulation (how fast the whole scene runs, given
  the TimeMap, speed policy and G),
* the osculating-element and relative-vector computation that
  :class:`~astronim.orbit.group.OrbitPlacement` uses to place the two
  children of an :class:`~astronim.orbit.group.OrbitGroup`,
* convenience queries (``orbit_state``, ``orbit_curve``) used by the
  render layer and diagnostics.

Orbits are prescribed Kepler ellipses (not an N-body integration): each
group's mean anomaly accumulates its (optionally compressed) mean
motion, so orbits widen, shrink and speed up or slow down as the masses
and separations in your simulation output change.
"""

import numpy as np

from ..systems.mechanics import PLACEMENT_MECHANICS, Mechanics
from .group import OrbitGroup, OrbitPlacement
from .kepler import TWO_PI, solve_kepler, true_anomaly
from .speed import RawScale

G_AU_MSUN_YR = 4.0 * np.pi**2  # G in AU^3 / (Msun yr^2)

__all__ = ["OrbitMechanics", "G_AU_MSUN_YR"]


class OrbitMechanics(Mechanics):
    """Kepler orbital mechanics for a ``System``.

    Parameters
    ----------
    speed : speed policy, optional
        ``FixedOrbits``, ``FixedPeriod``, or ``RawScale``.
    G : float, optional
        Gravitational constant in your units (default AU^3/Msun/yr^2, so
        masses in Msun, separations in AU, times in yr).
    clock : str, optional
        What orbital phase is accumulated against:

        * ``"screen"`` (default): a group's visual angular rate depends only
          on its *current* masses/separation, so slowing the evolution down
          with the TimeMap does not slow the orbits.  Orbits keep turning
          while masses and separations change, so the changes read as smooth
          deformations.
        * ``"simulation"``: phase is the integral of the mean motion over
          simulation time, so slow-motion phases freeze the orbits.
    """

    placement_type = OrbitPlacement

    def __init__(self, speed=None, *, G: float = G_AU_MSUN_YR, clock: str = "screen"):
        if clock not in ("screen", "simulation"):
            raise ValueError("clock must be 'screen' or 'simulation'")
        self.clock = clock
        self.G = float(G)
        self.speed = speed if speed is not None else RawScale(1.0)
        self._phase = {}
        self.k = 1.0

    def attach(self, system):
        """Precompute the orbital phase grid for every orbit group.

        Parameters
        ----------
        system : System
            The system this mechanics is attached to.
        """
        self.system = system
        self._phase = {}
        for g in system.nodes_of(OrbitGroup):
            self.recompute_phase(g)
        self.k = float(self.speed.factor(system))

    def recompute_phase(self, group):
        """Recompute one group's phase grid from its current quantities.

        Called by :meth:`attach` for every group, and again by an event
        that changes a group's separation part-way through the animation
        (the mean motion after the event depends on the new separation).

        Parameters
        ----------
        group : str or Group
            The group to recompute.
        """
        g = self.system.resolve(group)
        gamma = float(getattr(self.speed, "gamma", 1.0))
        # screen clock integrates the rate over progress, simulation clock over simulation time
        dx = np.diff(self.system.s_grid if self.clock == "screen" else self.system.t_grid)
        M = np.maximum(g.mass_at(self.system.t_grid), 1e-30)
        a = np.maximum(g.sep(self.system.t_grid), 1e-30)
        n = np.sqrt(self.G * M / a**3) ** gamma
        self._phase[g] = np.concatenate([[0.0], np.cumsum(0.5 * (n[1:] + n[:-1]) * dx)])

    # -- phases -----------------------------------------------------------
    def phase_grid(self, group):
        """Unscaled accumulated phase of ``group`` on ``s_grid``.

        Parameters
        ----------
        group : str or Group
            The group to query.

        Returns
        -------
        ndarray
            The accumulated phase at each sample of ``s_grid``.
        """
        return self._phase[self.system.resolve(group)]

    def mean_anomaly(self, group, s):
        """Mean anomaly of ``group`` at progress ``s``.

        Parameters
        ----------
        group : str or Group
            The group to query.
        s : array_like
            Animation progress value(s).

        Returns
        -------
        ndarray
            The mean anomaly (accumulated, not wrapped).
        """
        g = self.system.resolve(group)
        M = g.phase0 + self.k * np.interp(s, self.system.s_grid, self._phase[g])
        jump = getattr(g, "phase_jump", None)
        if jump is not None:
            M = M + np.asarray(jump(self.system.time_map(s)), dtype=float)
        return M

    def orbits_completed(self, group, s: float = 1.0) -> float:
        """Number of visual orbits completed by ``group`` by progress ``s``.

        Parameters
        ----------
        group : str or Group
            The group to query.
        s : float, optional
            Animation progress (default 1.0).

        Returns
        -------
        float
            The number of completed orbits.
        """
        g = self.system.resolve(group)
        return float(self.k * np.interp(s, self.system.s_grid, self._phase[g]) / TWO_PI)

    def s_back(self, group, s, n_orbits: float):
        """Progress at which ``group`` was ``n_orbits`` (visual) orbits earlier than ``s``.

        Parameters
        ----------
        group : str or Group
            The group to query.
        s : float
            Reference progress.
        n_orbits : float
            Number of visual orbits to look back.

        Returns
        -------
        float
            The earlier progress.
        """
        g = self.system.resolve(group)
        scaled = self.k * self._phase[g]
        target = self.k * np.interp(s, self.system.s_grid, self._phase[g]) - TWO_PI * n_orbits
        return np.interp(target, scaled, self.system.s_grid)

    # -- elements ---------------------------------------------------------
    def elements(self, g: OrbitGroup, s, t):
        """Osculating orbital elements of ``g`` at progress ``s`` / time ``t``.

        The semi-major axis is log-compressed when the system was built
        with ``log=True`` (see :attr:`~astronim.systems.base.System.log_map`).
        The compression happens here, before the Kepler solve, so the
        resulting orbit is a genuine ellipse rather than a warped one.

        Parameters
        ----------
        g : OrbitGroup
            The group to evaluate.
        s, t : ndarray
            Progress and simulation-time values.

        Returns
        -------
        dict
            With keys ``a`` (semi-major axis), ``e`` (eccentricity),
            ``wa``/``wb`` (mass fractions), ``M`` (mean anomaly) and ``w``
            (argument of periapsis).
        """
        ma, mb = g.a.mass_at(t), g.b.mass_at(t)
        M = np.maximum(ma + mb, 1e-30)
        a = np.asarray(g.sep(t), dtype=float)
        if self.system.log_map is not None:
            a = np.asarray(self.system.log_map(a), dtype=float)
        return dict(
            a=a,
            e=np.clip(np.asarray(g.ecc(t), dtype=float), 0.0, 0.99),
            wa=np.asarray(mb / M, dtype=float),  # a's displacement = wa * relative vector
            wb=np.asarray(ma / M, dtype=float),  # b's displacement = -wb * relative vector
            M=np.asarray(self.mean_anomaly(g, s), dtype=float),
            w=np.asarray(g.periapsis(t), dtype=float),  # argument of periapsis
        )

    def rel_vector(self, g: OrbitGroup, el):
        """Relative position vector (child a - child b) in scene units.

        Parameters
        ----------
        g : OrbitGroup
            The group to evaluate.
        el : dict
            Orbital elements from :meth:`elements`.

        Returns
        -------
        ndarray
            The relative vector, shape ``(...t, 3)``.
        """
        E = solve_kepler(el["M"], el["e"])
        nu = true_anomaly(E, el["e"])
        r = el["a"] * (1.0 - el["e"] * np.cos(E))
        th = el["w"] + g.direction * nu
        return r[..., None] * np.stack([np.cos(th), np.sin(th), np.zeros_like(th)], axis=-1)

    def orbit_state(self, group, s):
        """Orbital elements and instantaneous state of a group at progress ``s``.

        Parameters
        ----------
        group : str or Group
            The group to query.
        s : float or array_like
            Animation progress value(s).

        Returns
        -------
        dict
            With keys ``a`` (semi-major axis), ``e`` (eccentricity), ``M``
            (mean anomaly, accumulated, not wrapped), ``E`` (eccentric
            anomaly), ``nu`` (true anomaly), ``r`` (separation) and
            ``theta`` (direction angle of (child a - child b) on screen).
        """
        g = self.system.resolve(group)
        s = np.asarray(s, dtype=float)
        t = self.system.time_map(s)
        el = self.elements(g, s, t)
        E = solve_kepler(el["M"], el["e"])
        nu = true_anomaly(E, el["e"])
        return dict(
            a=el["a"],
            e=el["e"],
            M=el["M"],
            E=E,
            nu=nu,
            r=el["a"] * (1.0 - el["e"] * np.cos(E)),
            theta=el["w"] + g.direction * nu,
        )

    def orbit_curve(self, group, s: float, n: int = 200):
        """Instantaneous orbit of a group's two children about its barycentre.

        Parameters
        ----------
        group : str or Group
            The group to query.
        s : float
            Animation progress (scalar).
        n : int, optional
            Number of points on each curve.

        Returns
        -------
        tuple of ndarray
            ``(curve_a, curve_b)``, each ``(n, 3)``, for the osculating
            ellipse at progress ``s`` (using that moment's masses,
            separation, eccentricity).

        Raises
        ------
        ValueError
            If ``s`` is not a scalar.
        """
        g = self.system.resolve(group)
        s = np.asarray(s, dtype=float)
        if s.ndim != 0:
            raise ValueError("orbit_curve takes a scalar progress")
        t = self.system.time_map(s)
        el = self.elements(g, s, t)
        centre = self.system.evaluate(s).pos[g]
        E = np.linspace(0.0, TWO_PI, n)
        nu = true_anomaly(E, el["e"])
        r = el["a"] * (1.0 - el["e"] * np.cos(E))
        th = el["w"] + g.direction * nu
        rel = r[:, None] * np.stack([np.cos(th), np.sin(th), np.zeros_like(th)], axis=-1)
        return centre + el["wa"] * rel, centre - el["wb"] * rel


# Register OrbitMechanics as the default mechanics for OrbitPlacement.
PLACEMENT_MECHANICS[OrbitPlacement] = OrbitMechanics

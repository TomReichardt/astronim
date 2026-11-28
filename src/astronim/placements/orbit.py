"""Kepler motion for two sub-trees (no manim dependency).

This is the placement that makes a binary a binary: it integrates the
mean motion over the whole animation, solves Kepler's equation for the
resulting mean anomaly, and splits the relative position between the two
children in proportion to their live masses.

The orbit's *shape* -- separation, eccentricity, orientation, direction
-- lives on the :class:`~astronim.nodes.orbit.OrbitGroup` this placement
positions, and is read from there on every evaluation.  That is what lets
an event change the orbit part-way through the animation without
rebuilding anything.
"""

import numpy as np

from ..orbit.kepler import G_AU_MSUN_YR, TWO_PI, kepler_position, solve_kepler, true_anomaly
from ..orbit.speed import RawScale
from .base import Placement

__all__ = ["OrbitPlacement"]


class OrbitPlacement(Placement):
    """Two sub-trees orbiting their common centre of mass (Kepler).

    The placement is pure behaviour: the orbit's *shape* (separation,
    eccentricity, orientation, direction) lives on the
    :class:`~astronim.nodes.orbit.OrbitGroup` it positions, and is read
    from there on every evaluation.  That is what lets an event change
    the orbit part-way through the animation without rebuilding anything.

    It works in three steps, in this order:

    1. :meth:`rebuild` integrates the mean motion over the whole
       animation into :attr:`phase`.
    2. :meth:`mean_anomaly` scales that phase by :attr:`k` and adds the
       group's phase offset and any event jump.
    3. :meth:`place` solves Kepler's equation for that mean anomaly and
       splits the result between the two children by mass.

    Parameters
    ----------
    G : float, optional
        Gravitational constant, in whatever units the masses, lengths
        and times are given in.  The default is ``4*pi**2``, which is
        right for solar masses, AU and years.
    clock : {"screen", "simulation"}, optional
        Whether the orbital rate is integrated over animation progress
        (``"screen"``, the default: the orbit looks the same however the
        time map is stretched) or over simulation time (``"simulation"``:
        the orbit speeds up and slows down with the time map).
    speed : speed policy, optional
        How many orbits to fit into the animation.  Defaults to
        :class:`~astronim.orbit.speed.RawScale`, i.e. the physical rate.
        ``System(speed=...)`` overrides this for the whole animation.
    """

    def __init__(
        self,
        *,
        G: float = G_AU_MSUN_YR,
        clock: str = "screen",
        speed=None,
    ):
        if clock not in ("screen", "simulation"):
            raise ValueError("clock must be 'screen' or 'simulation'")
        self.G = float(G)
        self.clock = clock
        self.speed = speed if speed is not None else RawScale(1.0)
        #: Accumulated phase over the animation, and the constant that
        #: scales it to the animation.  ``phase`` is filled by
        #: :meth:`rebuild`; ``k`` by :class:`~astronim.systems.base.System`
        #: once every phase table exists.
        self.phase = None
        self.k = None

    # -- build time -------------------------------------------------------
    def set_speed(self, speed):
        """Adopt the system's speed policy before the phase is integrated.

        Parameters
        ----------
        speed : speed policy
            The system-wide policy.
        """
        self.speed = speed

    def set_rate(self, k):
        """Adopt the system's final rate constant.

        Parameters
        ----------
        k : float
            The multiplier applied to the accumulated phase.
        """
        self.k = k

    def default_rate(self, system):
        """This orbit's own rate constant, from its speed policy.

        Parameters
        ----------
        system : System
            The system being built.

        Returns
        -------
        float
            The rate constant from :attr:`speed`.
        """
        return self.speed.factor(system)

    def prepare(self, system, group):
        """Record the system and group, then integrate the phase.

        Parameters
        ----------
        system : System
            The system this placement belongs to.
        group : OrbitGroup
            The group this placement positions.
        """
        self.system = system
        self.group = group
        self.rebuild()

    def rebuild(self):
        """Integrate the mean motion over the whole animation.

        The mean anomaly is the integral of the mean motion, so it needs
        the whole time grid rather than one frame.  That is the only
        reason a placement has a build-time hook at all.

        Called by :meth:`prepare`, and again by an event that changes the
        orbit's shape part-way through (the mean motion after the event
        depends on the new separation).

        This reads the group directly rather than going through
        :meth:`elements`, because ``elements`` applies the system's log
        map and that map does not exist yet: it is derived from the
        system's extent, which needs the placements.  Integrating the
        physical axis is also the right thing -- the map is a display
        transform, not part of the orbit.
        """
        assert self.speed is not None, "speed must be assigned before rebuild()"
        gamma = float(getattr(self.speed, "gamma", 1.0))
        t = self.system.t_grid
        mass = np.maximum(self.group.mass_at(t), 1e-30)
        a = np.maximum(np.asarray(self.group.sep(t), dtype=float), 1e-30)
        n = np.sqrt(self.G * mass / a**3) ** gamma
        # screen clock integrates the rate over progress, simulation clock over simulation time
        dx = np.diff(self.system.s_grid if self.clock == "screen" else t)
        self.phase = np.concatenate([[0.0], np.cumsum(0.5 * (n[1:] + n[:-1]) * dx)])

    # -- time -------------------------------------------------------------
    def mean_anomaly(self, s, t):
        """Mean anomaly at progress ``s`` / simulation time ``t``.

        Parameters
        ----------
        s : array_like
            Animation progress value(s).
        t : array_like
            Simulation time(s) corresponding to ``s``.

        Returns
        -------
        ndarray
            The mean anomaly (accumulated, not wrapped).
        """
        M = self.group.phase0 + self.k * np.interp(s, self.system.s_grid, self.phase)
        return M + np.asarray(self.group.phase_jump(t), dtype=float)

    def orbits_completed(self, s: float = 1.0) -> float:
        """Number of visual orbits completed by progress ``s``.

        Parameters
        ----------
        s : float, optional
            Animation progress (default 1.0).

        Returns
        -------
        float
            The number of completed orbits.
        """
        return float(self.k * np.interp(s, self.system.s_grid, self.phase) / TWO_PI)

    def s_back(self, s, n_orbits: float):
        """Progress at which this orbit was ``n_orbits`` visual orbits earlier.

        Parameters
        ----------
        s : float
            Reference progress.
        n_orbits : float
            Number of visual orbits to look back.

        Returns
        -------
        float
            The earlier progress.
        """
        scaled = self.k * self.phase
        target = self.k * np.interp(s, self.system.s_grid, self.phase) - TWO_PI * n_orbits
        return np.interp(target, scaled, self.system.s_grid)

    # -- geometry ---------------------------------------------------------
    def extent(self, system, t):
        """The orbit's separation, for the auto-fit.

        The separation is the length that sets the scale of a binary, and
        it is log-compressed when the system is, so it is mapped here the
        same way :meth:`elements` maps it.

        Parameters
        ----------
        system : System
            The system being measured.
        t : ndarray
            Simulation-time values.

        Returns
        -------
        list of ndarray
            A single column: the (possibly compressed) separation.
        """
        sep = np.asarray(self.group.sep(t), dtype=float)
        log_map = getattr(system, "log_map", None)
        return [np.asarray(log_map(sep), dtype=float) if log_map is not None else sep]

    def place(self, group, ctx):
        a, b = group.children()
        el = self.elements(group, ctx.t)
        M = self.mean_anomaly(ctx.s, ctx.t)
        rel = kepler_position(el["a"], el["e"], el["w"], M, group.direction)
        ctx.place(a, ctx.c + el["wa"][..., None] * rel)
        ctx.place(b, ctx.c - el["wb"][..., None] * rel)

    def elements(self, g, t):
        """Osculating orbital elements of ``g`` at simulation time ``t``.

        Shape only: this reads the group and the system's log map, never
        the phase or ``k``, so it is valid at any stage of the build.

        The semi-major axis is log-compressed when the system was built
        with ``log=True`` (see :attr:`~astronim.systems.base.System.log_map`).
        The compression happens here, before the Kepler solve, so the
        resulting orbit is a genuine ellipse rather than a warped one.

        Parameters
        ----------
        g : OrbitGroup
            The group to evaluate.
        t : ndarray
            Simulation-time values.

        Returns
        -------
        dict
            With keys ``a`` (semi-major axis), ``e`` (eccentricity),
            ``wa``/``wb`` (mass fractions) and ``w`` (argument of
            periapsis).
        """
        ma, mb = g.a.mass_at(t), g.b.mass_at(t)
        total = np.maximum(ma + mb, 1e-30)
        a = np.asarray(g.sep(t), dtype=float)
        log_map = getattr(self.system, "log_map", None)
        if log_map is not None:
            a = np.asarray(log_map(a), dtype=float)
        return dict(
            a=a,
            e=np.clip(np.asarray(g.ecc(t), dtype=float), 0.0, 0.99),
            wa=np.asarray(mb / total, dtype=float),  # a's displacement = wa * relative vector
            wb=np.asarray(ma / total, dtype=float),  # b's displacement = -wb * relative vector
            w=np.asarray(g.periapsis(t), dtype=float),  # argument of periapsis
        )

    def orbit_state(self, g, s):
        """Orbital elements and instantaneous state of a group at progress ``s``.

        Parameters
        ----------
        g : OrbitGroup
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
        s = np.asarray(s, dtype=float)
        t = self.system.time_map(s)
        el = self.elements(g, t)
        M = self.mean_anomaly(s, t)
        E = solve_kepler(M, el["e"])
        nu = true_anomaly(E, el["e"])
        return dict(
            a=el["a"],
            e=el["e"],
            M=M,
            E=E,
            nu=nu,
            r=el["a"] * (1.0 - el["e"] * np.cos(E)),
            theta=el["w"] + g.direction * nu,
        )

    def orbit_curve(self, g, s: float, n: int = 200):
        """Instantaneous orbit of a group's two children about its barycentre.

        Parameters
        ----------
        g : OrbitGroup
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
        s = np.asarray(s, dtype=float)
        if s.ndim != 0:
            raise ValueError("orbit_curve takes a scalar progress")
        t = self.system.time_map(s)
        el = self.elements(g, t)
        centre = self.system.evaluate(s).pos[g]
        E = np.linspace(0.0, TWO_PI, n)
        nu = true_anomaly(E, el["e"])
        r = el["a"] * (1.0 - el["e"] * np.cos(E))
        th = el["w"] + g.direction * nu
        rel = r[:, None] * np.stack([np.cos(th), np.sin(th), np.zeros_like(th)], axis=-1)
        return centre + el["wa"] * rel, centre - el["wb"] * rel

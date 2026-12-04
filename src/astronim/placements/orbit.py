"""Kepler motion for two sub-trees (no manim dependency).

This is the placement that makes a binary a binary: it integrates the
mean motion over the whole animation, solves Kepler's equation for the
resulting mean anomaly, and splits the relative position between the two
children in proportion to their live masses.

The orbit's *shape* -- separation, eccentricity, orientation, direction
-- lives on the placement itself, and is read from there on every
evaluation.  That is what lets an event change the orbit part-way
through the animation without rebuilding anything.
"""

import numpy as np

from ..orbit.kepler import G_AU_MSUN_YR, TWO_PI, kepler_position, solve_kepler, true_anomaly
from ..orbit.massloss import drawn_orbit
from ..orbit.speed import RawScale
from ..quantities import Quantity, as_quantity
from .base import Placement

__all__ = ["OrbitPlacement", "mass_loss", "orbit_of"]


def orbit_of(group):
    """The orbit placement of ``group``, or ``None`` if it has none.

    The generic way to ask "is this an orbit group?", now that the group
    types are factories rather than classes.

    Parameters
    ----------
    group : Node
        The node to inspect.

    Returns
    -------
    OrbitPlacement or None
        The group's placement when it is an orbit, otherwise ``None``.
    """
    p = getattr(group, "placement", None)
    return p if isinstance(p, OrbitPlacement) else None


class OrbitPlacement(Placement):
    """Two sub-trees orbiting their common centre of mass (Kepler).

    The placement owns the orbit's *shape* (separation, eccentricity,
    orientation, direction) as well as the behaviour, and reads it on
    every evaluation.  That is what lets an event change the orbit
    part-way through the animation without rebuilding anything.

    It works in three steps, in this order:

    1. :meth:`rebuild` integrates the mean motion over the whole
       animation into :attr:`phase`.
    2. :meth:`mean_anomaly` scales that phase by :attr:`k` and adds the
       phase offset and any event jump.
    3. :meth:`place` solves Kepler's equation for that mean anomaly and
       splits the result between the two children by mass.

    Parameters
    ----------
    sep : number, table, callable, or Quantity
        Semi-major axis of the relative orbit, in physical units.  When
        the system is built with ``log=True`` this axis is log-compressed
        before the Kepler solve, so the orbit stays a true ellipse.
    ecc : number or Quantity, optional
        Eccentricity, ``0 <= e < 1`` (0 = circular; values above 0.99 are
        capped at 0.99).
    phase : float, optional
        Mean anomaly at progress 0 (radians): 0 starts at periapsis, pi at
        apoapsis.
    periapsis : number or Quantity, optional
        Argument of periapsis (radians), i.e. the orientation of the
        ellipse.  A Quantity makes the orbit precess.
    direction : int, optional
        ``+1`` counter-clockwise, ``-1`` clockwise.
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
        sep,
        *,
        ecc=0.0,
        phase: float = 0.0,
        periapsis=0.0,
        direction: int = 1,
        G: float = G_AU_MSUN_YR,
        clock: str = "screen",
        speed=None,
    ):
        if direction not in (1, -1):
            raise ValueError("direction must be +1 or -1")
        if clock not in ("screen", "simulation"):
            raise ValueError("clock must be 'screen' or 'simulation'")
        self.sep = as_quantity(sep)
        self.ecc = as_quantity(ecc)
        self.phase0 = float(phase)
        self.periapsis = as_quantity(periapsis)
        self.direction = direction
        #: Extra mean anomaly, added on top of the accumulated phase.  An
        #: event sets this to keep the bodies in place when the orbit's
        #: shape changes (see :class:`~astronim.events.supernova.Supernova`).
        self.phase_jump = as_quantity(0.0)
        self.G = float(G)
        self.clock = clock
        self.speed = speed if speed is not None else RawScale(1.0)
        #: Accumulated phase over the animation, and the constant that
        #: scales it to the animation.  ``phase`` is filled by
        #: :meth:`rebuild`; ``k`` by :class:`~astronim.systems.base.System`
        #: once every phase table exists.
        self.phase = None
        self.k = None

    def describe(self, t) -> str:
        """Show the semi-major axis and eccentricity in :func:`tree_str`."""
        return f"  a={float(self.sep(t)):.4g} e={float(self.ecc(t)):.2f}"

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
        group : Group
            The group this placement positions.
        """
        self.system = system
        self.group = group
        self.rebuild()

    def apply_responses(self):
        """Run the event responses registered on the group and its children.

        Responses run in time order, so a later event sees the orbit an
        earlier one left behind.  They run after the rate is frozen
        because :meth:`reshape` measures the phase it has to preserve
        against that constant.
        """
        group = self.group
        for node in (group, *group.children()):
            for ev, fn in sorted(node.responds, key=lambda r: r[0].t):
                fn(self, node, ev)

    def s_at(self, t):
        """Progress at which simulation time ``t`` is shown.

        Parameters
        ----------
        t : array_like
            Simulation time(s).

        Returns
        -------
        ndarray
            The corresponding animation progress.
        """
        return self.system.time_map.inverse(t)

    def reshape(self, group, t, *, a, e, w, M, shift):
        """Change the orbit's shape at time ``t`` without moving the bodies.

        The group's quantities step at ``t``, the phase table is rebuilt
        around the new separation, and the mean anomaly jumps so the
        accumulated phase carries on from ``M`` rather than from whatever
        the new grid gives at the event.  The barycentre is translated by
        ``shift``, which is what a mass step does to it.

        Parameters
        ----------
        group : Group
            The group whose orbit changes.
        t : float
            Simulation time of the change.
        a, e, w : float
            New semi-major axis, eccentricity and argument of periapsis.
        M : float
            Mean anomaly at the event, on the new orbit.
        shift : ndarray
            Displacement of the group's barycentre, shape ``(3,)``.

        Raises
        ------
        ValueError
            If rebuilding the phase table changed the orbit *before* the
            event, which would silently move every frame already drawn.
        """
        self.sep = self.sep.then(t, a)
        self.ecc = self.ecc.then(t, e)
        self.periapsis = self.periapsis.then(t, w)

        # The mean motion after the event depends on the new separation,
        # so the grid has to be rebuilt before the jump is measured
        # against it.  ``k`` is deliberately left alone: it was fixed when
        # the animation was built, and rescaling it here would move every
        # frame before the event.
        before = self.phase.copy()
        self.rebuild()
        # The jump below only keeps the bodies in place if the table is
        # unchanged up to the event.  That holds because ``then`` is a
        # step, but nothing else enforces it.
        s = float(self.s_at(t))
        i = int(np.searchsorted(self.system.s_grid, s))
        if not np.allclose(self.phase[:i], before[:i]):
            raise ValueError("rebuilding the phase changed the orbit before the event")

        accumulated = self.phase0 + self.k * float(np.interp(s, self.system.s_grid, self.phase))
        self.phase_jump = Quantity.step(t, 0.0, float(M) - accumulated)

        # A mass step translates the pair by (f' - f) * rel, so the
        # group's centre has to move by the same amount or the bodies
        # teleport.
        group.offset = lambda tt: np.where((np.asarray(tt, dtype=float) < t)[..., None], 0.0, shift)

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
        a = np.maximum(np.asarray(self.sep(t), dtype=float), 1e-30)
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
        M = self.phase0 + self.k * np.interp(s, self.system.s_grid, self.phase)
        return M + np.asarray(self.phase_jump(t), dtype=float)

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
        sep = np.asarray(self.sep(t), dtype=float)
        log_map = getattr(system, "log_map", None)
        return [np.asarray(log_map(sep), dtype=float) if log_map is not None else sep]

    def place(self, group, ctx):
        a, b = group.children()
        el = self.elements(group, ctx.t)
        M = self.mean_anomaly(ctx.s, ctx.t)
        rel = kepler_position(el["a"], el["e"], el["w"], M, self.direction)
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
        g : Group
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
        a_node, b_node = g.children()
        ma, mb = a_node.mass_at(t), b_node.mass_at(t)
        total = np.maximum(ma + mb, 1e-30)
        a = np.asarray(self.sep(t), dtype=float)
        log_map = getattr(self.system, "log_map", None)
        if log_map is not None:
            a = np.asarray(log_map(a), dtype=float)
        return dict(
            a=a,
            e=np.clip(np.asarray(self.ecc(t), dtype=float), 0.0, 0.99),
            wa=np.asarray(mb / total, dtype=float),  # a's displacement = wa * relative vector
            wb=np.asarray(ma / total, dtype=float),  # b's displacement = -wb * relative vector
            w=np.asarray(self.periapsis(t), dtype=float),  # argument of periapsis
        )

    def orbit_state(self, g, s):
        """Orbital elements and instantaneous state of a group at progress ``s``.

        Parameters
        ----------
        g : Group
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
            theta=el["w"] + self.direction * nu,
        )

    def orbit_curve(self, g, s: float, n: int = 200):
        """Instantaneous orbit of a group's two children about its barycentre.

        Parameters
        ----------
        g : Group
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
        th = el["w"] + self.direction * nu
        rel = r[:, None] * np.stack([np.cos(th), np.sin(th), np.zeros_like(th)], axis=-1)
        return centre + el["wa"] * rel, centre - el["wb"] * rel


def mass_loss(placement, group, ev):
    """Keep a binary's bodies in place when one of them loses mass.

    The response to a :class:`~astronim.events.supernova.Supernova`,
    registered in the user's script::

        binary = OrbitGroup(star, companion, sep=3.0).respond_to(boom, mass_loss)

    The orbit changes shape around the bodies rather than teleporting
    them onto a new ellipse.  The barycentre does **not** stay put: a
    mass step moves it by ``(f' - f) * rel``, which is what the physics
    does -- the ejecta carry momentum away.

    Parameters
    ----------
    placement : OrbitPlacement
        The placement that prepares ``group``.
    group : Group
        The orbit to reshape.
    ev : Supernova
        The event that triggered this.
    """
    t = ev.t
    el = placement.elements(group, t)
    M0 = float(placement.mean_anomaly(float(placement.s_at(t)), t))
    a_node, b_node = group.children()
    comp = b_node if a_node is ev.star else a_node
    m_comp = float(comp.mass_at(t))
    m_total = ev.mass_before + m_comp
    new = drawn_orbit(
        float(el["a"]),
        float(el["e"]),
        float(el["w"]),
        M0,
        m_total,
        ev.mass_before - ev.mass,
    )
    f0, f1 = m_comp / m_total, m_comp / (ev.mass + m_comp)
    rel0 = np.asarray(kepler_position(el["a"], el["e"], el["w"], M0, placement.direction), dtype=float)
    placement.reshape(group, t, a=new.a, e=new.e, w=new.w, M=new.M, shift=(f0 - f1) * rel0)

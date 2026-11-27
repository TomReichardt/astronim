"""Orbit-specific tree nodes (no manim dependency).

This module provides the orbit-flavoured placements and groups built on
the generic tree in :mod:`astronim.nodes`:

- :class:`OrbitPlacement` — two sub-trees orbiting their common centre
  of mass with genuine Kepler motion.
- :class:`OrbitGroup` — a :class:`~astronim.nodes.Group` whose two
  children orbit each other (sets :class:`OrbitPlacement`).
- :class:`ConcentricGroup` — a :class:`~astronim.nodes.Group` that
  places all its children (a central body and its rings) at the same
  centre (visual only).

The generic tree nodes (:class:`~astronim.nodes.Node`,
:class:`~astronim.nodes.Group`, :class:`~astronim.nodes.Switch`,
:class:`~astronim.nodes.Placement`) live in :mod:`astronim.nodes`.
"""

import numpy as np

from ..nodes import Group, Node, Placement
from ..quantities import as_quantity
from .kepler import TWO_PI, solve_kepler, true_anomaly
from .speed import RawScale

G_AU_MSUN_YR = 4.0 * np.pi**2  # G in AU^3 / (Msun yr^2)

__all__ = ["OrbitGroup", "ConcentricGroup", "OrbitPlacement", "ConcentricPlacement", "G_AU_MSUN_YR"]


class OrbitPlacement(Placement):
    """Two sub-trees orbiting their common centre of mass (Kepler).

    Parameters
    ----------
    sep : number, table, callable, or Quantity
        Semi-major axis of the relative orbit, in physical units.  When
        the system is built with ``log=True`` this axis is log-compressed
        before the Kepler solve, so the orbit stays a true ellipse.
    ecc : number or Quantity, optional
        Eccentricity, ``0 <= e < 1`` (0 = circular; values above 0.99 are
        capped at 0.99).  The motion obeys Kepler's laws: the mean anomaly
        advances steadily and the bodies are solved onto the ellipse from it,
        so they sweep equal areas in equal times, are fastest at periapsis
        and slowest at apoapsis, and the lighter body moves faster in
        proportion.
    phase : float, optional
        Mean anomaly at progress 0 (radians): 0 starts at periapsis, pi at
        apoapsis.
    periapsis : number or Quantity, optional
        Argument of periapsis (radians), i.e. the orientation of the
        ellipse.  A Quantity makes the orbit precess.
    direction : int, optional
        ``+1`` counter-clockwise, ``-1`` clockwise.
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
        self.G = float(G)
        self.clock = clock
        self.speed = speed if speed is not None else RawScale(1.0)
        #: Accumulated phase on the system's ``s_grid``, and the constant
        #: that scales it to the animation.  Both are filled in by
        #: :meth:`prepare`.
        self._phase = None
        self._k = None

    # -- global precomputation --------------------------------------------
    def prepare(self, system, group):
        """Accumulate this orbit's phase over the whole animation.

        The mean anomaly is the integral of the mean motion, so it cannot
        be derived from one frame: it needs the whole time grid.  That is
        the only reason a placement has a build-time hook at all.

        Parameters
        ----------
        system : System
            The system this placement belongs to.
        group : OrbitGroup
            The group this placement positions.
        """
        self.system = system
        self.group = group
        self.recompute_phase()
        self._k = None

    @property
    def k(self):
        """The constant that scales accumulated phase to the animation.

        Computed on first use rather than in :meth:`prepare`, because a
        speed policy reads the *reference* group's phase grid, and that
        group may be prepared after this one.
        """
        if self._k is None:
            self._k = float(self.speed.factor(self.system))
        return self._k

    def recompute_phase(self):
        """Rebuild the phase grid from the group's current quantities.

        Called by :meth:`prepare`, and again by an event that changes a
        group's separation part-way through the animation (the mean
        motion after the event depends on the new separation).
        """
        system = self.system
        gamma = float(getattr(self.speed, "gamma", 1.0))
        # screen clock integrates the rate over progress, simulation clock over simulation time
        dx = np.diff(system.s_grid if self.clock == "screen" else system.t_grid)
        M = np.maximum(self.group.mass_at(system.t_grid), 1e-30)
        a = np.maximum(self.group.sep(system.t_grid), 1e-30)
        n = np.sqrt(self.G * M / a**3) ** gamma
        self._phase = np.concatenate([[0.0], np.cumsum(0.5 * (n[1:] + n[:-1]) * dx)])

    def phase_grid(self):
        """Unscaled accumulated phase on the system's ``s_grid``.

        Returns
        -------
        ndarray
            The accumulated phase at each sample of ``s_grid``.
        """
        return self._phase

    def mean_anomaly(self, s):
        """Mean anomaly at progress ``s``.

        Parameters
        ----------
        s : array_like
            Animation progress value(s).

        Returns
        -------
        ndarray
            The mean anomaly (accumulated, not wrapped).
        """
        M = self.phase0 + self.k * np.interp(s, self.system.s_grid, self._phase)
        jump = getattr(self.group, "phase_jump", None)
        if jump is not None:
            M = M + np.asarray(jump(self.system.time_map(s)), dtype=float)
        return M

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
        return float(self.k * np.interp(s, self.system.s_grid, self._phase) / TWO_PI)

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
        scaled = self.k * self._phase
        target = self.k * np.interp(s, self.system.s_grid, self._phase) - TWO_PI * n_orbits
        return np.interp(target, scaled, self.system.s_grid)

    def place(self, group, ctx):
        a, b = group.children()
        el = self.elements(group, ctx.s, ctx.t)
        rel = self.rel_vector(group, el)
        ctx.place(a, ctx.c + el["wa"][..., None] * rel)
        ctx.place(b, ctx.c - el["wb"][..., None] * rel)

    # -- geometry ---------------------------------------------------------
    def elements(self, g, s, t):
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
        log_map = getattr(self.system, "log_map", None)
        if log_map is not None:
            a = np.asarray(log_map(a), dtype=float)
        return dict(
            a=a,
            e=np.clip(np.asarray(g.ecc(t), dtype=float), 0.0, 0.99),
            wa=np.asarray(mb / M, dtype=float),  # a's displacement = wa * relative vector
            wb=np.asarray(ma / M, dtype=float),  # b's displacement = -wb * relative vector
            M=np.asarray(self.mean_anomaly(s), dtype=float),
            w=np.asarray(g.periapsis(t), dtype=float),  # argument of periapsis
        )

    def rel_vector(self, g, el):
        """Relative position vector (child a - child b) in system units.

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
        el = self.elements(g, s, t)
        centre = self.system.evaluate(s).pos[g]
        E = np.linspace(0.0, TWO_PI, n)
        nu = true_anomaly(E, el["e"])
        r = el["a"] * (1.0 - el["e"] * np.cos(E))
        th = el["w"] + g.direction * nu
        rel = r[:, None] * np.stack([np.cos(th), np.sin(th), np.zeros_like(th)], axis=-1)
        return centre + el["wa"] * rel, centre - el["wb"] * rel


class OrbitGroup(Group):
    """Two sub-trees orbiting their common centre of mass.

    Parameters
    ----------
    a, b : Node
        The two sub-trees that orbit each other.
    sep : number, table, callable, or Quantity
        Semi-major axis of the relative orbit, in physical units.  When
        the system is built with ``log=True`` this axis is log-compressed
        before the Kepler solve, so the orbit stays a true ellipse.
    ecc : number or Quantity, optional
        Eccentricity, ``0 <= e < 1`` (0 = circular; values above 0.99 are
        capped at 0.99).  The motion obeys Kepler's laws: the mean anomaly
        advances steadily and the bodies are solved onto the ellipse from it,
        so they sweep equal areas in equal times, are fastest at periapsis
        and slowest at apoapsis, and the lighter body moves faster in
        proportion.
    phase : float, optional
        Mean anomaly at progress 0 (radians): 0 starts at periapsis, pi at
        apoapsis.
    periapsis : number or Quantity, optional
        Argument of periapsis (radians), i.e. the orientation of the
        ellipse.  A Quantity makes the orbit precess.
    direction : int, optional
        ``+1`` counter-clockwise, ``-1`` clockwise.
    name : str, optional
        Name for the group (defaults to ``"(a.name+b.name)"``).

    Notes
    -----
    Use :meth:`from_peri_apo` if your simulation gives periapsis and
    apoapsis distances rather than semi-major axis and eccentricity.

    The separation is divided between the two children in proportion to
    their **live** masses, so the group's barycentre stays at the
    placement centre and the bodies move as the masses change.  That
    keeps nested systems well behaved: a group's centre is always its
    own barycentre, whatever its children are doing.

    :attr:`phase_jump` is added to the mean anomaly.  It exists so an
    event can change the orbit's shape without teleporting the bodies:
    when ``sep``, ``ecc`` or ``periapsis`` jump, the mean anomaly has to
    jump with them to keep the current position on the new ellipse.  See
    :class:`~astronim.events.Supernova`.
    """

    def __init__(
        self,
        a: "Node",
        b: "Node",
        sep,
        *,
        ecc=0.0,
        phase: float = 0.0,
        periapsis=0.0,
        direction: int = 1,
        G: float = G_AU_MSUN_YR,
        clock: str = "screen",
        speed=None,
        name: str | None = None,
    ):
        self.a, self.b = a, b
        self.sep = as_quantity(sep)
        self.ecc = as_quantity(ecc)
        self.phase0 = float(phase)
        self.periapsis = as_quantity(periapsis)
        self.direction = direction
        #: Extra mean anomaly, added on top of the accumulated phase.  An
        #: event sets this to keep the bodies in place when the orbit's
        #: shape changes (see :class:`~astronim.events.Supernova`).
        self.phase_jump = as_quantity(0.0)
        super().__init__(
            (a, b),
            placement=OrbitPlacement(
                sep,
                ecc=ecc,
                phase=phase,
                periapsis=periapsis,
                direction=direction,
                G=G,
                clock=clock,
                speed=speed,
            ),
            name=name or f"({a.name}+{b.name})",
        )

    def describe(self, t) -> str:
        """Show the semi-major axis and eccentricity in :func:`tree_str`."""
        return f"  a={float(self.sep(t)):.4g} e={float(self.ecc(t)):.2f}"

    def build_artists(self):
        """An orbit is drawn as its path, its barycentre, and its children's trails.

        The trails belong here rather than to the children because a
        trail is a property of the *orbit*: it covers the last few
        visual orbits of this group, which only the group knows.  A
        child that is itself a group contributes its own trails in turn,
        so nesting works without anything having to walk the tree.

        Returns
        -------
        list of Artist
            An :class:`~astronim.render.OrbitGuideArtist`, a
            :class:`~astronim.render.BarycentreArtist`, and a
            :class:`~astronim.render.TrailArtist` per child.
        """
        from ..render.artists import BarycentreArtist, OrbitGuideArtist, TrailArtist

        out = [OrbitGuideArtist(self), BarycentreArtist(self)]
        out.extend(TrailArtist(child, orbits=(self, 0.85)) for child in (self.a, self.b))
        return out

    @classmethod
    def from_peri_apo(cls, a: "Node", b: "Node", peri, apo, **kwargs):
        """Build a group from periapsis and apoapsis distances.

        Sets ``sep = (peri + apo) / 2`` and ``ecc = (apo - peri) / (apo + peri)``.

        Parameters
        ----------
        a, b : Node
            The two sub-trees that orbit each other.
        peri, apo : number, table, callable, or Quantity
            Periapsis and apoapsis distances of the relative orbit.
        **kwargs
            Passed through to :meth:`__init__` (``phase``, ``periapsis``,
            ``direction``, ``name``).

        Returns
        -------
        OrbitGroup
            The constructed group.

        Raises
        ------
        TypeError
            If ``sep`` or ``ecc`` are also supplied in ``kwargs``.
        ValueError
            If scalar ``peri`` and ``apo`` do not satisfy ``0 < peri <= apo``.
        """
        if "sep" in kwargs or "ecc" in kwargs:
            raise TypeError("from_peri_apo sets sep and ecc itself")
        if np.isscalar(peri) and np.isscalar(apo) and not (0 < peri <= apo):
            raise ValueError("need 0 < peri <= apo")
        p, q = as_quantity(peri), as_quantity(apo)
        return cls(a, b, sep=(p + q) / 2.0, ecc=(q - p) / (q + p), **kwargs)


class ConcentricGroup(Group):
    """A central body with concentric rings around it (e.g. planetary rings).

    All children are placed at the group's barycentre: the central
    body sits at the centre and each :class:`~astronim.bodies.Ring`
    is drawn as a filled annulus around it by a
    :class:`~astronim.render.RingArtist`.  Multiple rings on the same
    parent show gaps (e.g. Saturn's Cassini division).

    Parameters
    ----------
    children : sequence of Node
        The central body followed by any number of
        :class:`~astronim.bodies.Ring` nodes.
    name : str, optional
        Name for the group.
    """

    def __init__(self, children, *, name=None):
        super().__init__(
            tuple(children),
            placement=ConcentricPlacement(),
            name=name or "concentric(" + "+".join(c.name for c in children) + ")",
        )


class ConcentricPlacement(Placement):
    """Place all children at the group's barycentre (visual only).

    The central body is placed at the group's barycentre; the ring
    bands are drawn by a :class:`~astronim.render.RingArtist` and do
    not move.
    """

    def place(self, group, ctx):
        for child in group.children():
            ctx.place(child, ctx.c)

"""Hierarchical orbital model evaluation (no manim dependency).

A system is a tree.  Leaves are :class:`~astronim.bodies.Body`
objects (anything with a mass and visual properties).  Internal nodes are
either :class:`~astronim.orbit.group.Group` (two sub-trees
orbiting their common centre of mass) or
:class:`~astronim.orbit.group.Switch` (different sub-trees at
different simulation times).

:class:`OrbitSystem` ties a tree to a :class:`TimeMap` and a speed policy
and evaluates the whole thing at any animation progress ``s``, returning a
:class:`Frame` of positions and styled properties.  Orbits are prescribed
Kepler ellipses (not an N-body integration): each group's mean anomaly
accumulates its (optionally compressed) mean motion, so orbits widen,
shrink and speed up or slow down as the masses and separations in your
simulation output change.
"""

from dataclasses import dataclass

import numpy as np

from ..bodies import Body
from .group import Group, Node, Switch
from .kepler import TWO_PI, solve_kepler, true_anomaly
from .scaling import auto_scale
from .speed import RawScale
from .timemap import TimeMap

G_AU_MSUN_YR = 4.0 * np.pi**2  # G in AU^3 / (Msun yr^2)

__all__ = ["OrbitSystem", "Frame", "G_AU_MSUN_YR"]


# ----------------------------------------------------------------------------
# Evaluated state
# ----------------------------------------------------------------------------
@dataclass
class Frame:
    """The system at one progress value (or an array of them).

    Attributes
    ----------
    system : OrbitSystem
        The system that produced this frame.
    s : ndarray
        Animation progress value(s).
    t : ndarray
        Simulation time(s) corresponding to ``s``.
    pos : dict
        Node -> ``(..., 3)`` scene position (bodies, groups' barycentres,
        switches).
    active : dict
        Node -> ``(...)`` bool; False for nodes in an inactive Switch stage.
    radius : dict
        Body -> ``(...)`` scene radius (after ``radius_map``).
    props : dict
        Body -> ``{name: value}``; ``'color'`` is ``(..., 3)`` RGB, the
        rest scalar.
    """

    system: "OrbitSystem"
    s: np.ndarray
    t: np.ndarray
    pos: dict
    active: dict
    radius: dict
    props: dict


# ----------------------------------------------------------------------------
# OrbitSystem
# ----------------------------------------------------------------------------
class OrbitSystem:
    """A hierarchy plus the maps that turn it into an animation.

    Parameters
    ----------
    root : Node
        Top node (usually a Group).
    time_map : TimeMap
        Mapping from animation progress to simulation time.
    speed : speed policy, optional
        ``FixedOrbits``, ``FixedPeriod``, or ``RawScale``.
    G : float, optional
        Gravitational constant in your units (default AU^3/Msun/yr^2, so
        masses in Msun, separations in AU, times in yr).
    sep_map : callable, optional
        Physical separation -> scene units (e.g. ``lambda a: np.log10(1+a)``).
    radius_map : callable, optional
        Physical radius -> scene units.
    clock : str, optional
        What orbital phase is accumulated against:

        * ``"screen"`` (default): a group's visual angular rate depends only
          on its *current* masses/separation, so slowing the evolution down
          with the TimeMap does not slow the orbits.  Orbits keep turning
          while masses and separations change, so the changes read as smooth
          deformations.
        * ``"simulation"``: phase is the integral of the mean motion over
          simulation time, so slow-motion phases freeze the orbits.
    n_samples : int, optional
        Number of samples on the internal progress grid.

    Attributes
    ----------
    nodes : list of Node
        All nodes in the tree (depth-first).
    bodies : list of Body
        All leaf bodies.
    groups : list of Group
        All groups.
    switches : list of Switch
        All switches.
    """

    def __init__(
        self,
        root: Node,
        time_map: TimeMap,
        speed=None,
        *,
        G: float = G_AU_MSUN_YR,
        sep_map=None,
        radius_map=None,
        clock: str = "screen",
        n_samples: int = 20001,
    ):
        if clock not in ("screen", "simulation"):
            raise ValueError("clock must be 'screen' or 'simulation'")
        self.clock = clock
        self.root, self.time_map, self.G = root, time_map, float(G)
        self.sep_map = sep_map
        self.radius_map = radius_map

        self.nodes = list(root.walk())
        names = [n.name for n in self.nodes]
        if len(set(names)) != len(names):
            dup = sorted({n for n in names if names.count(n) > 1})
            raise ValueError(f"node names must be unique; duplicated: {dup}")
        if len({id(n) for n in self.nodes}) != len(self.nodes):
            raise ValueError("a node appears twice in the tree")
        self.bodies = [n for n in self.nodes if isinstance(n, Body)]
        self.groups = [n for n in self.nodes if isinstance(n, Group)]
        self.switches = [n for n in self.nodes if isinstance(n, Switch)]
        self._by_name = {n.name: n for n in self.nodes}
        self.parent = {}
        for n in self.nodes:
            for c in n.children():
                self.parent[c] = n

        self.s_grid = np.linspace(0.0, 1.0, n_samples)
        self.t_grid = self.time_map(self.s_grid)

        # If no maps were given, auto-scale from the system's own physical
        # extent so the whole system fits the frame and bodies stay visible
        # but small relative to their orbits.
        self.sep_map, self.radius_map = auto_scale(self, self.sep_map, self.radius_map)

        self.speed = speed if speed is not None else RawScale(1.0)
        gamma = float(getattr(self.speed, "gamma", 1.0))
        self._phase = {}
        # screen clock integrates the rate over progress, simulation clock over simulation time
        dx = np.diff(self.s_grid if clock == "screen" else self.t_grid)
        for g in self.groups:
            M = np.maximum(g.mass_at(self.t_grid), 1e-30)
            a = np.maximum(g.sep(self.t_grid), 1e-30)
            n = np.sqrt(self.G * M / a**3) ** gamma
            self._phase[g] = np.concatenate([[0.0], np.cumsum(0.5 * (n[1:] + n[:-1]) * dx)])
        self.k = float(self.speed.factor(self))

    # -- lookup -----------------------------------------------------------
    def find(self, name: str) -> Node:
        """Look up a node by name.

        Parameters
        ----------
        name : str
            The node's unique name.

        Returns
        -------
        Node
            The matching node.
        """
        return self._by_name[name]

    def resolve(self, ref) -> Node:
        """Resolve a node reference (name or node) to a node.

        Parameters
        ----------
        ref : str or Node
            A node name or a node object.

        Returns
        -------
        Node
            The resolved node.
        """
        return self.find(ref) if isinstance(ref, str) else ref

    def host_group(self, node):
        """Nearest enclosing Group of ``node`` (skipping Switches).

        Parameters
        ----------
        node : Node
            The node to look up.

        Returns
        -------
        Group or None
            The nearest enclosing group, or None if there is none.
        """
        p = self.parent.get(node)
        while p is not None and not isinstance(p, Group):
            p = self.parent.get(p)
        return p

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
        return self._phase[self.resolve(group)]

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
        g = self.resolve(group)
        return g.phase0 + self.k * np.interp(s, self.s_grid, self._phase[g])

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
        g = self.resolve(group)
        return float(self.k * np.interp(s, self.s_grid, self._phase[g]) / TWO_PI)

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
        g = self.resolve(group)
        scaled = self.k * self._phase[g]
        target = self.k * np.interp(s, self.s_grid, self._phase[g]) - TWO_PI * n_orbits
        return np.interp(target, scaled, self.s_grid)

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
        return self.time_map.inverse(t)

    # -- evaluation -------------------------------------------------------
    def _elements(self, g: Group, s, t):
        ma, mb = g.a.mass_at(t), g.b.mass_at(t)
        M = np.maximum(ma + mb, 1e-30)
        return dict(
            a=np.asarray(self.sep_map(g.sep(t)), dtype=float),
            e=np.clip(np.asarray(g.ecc(t), dtype=float), 0.0, 0.99),
            wa=np.asarray(mb / M, dtype=float),  # a's displacement = wa * relative vector
            wb=np.asarray(ma / M, dtype=float),  # b's displacement = -wb * relative vector
            M=np.asarray(self.mean_anomaly(g, s), dtype=float),
            w=np.asarray(g.periapsis(t), dtype=float),  # argument of periapsis
        )

    def _rel_vector(self, g: Group, el):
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
            With keys ``a`` (semi-major axis in scene units), ``e``
            (eccentricity), ``M`` (mean anomaly, accumulated, not wrapped),
            ``E`` (eccentric anomaly), ``nu`` (true anomaly), ``r``
            (separation in scene units), and ``theta`` (direction angle of
            (child a - child b) on screen).
        """
        g = self.resolve(group)
        s = np.asarray(s, dtype=float)
        t = self.time_map(s)
        el = self._elements(g, s, t)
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

    def _place(self, node, c, active, s, t, pos, act):
        pos[node], act[node] = c, active
        if isinstance(node, Group):
            el = self._elements(node, s, t)
            rel = self._rel_vector(node, el)
            self._place(node.a, c + el["wa"][..., None] * rel, active, s, t, pos, act)
            self._place(node.b, c - el["wb"][..., None] * rel, active, s, t, pos, act)
        elif isinstance(node, Switch):
            for i, st in enumerate(node.stages):
                self._place(st, c, active & node.stage_active(i, t), s, t, pos, act)

    def evaluate(self, s, with_props: bool = True) -> Frame:
        """Evaluate the system at progress ``s``.

        Parameters
        ----------
        s : float or array_like
            Animation progress value(s) (scalar, or array for many samples at
            once).
        with_props : bool, optional
            If False, skip radii and body properties (``frame.radius`` and
            ``frame.props`` come back empty), which is much cheaper when you
            only need positions, e.g. to sample a path.

        Returns
        -------
        Frame
            The evaluated frame.
        """
        s = np.asarray(s, dtype=float)
        t = self.time_map(s)
        pos, act = {}, {}
        self._place(self.root, np.zeros(s.shape + (3,)), np.ones(s.shape, dtype=bool), s, t, pos, act)
        if not with_props:
            return Frame(self, s, t, pos, act, {}, {})
        radius = {b: np.asarray(self.radius_map(b.props["radius"](t)), dtype=float) for b in self.bodies}
        props = {b: {k: v(t) for k, v in b.props.items()} for b in self.bodies}
        return Frame(self, s, t, pos, act, radius, props)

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
        g = self.resolve(group)
        s = np.asarray(s, dtype=float)
        if s.ndim != 0:
            raise ValueError("orbit_curve takes a scalar progress")
        t = self.time_map(s)
        el = self._elements(g, s, t)
        centre = self.evaluate(s).pos[g]
        E = np.linspace(0.0, TWO_PI, n)
        nu = true_anomaly(E, el["e"])
        r = el["a"] * (1.0 - el["e"] * np.cos(E))
        th = el["w"] + g.direction * nu
        rel = r[:, None] * np.stack([np.cos(th), np.sin(th), np.zeros_like(th)], axis=-1)
        return centre + el["wa"] * rel, centre - el["wb"] * rel

    # -- diagnostics (delegated to orbit.diagnostics) ---------------------
    def check_layout(self, n: int = 2000, tol: float = 0.0, verbose: bool = True):
        """Warn where a group's orbit is too small for its children to clear each other.

        Parameters
        ----------
        n : int, optional
            Number of progress samples to check.
        tol : float, optional
            Minimum allowed clearance in scene units.
        verbose : bool, optional
            If True, print the issues.

        Returns
        -------
        list of str
            Human-readable issue descriptions.

        Notes
        -----
        Fix by adjusting ``sep_map`` / ``radius_map`` (e.g. compress radii
        more than separations).
        """
        from .diagnostics import check_layout

        return check_layout(self, n=n, tol=tol, verbose=verbose)

    def check_motion(self, run_time: float, fps: int = 30, max_rad_per_frame: float = 1.0, verbose: bool = True):
        """Report orbits per group and the fastest rotation per frame.

        The rotation measured is the true on-screen angular step of the
        relative orbit, so for an eccentric orbit it includes the speed-up at
        periapsis.  Rotation above ~1 rad/frame looks like strobing/aliasing.

        Parameters
        ----------
        run_time : float
            Animation run time in seconds.
        fps : int, optional
            Frames per second.
        max_rad_per_frame : float, optional
            Threshold above which a group is flagged as too fast.
        verbose : bool, optional
            If True, print the report.

        Returns
        -------
        list of dict
            One row per group with keys ``group``, ``orbits``,
            ``max_rad_per_frame``, ``ok``.

        Notes
        -----
        Reduce ``gamma`` or the orbit count, or pick a faster-moving
        reference.
        """
        from .diagnostics import check_motion

        return check_motion(self, run_time, fps=fps, max_rad_per_frame=max_rad_per_frame, verbose=verbose)

    def tree_str(self, s: float = 0.0) -> str:
        """Indented outline of the hierarchy with masses at progress ``s``.

        Parameters
        ----------
        s : float, optional
            Animation progress at which to evaluate masses.

        Returns
        -------
        str
            The indented tree outline.
        """
        from .diagnostics import tree_str

        return tree_str(self, s=s)

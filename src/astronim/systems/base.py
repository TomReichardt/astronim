"""Base system: a tree of bodies plus time, scaling and evaluation.

A :class:`System` is the common foundation for any animated
astrophysical scene.  It owns:

  * the tree of :class:`~astronim.orbit.group.Node` objects
    (bodies, groups, switches),
  * the :class:`~astronim.orbit.timemap.TimeMap` that maps animation
    progress to simulation time,
  * the physical -> scene scaling maps (``sep_map`` / ``radius_map``),
  * the :class:`Frame` evaluation contract.

Concrete mechanics (e.g. :class:`~astronim.systems.orbit.OrbitMechanics`)
provide the physics; this keeps the tree, time and scaling logic in one
place so that non-Kepler systems (an asteroid belt, a planetary ring, a
mass-transfer stream, ...) can reuse it without reimplementing the
common machinery.
"""

from dataclasses import dataclass

import numpy as np

from ..bodies import Body
from ..nodes import Group, Node, Switch
from ..orbit.scaling import auto_scale, fit_to_frame
from ..orbit.timemap import TimeMap
from .mechanics import for_placement

__all__ = ["System", "Frame"]


# ----------------------------------------------------------------------------
# Evaluated state
# ----------------------------------------------------------------------------
@dataclass
class Frame:
    """The system at one progress value (or an array of them).

    Attributes
    ----------
    system : System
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
    camera : object or None
        Optional camera used to project 3D positions to 2D (set by the
        render layer; ``None`` means the default top-down view).
    """

    system: "System"
    s: np.ndarray
    t: np.ndarray
    pos: dict
    active: dict
    radius: dict
    props: dict
    camera: object = None


# ----------------------------------------------------------------------------
# System
# ----------------------------------------------------------------------------
class System:
    """A tree of bodies plus the maps that turn it into an animation.

    Parameters
    ----------
    root : Node
        Top node (usually a Group).
    time_map : TimeMap
        Mapping from animation progress to simulation time.
    speed : speed policy, optional
        How fast objects move relative to the animation time.  For
        example ``FixedOrbits("binary", 10)`` makes the reference
        group complete 10 orbits over the whole animation.  This is
        applied to the orbital mechanics (any mechanics with a
        ``speed`` attribute); it is the usual way to set the pace of
        an animation.
    mechanics : dict or None, optional
        Placement type -> Mechanics.  If None (default), the needed
        mechanics are auto-detected from the placement types present in
        the tree (via the :data:`~astronim.systems.mechanics.PLACEMENT_MECHANICS`
        registry).  If supplied, these are used and merged with any
        auto-detected ones for placement types not already covered.
    sep_map : callable, optional
        Physical separation -> scene units (e.g. ``lambda a: np.log10(1+a)``).
    radius_map : callable, optional
        Physical radius -> scene units.
    n_samples : int, optional
        Number of samples on the internal progress grid.

    Attributes
    ----------
    nodes : list of Node
        All nodes in the tree (depth-first).
    mechanics : dict
        Placement type -> Mechanics (after auto-detection and merge).
    """

    def __init__(
        self,
        root: Node,
        time_map: TimeMap,
        *,
        speed=None,
        mechanics=None,
        sep_map=None,
        radius_map=None,
        n_samples: int = 20001,
    ):
        self.root, self.time_map = root, time_map
        self.speed = speed
        self.sep_map = sep_map
        self.radius_map = radius_map

        self.nodes = list(root.walk())
        names = [n.name for n in self.nodes]
        if len(set(names)) != len(names):
            dup = sorted({n for n in names if names.count(n) > 1})
            raise ValueError(f"node names must be unique; duplicated: {dup}")
        if len({id(n) for n in self.nodes}) != len(self.nodes):
            raise ValueError("a node appears twice in the tree")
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

        # Attach mechanics: auto-detect any placement types in the tree
        # that have a registered default, then merge with any supplied.
        self.mechanics = {}
        for n in self.nodes:
            p = getattr(n, "placement", None)
            if p is not None:
                cls = type(p)
                if cls not in self.mechanics and for_placement(cls) is not None:
                    self.mechanics[cls] = for_placement(cls)()
        if mechanics:
            for cls, m in mechanics.items():
                self.mechanics.setdefault(cls, m)
        # Apply the top-level speed policy to any mechanics that accept one.
        if self.speed is not None:
            for m in self.mechanics.values():
                if hasattr(m, "speed"):
                    m.speed = self.speed
        for m in self.mechanics.values():
            m.attach(self)

    # -- lookup -----------------------------------------------------------
    def nodes_of(self, cls):
        """All nodes that are instances of ``cls`` (or a subclass).

        This is the generic way to query the tree by node type, so
        ``System`` does not need a growing set of type-specific
        attributes (``bodies``, ``orbit_groups``, ...).  For example
        ``system.nodes_of(Body)`` returns every leaf body.

        Parameters
        ----------
        cls : type
            A node class (or tuple of classes).

        Returns
        -------
        list of Node
            The matching nodes, in tree (depth-first) order.
        """
        return [n for n in self.nodes if isinstance(n, cls)]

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

    def fit(self, frame=(14.222, 8.0), *, margin: float = 0.9):
        """Recompute ``sep_map`` / ``radius_map`` so the whole system fits ``frame``.

        This is the explicit version of the auto-scaling done in
        ``__init__``: it rebuilds the maps from the system's own
        physical extent so the largest orbit fits within the given frame
        (in scene units) with ``margin`` to spare.  Call it after
        changing the system, or to fit a different frame (e.g. a 3D
        camera's view).

        Parameters
        ----------
        frame : tuple of float, optional
            ``(width, height)`` of the frame in scene units.
        margin : float, optional
            Fraction of the frame half-height the largest orbit may occupy.

        Returns
        -------
        System
            ``self``, for chaining.
        """
        self.sep_map, self.radius_map = fit_to_frame(self, frame=frame, margin=margin)
        return self

    def mechanics_for(self, placement_type):
        """Return the mechanics serving a placement type.

        Parameters
        ----------
        placement_type : type
            A ``Placement`` subclass.

        Returns
        -------
        Mechanics or None
            The mechanics attached for ``placement_type``, or None if none
            is attached.
        """
        return self.mechanics.get(placement_type)

    # -- evaluation -------------------------------------------------------
    def _place(self, node, c, active, s, t, pos, act):
        """Fill scene positions for ``node`` and its subtree.

        ``c`` is the scene position of ``node``'s barycentre; ``pos`` and
        ``act`` are the output dicts being filled.  Internal nodes
        delegate to their placement strategy via ``place_children``;
        ``Switch`` nodes place each stage with its own active mask.

        Parameters
        ----------
        node : Node
            The node to place.
        c : ndarray
            Scene position of ``node``'s barycentre.
        active : ndarray
            Active mask for ``node``.
        s, t : ndarray
            Progress and simulation-time values.
        pos, act : dict
            Output dicts, filled in place.
        """
        pos[node], act[node] = c, active
        if isinstance(node, Switch):
            for i, st in enumerate(node.stages):
                self._place(st, c, active & node.stage_active(i, t), s, t, pos, act)
        else:
            node.place_children(self, c, active, s, t, pos, act)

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
        radius = {b: np.asarray(self.radius_map(b.props["radius"](t)), dtype=float) for b in self.nodes_of(Body)}
        props = {b: {k: v(t) for k, v in b.props.items()} for b in self.nodes_of(Body)}
        return Frame(self, s, t, pos, act, radius, props)

    # -- diagnostics (delegated to orbit.diagnostics) ---------------------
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
        from ..orbit.diagnostics import tree_str

        return tree_str(self, s=s)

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
        from ..orbit.diagnostics import check_layout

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
        from ..orbit.diagnostics import check_motion

        return check_motion(self, run_time, fps=fps, max_rad_per_frame=max_rad_per_frame, verbose=verbose)

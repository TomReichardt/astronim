"""Base system: a tree of bodies plus time, scaling and evaluation.

A :class:`System` is the common foundation for any animated
astrophysical scene.  It owns:

  * the tree of :class:`~astronim.orbit.group.Node` objects
    (bodies, groups, switches),
  * the :class:`~astronim.orbit.timemap.TimeMap` that maps animation
    progress to simulation time,
  * the physical -> scene scaling maps (``sep_map`` / ``radius_map``),
  * the :class:`Frame` evaluation contract.

Concrete subclasses (e.g. :class:`~astronim.systems.orbit.OrbitSystem`)
provide the actual evaluation rule by overriding :meth:`_place`, which
fills in scene positions for every node at a given progress.  This keeps
the tree, time and scaling logic in one place so that non-Kepler
systems (an asteroid belt, a planetary ring, a mass-transfer stream,
...) can reuse it without reimplementing the common machinery.
"""

from dataclasses import dataclass

import numpy as np

from ..bodies import Body
from ..nodes import Group, Node, Switch
from ..orbit.group import OrbitPlacement, RingGroup
from ..orbit.scaling import auto_scale
from ..orbit.timemap import TimeMap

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
    """

    system: "System"
    s: np.ndarray
    t: np.ndarray
    pos: dict
    active: dict
    radius: dict
    props: dict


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
        *,
        sep_map=None,
        radius_map=None,
        n_samples: int = 20001,
    ):
        self.root, self.time_map = root, time_map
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
        self.orbit_groups = [n for n in self.nodes if isinstance(getattr(n, "placement", None), OrbitPlacement)]
        self.ring_groups = [n for n in self.nodes if isinstance(n, RingGroup)]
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
    def _place(self, node, c, active, s, t, pos, act):
        """Fill scene positions for ``node`` and its subtree.

        Subclasses override this to implement their evaluation rule.  ``c``
        is the scene position of ``node``'s barycentre; ``pos`` and ``act``
        are the output dicts being filled.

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
        raise NotImplementedError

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

"""Hierarchical tree nodes (no manim dependency).

This module provides the composable building blocks for a hierarchical
system, mirroring the robust model from ``orbitviz`` but written in this
package's style.

- :class:`Body` (in :mod:`astronim.bodies`) is a leaf.
- :class:`Group` is a generic internal node: it has children and a
  *placement* strategy that decides how those children are positioned and
  moved relative to the group.
- :class:`OrbitGroup` is a :class:`Group` whose two children orbit their
  common centre of mass with genuine Kepler motion.
- :class:`RingGroup` is a :class:`Group` whose children are arranged in a
  ring around a parent body.
- :class:`Switch` is an internal node: different sub-trees in different
  eras (e.g. a binary that merges into one star).

Groups nest to any depth, so ``OrbitGroup(OrbitGroup(star, planet), star2)``
makes the star+planet pair orbit the binary's barycentre.
"""

import numpy as np

from ..quantities import as_quantity

__all__ = ["Node", "Group", "OrbitGroup", "RingGroup", "Switch", "Placement"]


class Node:
    """Base class for anything in the tree.

    Attributes
    ----------
    name : str
        Unique name of the node.
    """

    name: str

    def mass_at(self, t):
        """Total mass of the subtree at simulation time ``t``.

        Parameters
        ----------
        t : array_like
            Simulation time(s).

        Returns
        -------
        ndarray
            Mass(es) in the system's units.
        """
        raise NotImplementedError

    def children(self):
        """Direct child nodes of this node.

        Returns
        -------
        tuple of Node
            The child nodes (empty for a leaf).
        """
        return ()

    def walk(self):
        """Yield this node and all nodes below it (depth-first).

        Yields
        ------
        Node
            This node followed by every descendant.
        """
        yield self
        for c in self.children():
            yield from c.walk()

    def place_children(self, system, c, active, s, t, pos, act):
        """Place this node's children given the node's barycentre ``c``.

        The default (a leaf) does nothing.  Internal nodes delegate to
        their placement strategy.

        Parameters
        ----------
        system : System
            The system being evaluated.
        c : ndarray
            Scene position of this node's barycentre.
        active : ndarray
            Active mask for this node.
        s, t : ndarray
            Progress and simulation-time values.
        pos, act : dict
            Output dicts, filled in place.
        """
        return

    def __repr__(self):
        return f"{type(self).__name__}({self.name!r})"


class Placement:
    """Strategy that positions a group's children relative to the group.

    A :class:`Placement` encapsulates *how* a group's children are
    arranged and moved.  Concrete placements (e.g. :class:`OrbitPlacement`,
    :class:`RingPlacement`) implement :meth:`place`.
    """

    def place(self, group, system, c, active, s, t, pos, act):
        """Place ``group``'s children given the group's barycentre ``c``.

        Parameters
        ----------
        group : Group
            The group whose children to place.
        system : System
            The system being evaluated.
        c : ndarray
            Scene position of the group's barycentre.
        active : ndarray
            Active mask for the group.
        s, t : ndarray
            Progress and simulation-time values.
        pos, act : dict
            Output dicts, filled in place.
        """
        raise NotImplementedError


class Group(Node):
    """A generic internal node: children plus a placement strategy.

    Parameters
    ----------
    children : sequence of Node
        The child nodes.
    placement : Placement, optional
        Strategy that positions the children relative to this group.  If
        None, the children are placed at the group's own barycentre.
    name : str, optional
        Name for the group.

    Attributes
    ----------
    children : tuple of Node
        The child nodes.
    placement : Placement or None
        The placement strategy.
    """

    def __init__(self, children, *, placement=None, name=None):
        self._children = tuple(children)
        self.placement = placement
        self.name = name or "group(" + "+".join(c.name for c in self._children) + ")"

    def children(self):
        """Direct child nodes of this group.

        Returns
        -------
        tuple of Node
            The child nodes.
        """
        return self._children

    def mass_at(self, t):
        """Total mass of the subtree at simulation time ``t``.

        Parameters
        ----------
        t : array_like
            Simulation time(s).

        Returns
        -------
        ndarray
            Sum of the children's masses.
        """
        return sum(c.mass_at(t) for c in self._children)

    def place_children(self, system, c, active, s, t, pos, act):
        """Place children via this group's placement strategy.

        Parameters
        ----------
        system : System
            The system being evaluated.
        c : ndarray
            Scene position of this group's barycentre.
        active : ndarray
            Active mask for this group.
        s, t : ndarray
            Progress and simulation-time values.
        pos, act : dict
            Output dicts, filled in place.
        """
        if self.placement is not None:
            self.placement.place(self, system, c, active, s, t, pos, act)
        else:
            for child in self._children:
                system._place(child, c, active, s, t, pos, act)


class OrbitPlacement(Placement):
    """Two sub-trees orbiting their common centre of mass (Kepler).

    Parameters
    ----------
    sep : number, table, callable, or Quantity
        Semi-major axis of the relative orbit (physical units; mapped to
        scene units by ``OrbitSystem.sep_map``, which acts on the semi-major
        axis only: the orbit stays a true Kepler ellipse in scene space).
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
    ):
        if direction not in (1, -1):
            raise ValueError("direction must be +1 or -1")
        self.sep = as_quantity(sep)
        self.ecc = as_quantity(ecc)
        self.phase0 = float(phase)
        self.periapsis = as_quantity(periapsis)
        self.direction = direction

    def place(self, group, system, c, active, s, t, pos, act):
        a, b = group.children()
        el = system._elements(group, s, t)
        rel = system._rel_vector(group, el)
        system._place(a, c + el["wa"][..., None] * rel, active, s, t, pos, act)
        system._place(b, c - el["wb"][..., None] * rel, active, s, t, pos, act)


class OrbitGroup(Group):
    """Two sub-trees orbiting their common centre of mass.

    Parameters
    ----------
    a, b : Node
        The two sub-trees that orbit each other.
    sep : number, table, callable, or Quantity
        Semi-major axis of the relative orbit (physical units; mapped to
        scene units by ``OrbitSystem.sep_map``, which acts on the semi-major
        axis only: the orbit stays a true Kepler ellipse in scene space).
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
    """

    def __init__(
        self,
        a: Node,
        b: Node,
        sep,
        *,
        ecc=0.0,
        phase: float = 0.0,
        periapsis=0.0,
        direction: int = 1,
        name: str | None = None,
    ):
        self.a, self.b = a, b
        self.sep = as_quantity(sep)
        self.ecc = as_quantity(ecc)
        self.phase0 = float(phase)
        self.periapsis = as_quantity(periapsis)
        self.direction = direction
        super().__init__(
            (a, b),
            placement=OrbitPlacement(sep, ecc=ecc, phase=phase, periapsis=periapsis, direction=direction),
            name=name or f"({a.name}+{b.name})",
        )

    @classmethod
    def from_peri_apo(cls, a: Node, b: Node, peri, apo, **kwargs):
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


class RingPlacement(Placement):
    """A parent body with concentric ring bands around it (visual only).

    The parent is placed at the group's barycentre; the ring bands are
    drawn by a :class:`~astronim.render.RingArtist` and do not move.
    """

    def place(self, group, system, c, active, s, t, pos, act):
        for child in group.children():
            system._place(child, c, active, s, t, pos, act)


class RingGroup(Group):
    """A parent body with concentric ring bands around it (e.g. planetary rings).

    The ring is a continuous visual annulus (drawn by a
    :class:`~astronim.render.RingArtist`), not a set of discrete bodies.
    Multiple bands on the same parent show gaps (e.g. Saturn's Cassini
    division).

    Parameters
    ----------
    parent : Node
        The central body (placed at the group's barycentre).
    bands : sequence of dict
        Each dict has ``inner`` and ``outer`` (physical radii), ``color``
        and ``opacity``.  Multiple bands show gaps.
    name : str, optional
        Name for the group.
    """

    def __init__(self, parent, bands, *, name=None):
        self.parent = parent
        self.bands = list(bands)
        super().__init__(
            (parent,),
            placement=RingPlacement(),
            name=name or f"ring({parent.name})",
        )


class Switch(Node):
    """Different sub-trees in different eras.

    ``stages[i]`` is shown for ``times[i-1] <= t < times[i]`` (simulation
    time).  All stages are placed at the same centre, so give them
    continuous total mass.

    Parameters
    ----------
    stages : list of Node
        The sub-trees to show in each era.
    times : list of float
        ``len(stages) - 1`` increasing switch times.
    name : str, optional
        Name for the switch.
    """

    def __init__(self, stages, times, name: str | None = None):
        self.stages = list(stages)
        self.times = [float(x) for x in times]
        if len(self.times) != len(self.stages) - 1 or self.times != sorted(self.times):
            raise ValueError("need len(stages)-1 increasing switch times")
        self.name = name or "switch(" + "|".join(s.name for s in self.stages) + ")"

    def children(self):
        """Direct child nodes of this switch.

        Returns
        -------
        tuple of Node
            The stages.
        """
        return tuple(self.stages)

    def stage_active(self, i, t):
        """Whether stage ``i`` is active at time(s) ``t``.

        Parameters
        ----------
        i : int
            Stage index.
        t : array_like
            Simulation time(s).

        Returns
        -------
        ndarray of bool
            True where stage ``i`` is active.
        """
        lo = -np.inf if i == 0 else self.times[i - 1]
        hi = np.inf if i == len(self.stages) - 1 else self.times[i]
        return (t >= lo) & (t < hi)

    def mass_at(self, t):
        """Total mass of the active stage at time(s) ``t``.

        Parameters
        ----------
        t : array_like
            Simulation time(s).

        Returns
        -------
        ndarray
            Mass of whichever stage is active at each time.
        """
        t = np.asarray(t, dtype=float)
        conds = [self.stage_active(i, t) for i in range(len(self.stages))]
        return np.select(conds, [s.mass_at(t) for s in self.stages], default=0.0)

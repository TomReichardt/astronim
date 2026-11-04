"""Hierarchical orbital tree nodes (no manim dependency).

This module provides the composable building blocks for a hierarchical
orbital system, mirroring the robust model from ``orbitviz`` but written
in this package's style.

- :class:`Body` (in :mod:`astronim.bodies`) is a leaf.
- :class:`Group` is an internal node: two sub-trees orbiting their
  common centre of mass, with genuine Kepler motion.
- :class:`Switch` is an internal node: different sub-trees in different
  eras (e.g. a binary that merges into one star).

Groups nest to any depth, so ``Group(Group(star, planet), star2)`` makes
the star+planet pair orbit the binary's barycentre.
"""

import numpy as np

from ..quantities import as_quantity

__all__ = ["Group", "Switch", "Node"]


class Node:
    """Base class for anything in the orbital tree.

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

    def __repr__(self):
        return f"{type(self).__name__}({self.name!r})"


class Group(Node):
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
        if direction not in (1, -1):
            raise ValueError("direction must be +1 or -1")
        self.a, self.b = a, b
        self.sep = as_quantity(sep)
        self.ecc = as_quantity(ecc)
        self.phase0 = float(phase)
        self.periapsis = as_quantity(periapsis)
        self.direction = direction
        self.name = name or f"({a.name}+{b.name})"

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
        Group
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

    def children(self):
        """Direct child nodes of this group.

        Returns
        -------
        tuple of Node
            ``(self.a, self.b)``.
        """
        return (self.a, self.b)

    def mass_at(self, t):
        """Total mass of the two sub-trees at simulation time ``t``.

        Parameters
        ----------
        t : array_like
            Simulation time(s).

        Returns
        -------
        ndarray
            ``a.mass_at(t) + b.mass_at(t)``.
        """
        return self.a.mass_at(t) + self.b.mass_at(t)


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

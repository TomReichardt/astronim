"""Orbit-specific tree nodes (no manim dependency).

This module provides the orbit-flavoured placements and groups built on
the generic tree in :mod:`astronim.nodes`:

- :class:`OrbitPlacement` — two sub-trees orbiting their common centre
  of mass with genuine Kepler motion.
- :class:`OrbitGroup` — a :class:`~astronim.nodes.Group` whose two
  children orbit each other (sets :class:`OrbitPlacement`).
- :class:`RingPlacement` — a parent body with concentric ring bands
  around it (visual only).
- :class:`RingGroup` — a :class:`~astronim.nodes.Group` that attaches
  visual ring bands to a parent body (sets :class:`RingPlacement`).

The generic tree nodes (:class:`~astronim.nodes.Node`,
:class:`~astronim.nodes.Group`, :class:`~astronim.nodes.Switch`,
:class:`~astronim.nodes.Placement`) live in :mod:`astronim.nodes`.
"""

import numpy as np

from ..nodes import Group, Node, Placement
from ..quantities import as_quantity

__all__ = ["OrbitGroup", "RingGroup", "OrbitPlacement", "RingPlacement"]


class OrbitPlacement(Placement):
    """Two sub-trees orbiting their common centre of mass (Kepler).

    Parameters
    ----------
    sep : number, table, callable, or Quantity
        Semi-major axis of the relative orbit (physical units; mapped to
        scene units by ``System.sep_map``, which acts on the semi-major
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
        mech = system.mechanics[type(self)]
        el = mech.elements(group, s, t)
        rel = mech.rel_vector(group, el)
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
        scene units by ``System.sep_map``, which acts on the semi-major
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
        a: "Node",
        b: "Node",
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

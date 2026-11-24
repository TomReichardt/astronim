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

__all__ = ["OrbitGroup", "ConcentricGroup", "OrbitPlacement"]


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
        name: str | None = None,
        style=None,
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
            placement=OrbitPlacement(sep, ecc=ecc, phase=phase, periapsis=periapsis, direction=direction),
            name=name or f"({a.name}+{b.name})",
            style=style,
        )

    def describe(self, t) -> str:
        """Show the semi-major axis and eccentricity in :func:`tree_str`."""
        return f"  a={float(self.sep(t)):.4g} e={float(self.ecc(t)):.2f}"

    def artists(self, system):
        """An orbit is drawn as its path, its barycentre, and its children's trails.

        :attr:`~astronim.nodes.Node.style` is split between the artists,
        so ``OrbitGroup(..., style=dict(color="#4aa3ff"))`` colours the
        guide, the marker and the trails together.

        The trails belong here rather than to the children because a
        trail is a property of the *orbit*: it covers the last few
        visual orbits of this group, which only the group knows.  A
        child that is itself a group contributes its own trails in turn,
        so nesting works without anything having to walk the tree.

        Parameters
        ----------
        system : System
            The system being drawn.

        Returns
        -------
        list of Artist
            An :class:`~astronim.render.OrbitGuideArtist`, a
            :class:`~astronim.render.BarycentreArtist`, and a
            :class:`~astronim.render.TrailArtist` per child.
        """
        from ..render.artists import BarycentreArtist, OrbitGuideArtist, TrailArtist
        from ..render.base import accepts

        style = dict(self.style)
        # ``trails`` is a switch, not an artist option: False drops them.
        want_trails = style.pop("trails", True)
        # ``frame`` and ``orbits`` describe the trail, not the guide.
        trail_frame = style.pop("frame", "lab")
        trail_orbits = style.pop("orbits", 0.85)

        out = [
            OrbitGuideArtist(self, **accepts(OrbitGuideArtist, style)),
            BarycentreArtist(self, **accepts(BarycentreArtist, style)),
        ]
        if want_trails:
            trail_style = accepts(TrailArtist, style)
            for child in (self.a, self.b):
                out.append(
                    TrailArtist(
                        child,
                        relative_to=self if trail_frame == "parent" else None,
                        orbits=(self, trail_orbits),
                        **trail_style,
                    )
                )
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
    style : dict, optional
        Keyword arguments for this group's artists, as on any other node.
    """

    def __init__(self, children, *, name=None, style=None):
        super().__init__(
            tuple(children),
            placement=ConcentricPlacement(),
            name=name or "concentric(" + "+".join(c.name for c in children) + ")",
            style=style,
        )


class ConcentricPlacement(Placement):
    """Place all children at the group's barycentre (visual only).

    The central body is placed at the group's barycentre; the ring
    bands are drawn by a :class:`~astronim.render.RingArtist` and do
    not move.
    """

    def place(self, group, system, c, active, s, t, pos, act):
        for child in group.children():
            system._place(child, c, active, s, t, pos, act)

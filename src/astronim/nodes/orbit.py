"""Two sub-trees orbiting their common centre of mass (no manim).

:class:`OrbitGroup` is a :class:`~astronim.nodes.group.Group` that owns an
:class:`~astronim.placements.orbit.OrbitPlacement`.  The group holds the
orbit's *shape* -- separation, eccentricity, orientation, direction --
and the placement turns that shape into positions.  Splitting them that
way is what lets an event change the orbit mid-animation: it edits the
group's quantities, and the placement reads them afresh every frame.
"""

from typing import TYPE_CHECKING

import numpy as np

from ..constants import G_AU_MSUN_YR
from ..quantities import as_quantity
from .group import Group

if TYPE_CHECKING:
    from .base import Node

__all__ = ["OrbitGroup"]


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
    :class:`~astronim.events.supernova.Supernova`.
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
        from ..placements import OrbitPlacement

        self.a, self.b = a, b
        if direction not in (1, -1):
            raise ValueError("direction must be +1 or -1")
        self.sep = as_quantity(sep)
        self.ecc = as_quantity(ecc)
        self.phase0 = float(phase)
        self.periapsis = as_quantity(periapsis)
        self.direction = direction
        #: Extra mean anomaly, added on top of the accumulated phase.  An
        #: event sets this to keep the bodies in place when the orbit's
        #: shape changes (see :class:`~astronim.events.supernova.Supernova`).
        self.phase_jump = as_quantity(0.0)
        super().__init__(
            (a, b),
            placement=OrbitPlacement(G=G, clock=clock, speed=speed),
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

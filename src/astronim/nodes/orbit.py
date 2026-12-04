"""Two sub-trees orbiting their common centre of mass (no manim).

:func:`OrbitGroup` builds a :class:`~astronim.nodes.group.Group` whose
placement is an :class:`~astronim.placements.orbit.OrbitPlacement`.  The
placement holds the orbit's *shape* -- separation, eccentricity,
orientation, direction -- and turns it into positions.  Splitting them
that way is what lets an event change the orbit mid-animation: it edits
the placement's quantities, and the placement reads them afresh every
frame.
"""

from typing import TYPE_CHECKING

import numpy as np

from ..constants import G_AU_MSUN_YR
from ..quantities import as_quantity
from .group import Group

if TYPE_CHECKING:
    from .base import Node

__all__ = ["OrbitGroup", "orbit_group_from_peri_apo"]


def OrbitGroup(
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
) -> Group:
    """Two sub-trees orbiting their common centre of mass.

    A factory for a plain :class:`~astronim.nodes.group.Group` driven by
    an :class:`~astronim.placements.orbit.OrbitPlacement`.  There is no
    orbit-specific group class: the placement is what makes it an orbit.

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
    G : float, optional
        Gravitational constant, in whatever units the masses, lengths and
        times are given in.
    clock : {"screen", "simulation"}, optional
        Whether the orbital rate is integrated over animation progress or
        over simulation time.
    speed : speed policy, optional
        How many orbits to fit into the animation.
    name : str, optional
        Name for the group (defaults to ``"(a.name+b.name)"``).

    Returns
    -------
    Group
        The group, with an :class:`~astronim.placements.orbit.OrbitPlacement`.

    Notes
    -----
    Use :func:`orbit_group_from_peri_apo` if your simulation gives
    periapsis and apoapsis distances rather than semi-major axis and
    eccentricity.

    The separation is divided between the two children in proportion to
    their **live** masses, so the group's barycentre stays at the
    placement centre and the bodies move as the masses change.  That
    keeps nested systems well behaved: a group's centre is always its
    own barycentre, whatever its children are doing.
    """
    from ..placements import OrbitPlacement

    return Group(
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


def orbit_group_from_peri_apo(a: "Node", b: "Node", peri, apo, **kwargs) -> Group:
    """Build an orbit group from periapsis and apoapsis distances.

    Sets ``sep = (peri + apo) / 2`` and ``ecc = (apo - peri) / (apo + peri)``.

    Parameters
    ----------
    a, b : Node
        The two sub-trees that orbit each other.
    peri, apo : number, table, callable, or Quantity
        Periapsis and apoapsis distances of the relative orbit.
    **kwargs
        Passed through to :func:`OrbitGroup` (``phase``, ``periapsis``,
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
        raise TypeError("orbit_group_from_peri_apo sets sep and ecc itself")
    if np.isscalar(peri) and np.isscalar(apo) and not (0 < peri <= apo):
        raise ValueError("need 0 < peri <= apo")
    p, q = as_quantity(peri), as_quantity(apo)
    return OrbitGroup(a, b, sep=(p + q) / 2.0, ecc=(q - p) / (q + p), **kwargs)

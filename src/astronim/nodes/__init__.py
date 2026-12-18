# Export rule: everything in ``__all__`` is also importable from ``astronim``.
"""The tree itself: nodes, leaves, and the artist protocol (no manim).

Everything in a system is a :class:`Node`.  A node knows its name, its mass, and
its children; it does not know how its children move.  That is delegated to a
:class:`~astronim.placements.Placement`, which keeps the tree generic and lets a
phenomenon be a strategy rather than a subclass.

Modules
-------
base
    :class:`Node` and :class:`Leaf`.
group
    :class:`Group` -- children plus a placement strategy.
switch
    :class:`Switch` -- different sub-trees in different eras.
orbit
    :func:`OrbitGroup` -- a group driven by an ``OrbitPlacement``.
concentric
    :func:`ConcentricGroup` -- children stacked at one centre.

See Also
--------
astronim.placements
    The strategies that position a group's children.
"""

from .base import Leaf, Node
from .concentric import ConcentricGroup
from .group import Group
from .orbit import OrbitGroup, orbit_group_from_peri_apo
from .switch import Switch

__all__ = [
    "Node",
    "Leaf",
    "Group",
    "Switch",
    "OrbitGroup",
    "orbit_group_from_peri_apo",
    "ConcentricGroup",
]

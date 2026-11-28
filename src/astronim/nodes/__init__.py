"""The tree itself: nodes, leaves, and the artist protocol (no manim).

Everything in a system is a :class:`Node`.  A node knows its name, its
mass, and its children; it does not know how its children move.  That is
delegated to a :class:`~astronim.placements.Placement`, which is what
keeps the tree generic and lets a phenomenon be a strategy rather than a
subclass.

Modules
-------
base
    :class:`ArtistOwner` (the shared artist protocol), :class:`Node` and
    :class:`Leaf`.
group
    :class:`Group` -- children plus a placement strategy.
switch
    :class:`Switch` -- different sub-trees in different eras.
orbit
    :class:`OrbitGroup` -- two sub-trees orbiting their barycentre.
concentric
    :class:`ConcentricGroup` -- children stacked at one centre.

See Also
--------
astronim.placements
    The strategies that position a group's children.
"""

from .base import ArtistOwner, Leaf, Node
from .concentric import ConcentricGroup
from .group import Group
from .orbit import OrbitGroup
from .switch import Switch

__all__ = [
    "ArtistOwner",
    "Node",
    "Leaf",
    "Group",
    "Switch",
    "OrbitGroup",
    "ConcentricGroup",
]

"""Generic tree nodes (no manim dependency).

The composable building blocks for any hierarchical system:

* :class:`~astronim.nodes.base.Node` — base class for anything in the tree.
* :class:`~astronim.nodes.base.Leaf` — a node with no children (drawn by an artist).
* :class:`~astronim.nodes.base.Group` — a node with children and a placement strategy.
* :class:`~astronim.nodes.base.Switch` — different sub-trees in different eras.
* :class:`~astronim.nodes.base.Placement` — strategy that positions a group's children.

Concrete placements (e.g. the Kepler
:class:`~astronim.orbit.group.OrbitPlacement`) live with the physics
they implement, so the tree stays generic and is composed purely
through placements and artists.
"""

from .base import Group, Leaf, Node, Placement, PlacementContext, Switch

__all__ = ["Node", "Leaf", "Group", "Switch", "Placement", "PlacementContext"]

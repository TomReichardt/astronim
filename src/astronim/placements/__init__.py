"""Placements: strategies for arranging a group's children (no manim).

A :class:`~astronim.nodes.group.Group` does not know how its children move.  It
delegates that to a :class:`Placement`, which is a small strategy object with
one job: given the group's centre and the current evaluation state, position the
children.

That split is what keeps the tree generic.  A new phenomenon is usually a new
placement, not a new node type, and the same group can be driven by tabulated
data, by Kepler motion, or by nothing at all.

Modules
-------
base
    :class:`Placement` (the protocol) and :class:`PlacementContext` (the
    evaluation state passed to it).
table
    :class:`TablePlacement` -- offsets read from tabulated columns.
concentric
    :class:`ConcentricPlacement` -- every child at the same centre.
orbit
    :class:`OrbitPlacement` -- Kepler motion for two sub-trees.
"""

from .base import Placement, PlacementContext
from .concentric import ConcentricPlacement
from .orbit import OrbitPlacement, mass_loss, orbit_of
from .table import TablePlacement

__all__ = [
    "Placement",
    "PlacementContext",
    "TablePlacement",
    "ConcentricPlacement",
    "OrbitPlacement",
    "orbit_of",
    "mass_loss",
]

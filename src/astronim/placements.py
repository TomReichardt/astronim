"""Placements that read their offsets from a table (no manim dependency).

A :class:`~astronim.nodes.Placement` is just a strategy for positioning a
group's children, so driving a group from tabulated data needs no new
node type, no new mechanics, and no changes to
:class:`~astronim.systems.base.System`.  That makes this the bridge
between astronim and an external N-body code: dump positions to a table,
hand the columns to :class:`TablePlacement`, and the rest of the library
-- artists, trails, the camera, the auto-fit -- works unchanged.

The offsets are *added* to the group's own position, so a table-driven
group can still be nested inside an orbiting one, and a table-driven
group can itself be placed by an :class:`~astronim.orbit.OrbitPlacement`.

See Also
--------
astronim.table.Table
    The column store these placements read from.
"""

import numpy as np

from .nodes import Placement
from .quantities import as_quantity

__all__ = ["TablePlacement"]


class TablePlacement(Placement):
    """Place each child at a tabulated offset from the group's centre.

    Parameters
    ----------
    offsets : dict
        Node -> ``(x, y)`` pair of quantities (or anything
        :func:`~astronim.quantities.as_quantity` accepts, including a
        :class:`~astronim.table.Table` column).  A child missing from the
        dict is placed at the group's centre.

    Examples
    --------
    >>> from astronim import Body, Group, Table, TablePlacement
    >>> tab = Table.from_dict({"t": [0.0, 1.0], "x": [0.0, 2.0], "y": [0.0, 0.0]}, time="t")
    >>> star = Body("star")
    >>> group = Group((star,), placement=TablePlacement({star: (tab.quantity("x"), tab.quantity("y"))}))
    """

    def __init__(self, offsets):
        self.offsets = {node: (as_quantity(x), as_quantity(y)) for node, (x, y) in dict(offsets).items()}

    def place(self, group, system, c, active, s, t, pos, act):
        for child in group.children():
            pair = self.offsets.get(child)
            if pair is None:
                system._place(child, c, active, s, t, pos, act)
                continue
            x, y = pair
            x = np.asarray(x(t), dtype=float)
            y = np.asarray(y(t), dtype=float)
            offset = np.stack([x, y, np.zeros_like(x)], axis=-1)
            system._place(child, c + offset, active, s, t, pos, act)

    def describe(self, t):
        """One-line summary for :meth:`System.tree_str`."""
        return f"  table-driven ({len(self.offsets)} offsets)"

"""A node with children and a placement strategy (no manim dependency).

:class:`Group` is the generic internal node.  It holds children and a
:class:`~astronim.placements.Placement`, and does nothing else: the
placement decides where the children go.  That is the whole reason the
tree can stay generic while phenomena stay specific.
"""

from .base import Node

__all__ = ["Group"]


class Group(Node):
    """A generic internal node: children plus a placement strategy.

    Parameters
    ----------
    children : sequence of Node
        The child nodes.
    placement : Placement, optional
        Strategy that positions the children relative to this group.  If
        None, the children are placed at the group's own barycentre.
    name : str, optional
        Name for the group.

    Attributes
    ----------
    children : tuple of Node
        The child nodes.
    placement : Placement or None
        The placement strategy.
    """

    def __init__(self, children, *, placement=None, name=None):
        super().__init__()
        self._children = tuple(children)
        self.placement = placement
        self.name = name or "group(" + "+".join(c.name for c in self._children) + ")"

    @classmethod
    def from_table(cls, table, mapping, *, name=None):
        """Build a group whose children are placed by tabulated offsets.

        A convenience wrapper around
        :class:`~astronim.placements.TablePlacement` for the common case
        where every child has an ``(x, y)`` column pair in one table::

            group = Group.from_table(
                tab,
                {"star": ("star_x", "star_y"), "planet": ("planet_x", "planet_y")},
            )

        Parameters
        ----------
        table : Table
            The table holding the columns.
        mapping : dict
            Node -> ``(x_column, y_column)`` pair of column names.
        name : str, optional
            Name for the group.

        Returns
        -------
        Group
            The table-driven group.
        """
        from ..placements import TablePlacement

        offsets = {node: (table.quantity(x), table.quantity(y)) for node, (x, y) in mapping.items()}
        return cls(tuple(mapping), placement=TablePlacement(offsets), name=name)

    def children(self):
        """Direct child nodes of this group.

        Returns
        -------
        tuple of Node
            The child nodes.
        """
        return self._children

    def describe(self, t) -> str:
        """Extra detail for :func:`tree_str`, from the placement if it has any.

        A placement that knows something worth printing (an orbit's
        semi-major axis and eccentricity) supplies it; anything else
        falls back to the generic empty string.

        Parameters
        ----------
        t : float
            Simulation time to describe.

        Returns
        -------
        str
            The placement's description, or ``""``.
        """
        describe = getattr(self.placement, "describe", None)
        return describe(t) if describe is not None else super().describe(t)

    def mass_at(self, t):
        """Total mass of the subtree at simulation time ``t``.

        Parameters
        ----------
        t : array_like
            Simulation time(s).

        Returns
        -------
        ndarray
            Sum of the children's masses.
        """
        return sum(c.mass_at(t) for c in self._children)

    def place_children(self, system, ctx):
        """Place children via this group's placement strategy.

        Parameters
        ----------
        system : System
            The system being evaluated.
        ctx : PlacementContext
            The evaluation state, centred on this group's barycentre.
        """
        if self.placement is not None:
            self.placement.place(self, ctx)
        else:
            for child in self._children:
                ctx.place(child, ctx.c)

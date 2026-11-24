"""Generic tree nodes (no manim dependency).

This module provides the composable building blocks for any hierarchical
system.  Everything in the tree is a :class:`Node`:

* :class:`Leaf` — a node with no children (drawn by an artist).
* :class:`Group` — a node with children and a *placement* strategy that
  decides how those children are positioned and moved relative to the
  group.
* :class:`Switch` — a node that shows different sub-trees in different
  eras.

A :class:`Placement` encapsulates *how* a group's children are arranged
and moved.  Concrete placements (e.g. the Kepler
:class:`~astronim.orbit.group.OrbitPlacement`) live with the physics
they implement, so the tree itself stays generic and is composed purely
through placements and artists.
"""

import numpy as np

__all__ = ["Node", "Leaf", "Group", "Switch", "Placement"]


class Node:
    """Base class for anything in the tree.

    Attributes
    ----------
    name : str
        Unique name of the node.
    offset : callable or None
        Optional ``t -> (..., 3)`` displacement added to this node's
        centre, and therefore to its whole subtree.  It exists so an
        event can move a group's barycentre without disturbing the
        geometry inside it: a mass step translates the pair rigidly, and
        the translation belongs on the group, not on its children.
    style : dict
        Keyword arguments for this node's artists.  Each artist takes the
        keys it understands and ignores the rest, so one dict styles the
        whole node: ``Star("s", style=dict(glow=0.9, font_size=28))``
        gives the glow to the sphere and the font size to the label.
        Empty by default.
    """

    name: str
    offset = None
    style: dict = {}

    def __init__(self, *, style=None):
        # A fresh dict per instance: a class-level default would be shared
        # by every node and mutated through one of them.
        self.style = dict(style or {})

    def mass_at(self, t):
        """Total mass of the subtree at simulation time ``t``.

        Parameters
        ----------
        t : array_like
            Simulation time(s).

        Returns
        -------
        ndarray
            Mass(es) in the system's units.
        """
        raise NotImplementedError

    def children(self):
        """Direct child nodes of this node.

        Returns
        -------
        tuple of Node
            The child nodes (empty for a leaf).
        """
        return ()

    def walk(self):
        """Yield this node and all nodes below it (depth-first).

        Yields
        ------
        Node
            This node followed by every descendant.
        """
        yield self
        for c in self.children():
            yield from c.walk()

    def place_children(self, system, c, active, s, t, pos, act):
        """Place this node's children given the node's barycentre ``c``.

        The default (a leaf) does nothing.  Internal nodes delegate to
        their placement strategy.

        Parameters
        ----------
        system : System
            The system being evaluated.
        c : ndarray
            Position of this node's barycentre (in whatever units the
            system's active scale produces).
        active : ndarray
            Active mask for this node.
        s, t : ndarray
            Progress and simulation-time values.
        pos, act : dict
            Output dicts, filled in place.
        """
        return

    def describe(self, t) -> str:
        """Extra detail to show for this node in :func:`tree_str`.

        The generic tree outline only knows about names and masses.  A
        phenomenon can override this to add its own numbers (an orbit
        shows its semi-major axis and eccentricity, a mass-transfer
        stream could show its rate, ...).

        Parameters
        ----------
        t : float
            Simulation time to describe.

        Returns
        -------
        str
            A short suffix (may be empty).
        """
        return ""

    def artists(self, system):
        """The artists that draw this node.

        This is the node's counterpart to
        :meth:`~astronim.events.Event.artists`: a node says how it looks,
        the same way an event does.  Override it in a subclass to change
        the default look, and call ``super().artists(system)`` to extend
        it rather than replace it.

        The default returns nothing.  Subclasses build their artists and
        pass :attr:`style` through, so a node can be restyled without
        subclassing it::

            star = Star("star", style=dict(glow=0.9))

        The import is deliberately inside the method.  The tree is
        physics and the artists are manim, so importing at module level
        would make every physics module depend on the renderer; doing it
        here keeps the dependency one-way and lazy, exactly as
        :mod:`astronim.events` does.

        Parameters
        ----------
        system : System
            The system being drawn.  Most nodes ignore it, but an artist
            that needs the whole tree (a trail, a guide) can use it.

        Returns
        -------
        list of Artist
            The artists, in draw order.  Empty by default.
        """
        return []

    def __repr__(self):
        return f"{type(self).__name__}({self.name!r})"


class Leaf(Node):
    """A node with no children (a leaf of the tree).

    A leaf is drawn by an artist; it has no placement because there are
    no children to position.  Subclasses (e.g.
    :class:`~astronim.bodies.Body`) add the physical properties that
    the artist needs.
    """

    def children(self):
        """A leaf has no children.

        Returns
        -------
        tuple
            Empty tuple.
        """
        return ()

    def mass_at(self, t):
        """Mass of this leaf at simulation time ``t``.

        Parameters
        ----------
        t : array_like
            Simulation time(s).

        Returns
        -------
        ndarray
            The mass(es).
        """
        raise NotImplementedError

    def artists(self, system):
        """A leaf is named by default.

        Subclasses that draw something more (a body, a ring) override
        this; a leaf that is purely a label keeps the default.

        Parameters
        ----------
        system : System
            The system being drawn.

        Returns
        -------
        list of Artist
            A single :class:`~astronim.render.LabelArtist`.
        """
        from ..render.artists import LabelArtist
        from ..render.base import accepts

        return [LabelArtist(self, **accepts(LabelArtist, self.style))]


class Placement:
    """Strategy that positions a group's children relative to the group.

    A :class:`Placement` encapsulates *how* a group's children are
    arranged and moved.  Concrete placements (e.g. :class:`OrbitPlacement`,
    :class:`ConcentricPlacement`) implement :meth:`place`.
    """

    def place(self, group, system, c, active, s, t, pos, act):
        """Place ``group``'s children given the group's barycentre ``c``.

        Parameters
        ----------
        group : Group
            The group whose children to place.
        system : System
            The system being evaluated.
        c : ndarray
            Position of the group's barycentre (in whatever units the
            system's active scale produces).
        active : ndarray
            Active mask for the group.
        s, t : ndarray
            Progress and simulation-time values.
        pos, act : dict
            Output dicts, filled in place.
        """
        raise NotImplementedError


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

    def __init__(self, children, *, placement=None, name=None, style=None):
        super().__init__(style=style)
        self._children = tuple(children)
        self.placement = placement
        self.name = name or "group(" + "+".join(c.name for c in self._children) + ")"

    @classmethod
    def from_table(cls, table, mapping, *, name=None, style=None):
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
        style : dict, optional
            Keyword arguments for this group's artists.

        Returns
        -------
        Group
            The table-driven group.
        """
        from ..placements import TablePlacement

        offsets = {node: (table.quantity(x), table.quantity(y)) for node, (x, y) in mapping.items()}
        return cls(tuple(mapping), placement=TablePlacement(offsets), name=name, style=style)

    def children(self):
        """Direct child nodes of this group.

        Returns
        -------
        tuple of Node
            The child nodes.
        """
        return self._children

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

    def place_children(self, system, c, active, s, t, pos, act):
        """Place children via this group's placement strategy.

        Parameters
        ----------
        system : System
            The system being evaluated.
        c : ndarray
            Position of this group's barycentre (in whatever units the
            system's active scale produces).
        active : ndarray
            Active mask for this group.
        s, t : ndarray
            Progress and simulation-time values.
        pos, act : dict
            Output dicts, filled in place.
        """
        if self.placement is not None:
            self.placement.place(self, system, c, active, s, t, pos, act)
        else:
            for child in self._children:
                system._place(child, c, active, s, t, pos, act)


class Switch(Node):
    """Different sub-trees in different eras.

    ``stages[i]`` is shown for ``times[i-1] <= t < times[i]`` (simulation
    time).  All stages are placed at the same centre, so give them
    continuous total mass.

    Use this for events that change the *topology* of the tree -- a
    merger (two bodies become one) or a disruption (one becomes none).
    A 1-to-1 replacement is a property change, and belongs in the
    properties: give one body stepped quantities instead (see
    :meth:`Quantity.step` and :meth:`Quantity.then`).

    Parameters
    ----------
    stages : list of Node or None
        The sub-trees to show in each era.  ``None`` means "nothing is
        here in this era" and is replaced by an empty placeholder group,
        so a disruption is ``Switch([star, None], [t])``.
    times : list of float
        ``len(stages) - 1`` increasing switch times.
    name : str, optional
        Name for the switch.
    """

    def __init__(self, stages, times, name: str | None = None, *, style=None):
        super().__init__(style=style)
        self.stages = [Group((), name=f"{name or 'switch'}[{i}]") if s is None else s for i, s in enumerate(stages)]
        self.times = [float(x) for x in times]
        if len(self.times) != len(self.stages) - 1 or self.times != sorted(self.times):
            raise ValueError("need len(stages)-1 increasing switch times")
        self.name = name or "switch(" + "|".join(s.name for s in self.stages) + ")"

    def children(self):
        """Direct child nodes of this switch.

        Returns
        -------
        tuple of Node
            The stages.
        """
        return tuple(self.stages)

    def stage_active(self, i, t):
        """Whether stage ``i`` is active at time(s) ``t``.

        Parameters
        ----------
        i : int
            Stage index.
        t : array_like
            Simulation time(s).

        Returns
        -------
        ndarray of bool
            True where stage ``i`` is active.
        """
        lo = -np.inf if i == 0 else self.times[i - 1]
        hi = np.inf if i == len(self.stages) - 1 else self.times[i]
        return (t >= lo) & (t < hi)

    def mass_at(self, t):
        """Total mass of the active stage at time(s) ``t``.

        Parameters
        ----------
        t : array_like
            Simulation time(s).

        Returns
        -------
        ndarray
            Mass of whichever stage is active at each time.
        """
        t = np.asarray(t, dtype=float)
        conds = [self.stage_active(i, t) for i in range(len(self.stages))]
        return np.select(conds, [s.mass_at(t) for s in self.stages], default=0.0)

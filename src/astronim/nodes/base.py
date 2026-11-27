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

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ..systems.base import System

__all__ = ["Node", "Leaf", "Group", "Switch", "Placement", "PlacementContext", "ArtistOwner"]


class ArtistOwner:
    """The artist protocol shared by nodes and events.

    Anything that draws itself owns a list of artists, built lazily from
    :meth:`build_artists` and then editable in place.  Nodes and events
    both need exactly this, so it lives here rather than being written
    out twice.

    Subclasses must call ``super().__init__()`` so the cache exists, and
    may override :meth:`build_artists` to supply a default look.
    """

    def __init__(self):
        self._artists = None

    @property
    def artists(self):
        """The artists that draw this object, in draw order.

        Built once from :meth:`build_artists` and cached.  Edit the list
        (or an artist's attributes) to restyle it, or assign a new list
        to replace the artists outright.

        Returns
        -------
        list of Artist
            The artists, in draw order.
        """
        if self._artists is None:
            self._artists = list(self.build_artists())
        return self._artists

    @artists.setter
    def artists(self, value):
        self._artists = list(value)

    def build_artists(self):
        """Build this object's default artists.

        Override this in a subclass to change the default look, and call
        ``super().build_artists()`` to extend it rather than replace it.
        The result is cached in :attr:`artists`, so this runs once unless
        the cache is cleared.

        The import is deliberately inside the method.  The tree is
        physics and the artists are manim, so importing at module level
        would make every physics module depend on the renderer; doing it
        here keeps the dependency one-way and lazy.

        Returns
        -------
        list of Artist
            The artists, in draw order.  Empty by default.
        """
        return []

    def artist(self, name):
        """The first artist with the given name.

        A convenience for restyling, not a key: several artists may share
        a name, and this returns the first.  Use :attr:`artists` directly
        when you need all of them.

        Parameters
        ----------
        name : str
            The name to look for (``"sphere"``, ``"label"``, ...).

        Returns
        -------
        Artist
            The first matching artist.

        Raises
        ------
        KeyError
            If no artist has that name.
        """
        for a in self.artists:
            if a.name == name:
                return a
        raise KeyError(f"{self!r} has no artist named {name!r}")

    def drop(self, *names):
        """Remove every artist with any of the given names.

        Parameters
        ----------
        *names : str
            Names to remove (``"label"``, ``"trail"``, ...).

        Returns
        -------
        ArtistOwner
            ``self``, for chaining.
        """
        self.artists = [a for a in self.artists if a.name not in names]
        return self


@dataclass(frozen=True)
class PlacementContext:
    """Everything a placement needs to position one group's children.

    A placement is called once per group per evaluation, and it needs
    four things: the system (for its log map and speed), the progress and
    time arrays being evaluated, and the output dicts it fills in.  It
    also needs to know *where* the group sits and whether it is active.

    Passing those as eight positional arguments made every call site
    unreadable, so they travel together in this object instead.  A
    placement reads ``ctx.s``, ``ctx.t``, ``ctx.c`` and calls
    :meth:`place` to recurse into a child::

        def place(self, group, ctx):
            a, b = group.children()
            ctx.place(a, ctx.c + offset_a)
            ctx.place(b, ctx.c - offset_b)

    Attributes
    ----------
    system : System
        The system being evaluated.
    s, t : ndarray
        Progress and simulation-time values.
    pos, act : dict
        Output dicts, filled in place.
    c : ndarray
        Position of the group's barycentre.
    active : ndarray
        Active mask for the group.
    """

    system: "System"
    s: np.ndarray
    t: np.ndarray
    pos: dict
    act: dict
    c: np.ndarray
    active: np.ndarray

    def at(self, centre, active=None):
        """A copy of this context centred on ``centre``.

        Parameters
        ----------
        centre : ndarray
            The new barycentre.
        active : ndarray, optional
            The new active mask (default: unchanged).

        Returns
        -------
        PlacementContext
            The shifted context.
        """
        return replace(self, c=centre, active=self.active if active is None else active)

    def place(self, node, centre, active=None):
        """Place ``node`` and its subtree at ``centre``.

        This is the recursion callback a placement uses for its children;
        it is the only way a placement should reach back into the system.

        Parameters
        ----------
        node : Node
            The child to place.
        centre : ndarray
            Position of the child's barycentre.
        active : ndarray, optional
            Active mask for the child (default: the parent's).
        """
        self.system._place(node, self.at(centre, active))


class Node(ArtistOwner):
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
    artists : list of Artist
        The artists that draw this node, in draw order.  Built on first
        access from :meth:`build_artists` and cached, so it can be
        inspected and edited in place::

            star.artist("sphere").glow = 0.9
            star.artists = [Flare(star)]

        Assigning a new list replaces the artists outright.
    """

    name: str
    offset = None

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

    def place_children(self, system, ctx):
        """Place this node's children given the node's barycentre ``c``.

        The default (a leaf) does nothing.  Internal nodes delegate to
        their placement strategy.

        Parameters
        ----------
        system : System
            The system being evaluated.
        ctx : PlacementContext
            The evaluation state, centred on this node's barycentre.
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

    def build_artists(self):
        """A leaf is named by default.

        Subclasses that draw something more (a body, a ring) override
        this; a leaf that is purely a label keeps the default.

        Returns
        -------
        list of Artist
            A single :class:`~astronim.render.LabelArtist`.
        """
        from ..render.artists import LabelArtist

        return [LabelArtist(self)]


class Placement:
    """Strategy that positions a group's children relative to the group.

    A :class:`Placement` encapsulates *how* a group's children are
    arranged and moved.  Concrete placements (e.g. :class:`OrbitPlacement`,
    :class:`ConcentricPlacement`) implement :meth:`place`.

    A placement is the *only* thing that knows how a group's children
    move, so it is also where any physics specific to that arrangement
    lives.  It may precompute global state in :meth:`prepare`, which
    :class:`~astronim.systems.base.System` calls once at build time.
    """

    def prepare(self, system, group):
        """Precompute anything that needs the whole system.

        Called once, after the tree is built and before the first
        evaluation.  The base implementation just records the system and
        group, which is what most placements need; override it to add
        precomputation for motion that depends on an integral over the
        whole animation (an orbit's accumulated phase, say).

        Parameters
        ----------
        system : System
            The system this placement belongs to.
        group : Group
            The group this placement positions.
        """
        self.system = system
        self.group = group

    def place(self, group, ctx):
        """Place ``group``'s children.

        Parameters
        ----------
        group : Group
            The group whose children to place.
        ctx : PlacementContext
            The evaluation state, centred on this group's barycentre.
            Call ``ctx.place(child, centre)`` to recurse.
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

    def __init__(self, stages, times, name: str | None = None):
        super().__init__()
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

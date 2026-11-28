"""The tree itself: the artist protocol, nodes, and leaves (no manim).

Everything in a system is a :class:`Node`.  A node knows its name, its
mass, and its children; it does not know how its children move.  That is
delegated to a :class:`~astronim.placements.Placement`, which is what
keeps the tree generic and lets a phenomenon be a strategy rather than a
subclass.

This module holds the two things every node needs -- the artist protocol
and the base class -- plus :class:`Leaf`, the node with no children.
The internal nodes live next door: :class:`~astronim.nodes.group.Group`,
:class:`~astronim.nodes.switch.Switch`,
:class:`~astronim.nodes.orbit.OrbitGroup` and
:class:`~astronim.nodes.concentric.ConcentricGroup`.
"""

__all__ = ["Node", "Leaf", "ArtistOwner"]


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

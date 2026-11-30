"""The tree itself: nodes and leaves (no manim).

Everything in a system is a :class:`Node`.  A node knows its name, its
mass, and its children; it does not know how its children move.  That is
delegated to a :class:`~astronim.placements.Placement`, which is what
keeps the tree generic and lets a phenomenon be a strategy rather than a
subclass.

A node also does not know how it *looks*.  That lives in the render
layer's registry (:data:`~astronim.render.defaults.DEFAULT_KINDS`),
keyed by type, so the tree stays free of manim and a new look is a table
entry rather than a method.

This module holds the base class and :class:`Leaf`, the node with no
children.  The internal nodes live next door:
:class:`~astronim.nodes.group.Group`,
:class:`~astronim.nodes.switch.Switch`,
:class:`~astronim.nodes.orbit.OrbitGroup` and
:class:`~astronim.nodes.concentric.ConcentricGroup`.
"""

__all__ = ["Node", "Leaf"]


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

"""A central body with concentric rings around it (no manim dependency).

:func:`ConcentricGroup` builds a :class:`~astronim.nodes.group.Group`
whose placement puts every child at the same centre.  It has no physics
at all: the central body sits still and the rings are drawn as annuli
around it by :class:`~astronim.render.RingArtist`.  It exists so a
ringed planet is one node in the tree rather than a special case in the
renderer.
"""

from .group import Group

__all__ = ["ConcentricGroup"]


def ConcentricGroup(children, *, name: str | None = None) -> Group:
    """A central body with concentric rings around it.

    Every child is placed at the group's barycentre; the rings are drawn
    as annuli by :class:`~astronim.render.RingArtist`, so nothing here
    moves.  This is a purely visual grouping.

    Parameters
    ----------
    children : sequence of Node
        The central body followed by the rings.
    name : str, optional
        Name for the group (defaults to ``"concentric(...)"``).

    Returns
    -------
    Group
        The group, with a
        :class:`~astronim.placements.concentric.ConcentricPlacement`.
    """
    from ..placements import ConcentricPlacement

    children = tuple(children)
    return Group(
        children,
        placement=ConcentricPlacement(),
        name=name or "concentric(" + "+".join(c.name for c in children) + ")",
    )

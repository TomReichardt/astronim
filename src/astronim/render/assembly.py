"""Turning a ``System`` into the list of artists that draw it.

This is the second step of building a visualisation:

1. build the ``System`` (physics),
2. **assemble the artists** (this module),
3. frame it (:mod:`astronim.render.framing`),
4. render it (:class:`~astronim.render.view.SystemView`).

The rule is simple: **a node says how it looks**.  ``SystemView`` asks
every node for its artists via :attr:`~astronim.nodes.Node.artists`, and
each artist's own attributes say how it is drawn.  Nothing here needs to
know what a ``Body`` or an ``OrbitGroup`` is -- trails, guides, labels
and event visuals all arrive the same way.

The ``artists=`` argument to ``SystemView`` is an escape hatch for the
cases where the node cannot say: a dict overrides individual nodes, and
a plain list replaces the whole assembly.
"""

__all__ = ["assemble"]


def assemble(system, artists=None):
    """Build the flat, ordered list of artists for ``system``.

    Parameters
    ----------
    system : System
        The system to draw.
    artists : dict, list, or None, optional
        How to choose the artists:

        * ``None`` (default): every node supplies its own.
        * a dict ``{node: [artist, ...]}``: those nodes use the given
          artists, the rest supply their own.
        * a list of ``Artist``: use exactly those (full manual control).

    Returns
    -------
    list of Artist
        The artists, in draw order.
    """
    if isinstance(artists, list):
        return list(artists)
    if isinstance(artists, dict):
        out = []
        for node in system.nodes:
            out.extend(artists.get(node, node.artists))
        return out
    return [a for node in system.nodes for a in node.artists]

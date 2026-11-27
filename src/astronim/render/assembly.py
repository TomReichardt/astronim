"""Turning a ``System`` into the list of artists that draw it.

This is the second step of building a visualisation:

1. build the ``System`` (physics),
2. **assemble the artists** (this module),
3. render it (:class:`~astronim.render.view.SystemView`).

There is no separate framing step: a ``SystemView`` is a plain manim
``VGroup``, so zooming, panning and tilting are ordinary manim
operations on the scene's camera.

The rule is simple: **a node says how it looks**.  ``SystemView`` asks
every node for its artists via :attr:`~astronim.nodes.Node.artists`, and
each artist's own attributes say how it is drawn.  Nothing here needs to
know what a ``Body`` or an ``OrbitGroup`` is -- trails, guides, labels
and event visuals all arrive the same way.

The ``artists=`` argument to ``SystemView`` is an escape hatch for the
cases where the node cannot say: a dict overrides individual nodes, and
a plain list replaces the whole assembly.

Every artist that comes from a node's cache is copied on the way out, so
each view owns its own mobjects.  Without the copy two views of one
system would share them, and redrawing one would move the other's.
Artists you pass in explicitly are used as given -- they are yours, and
you may well want to keep hold of them.
"""

import copy

__all__ = ["assemble"]


def assemble(system, artists=None):
    """Build the flat, ordered list of artists for ``system``.

    Artists taken from a node's cache are copied, so the caller owns
    them: the cache is a *template*, and each view gets its own mobjects.
    Artists passed in explicitly are used as given.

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
            given = artists.get(node)
            out.extend(given if given is not None else (copy.deepcopy(a) for a in node.artists))
        return out
    return [copy.deepcopy(a) for node in system.nodes for a in node.artists]

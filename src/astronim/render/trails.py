"""Builders for trails (recent paths of bodies and group barycentres).

Trails are structural: every child of every orbit group leaves a trail
covering the last few visual orbits.  Because they are configurable
(frame, number of orbits, width) and span multiple nodes, they are built
by an explicit function rather than the per-node artist registry.
"""

from ..orbit.group import OrbitGroup
from .artists import TrailArtist

__all__ = ["trails"]


def trails(
    system,
    *,
    orbits=0.85,
    frame="lab",
    width=2.0,
    opacity=0.85,
):
    """Build a trail artist for every child of every orbit group.

    Parameters
    ----------
    system : System
        The system.
    orbits : float, optional
        Number of visual orbits each trail covers.
    frame : str, optional
        ``"lab"`` (default) draws trails in the static screen frame,
        exactly where things have been on screen; ``"parent"`` draws each
        relative to its parent group's barycentre (riding along with it),
        which shows the closed orbit instead.
    width : float, optional
        Trail stroke width.
    opacity : float, optional
        Trail stroke opacity.

    Returns
    -------
    list of TrailArtist
        The trail artists.
    """
    if frame not in ("lab", "parent"):
        raise ValueError("frame must be 'lab' or 'parent'")
    out = []
    for g in system.nodes_of(OrbitGroup):
        for child in (g.a, g.b):
            out.append(
                TrailArtist(
                    child,
                    relative_to=g if frame == "parent" else None,
                    orbits=(g, orbits),
                    width=width,
                    opacity=opacity,
                )
            )
    return out

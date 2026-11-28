"""Place every child at the same centre (no manim dependency).

This is the placement behind a central body with concentric rings: the
body sits at the group's barycentre and each ring is drawn as an annulus
around it by :class:`~astronim.render.RingArtist`.  Nothing moves, so
the placement has no physics and no build-time work.
"""

from .base import Placement

__all__ = ["ConcentricPlacement"]


class ConcentricPlacement(Placement):
    """Place all children at the group's barycentre (visual only).

    The central body is placed at the group's barycentre; the ring
    bands are drawn by a :class:`~astronim.render.RingArtist` and do
    not move.
    """

    def place(self, group, ctx):
        for child in group.children():
            ctx.place(child, ctx.c)

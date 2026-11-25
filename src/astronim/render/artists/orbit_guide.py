"""Faint ellipses showing a group's current orbit for each child."""

import numpy as np
from manim import VMobject

from ...orbit.group import OrbitPlacement
from ...quantities import parse_color
from ..base import Artist, resolve, to_manim_color

__all__ = ["OrbitGuideArtist"]


class OrbitGuideArtist(Artist):
    """Faint ellipses showing the group's current orbit for each child, about its barycentre.

    Parameters
    ----------
    group : str or Group
        The group to draw.
    n : int, optional
        Base number of vertices per ellipse.
    stroke_color : str or tuple, optional
        Stroke colour.
    stroke_width : float, optional
        Stroke width.
    opacity : float, optional
        Stroke opacity.
    name : str, optional
        Artist name, used by ``node.artist(...)``.  Defaults to
        ``"guide"``.
    """

    def __init__(self, group, *, n=160, color="grey", width=1.0, opacity=0.35, name="guide"):
        super().__init__(name=name)
        self.group, self.n = group, n
        self.curves = (VMobject(), VMobject())
        self.stroke_color, self.stroke_width, self.opacity = color, width, opacity
        for c in self.curves:
            self.add(c)

    def update_from_frame(self, frame):
        g = frame.system.resolve(self.group)
        on = bool(frame[g].active)
        mech = frame.system.mechanics_for(OrbitPlacement)
        # more vertices for eccentric ellipses, whose periapsis end curves tightly
        e = float(mech.orbit_state(g, frame.progress)["e"])
        n = int(resolve(self.n, frame) / np.sqrt(1.0 - e * e))
        col = to_manim_color(parse_color(resolve(self.stroke_color, frame)))
        width = resolve(self.stroke_width, frame)
        opacity = resolve(self.opacity, frame)
        for curve, pts in zip(self.curves, mech.orbit_curve(g, frame.progress, n), strict=False):
            # orbit_curve works in the system's own units; the frame maps
            # them to screen coordinates.  The whole curve is drawn at the
            # current instant, so one zoom and one pan apply to all of it.
            curve.set_points_as_corners(frame.to_screen(pts))
            curve.set_stroke(col, width=width, opacity=opacity if on else 0.0)

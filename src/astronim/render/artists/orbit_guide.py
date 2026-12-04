"""Faint ellipses showing a group's current orbit for each child."""

import numpy as np
from manim import VMobject

from ...quantities import parse_color
from ..base import Artist, to_manim_color

__all__ = ["OrbitGuideArtist"]


class OrbitGuideArtist(Artist):
    """Faint ellipses showing the group's current orbit for each child, about its barycentre.

    Parameters
    ----------
    group : str or Group
        The group to draw.
    placement : OrbitPlacement
        The orbit placement that positions the group's children.
    n : int, optional
        Base number of vertices per ellipse.
    stroke_color : str or tuple, optional
        Stroke colour.
    stroke_width : float, optional
        Stroke width.
    opacity : float, optional
        Stroke opacity.
    name : str, optional
        Artist name, used by ``view.find(...)``.  Defaults to
        ``"guide"``.
    """

    dynamic = ("n", "stroke_color", "stroke_width", "opacity")
    n = 160
    stroke_color = "grey"
    stroke_width = 1.0
    opacity = 0.35

    def __init__(self, subject, placement, *, name="guide", **style):
        super().__init__(subject, name=name, **style)
        self.placement = placement
        self.curves = (VMobject(), VMobject())
        for c in self.curves:
            self.add(c)

    def update_from_frame(self, frame):
        g = frame.system.resolve(self.subject)
        style = self.now(frame)
        on = bool(frame.get_node_state(g).active)
        mech = self.placement
        # more vertices for eccentric ellipses, whose periapsis end curves tightly
        e = float(mech.orbit_state(g, frame.progress)["e"])
        n = int(style["n"] / np.sqrt(1.0 - e * e))
        col = to_manim_color(parse_color(style["stroke_color"]))
        width = style["stroke_width"]
        opacity = style["opacity"]
        for curve, pts in zip(self.curves, mech.orbit_curve(g, frame.progress, n), strict=False):
            # orbit_curve works in the system's own units; to_scene converts
            # them to scene units.  The camera does the projecting.
            curve.set_points_as_corners(frame.to_scene(pts))
            curve.set_stroke(col, width=width, opacity=opacity if on else 0.0)

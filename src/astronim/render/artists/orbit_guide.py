"""Faint ellipses showing a group's current orbit for each child."""

import numpy as np
from manim import VMobject

from ...orbit.group import OrbitPlacement
from ...quantities import parse_color
from ..base import Artist, to_manim_color

__all__ = ["OrbitGuideArtist"]


class OrbitGuideArtist(Artist):
    """Faint ellipses showing the group's current orbit for each child, about its barycentre.

    Parameters
    ----------
    group : str or Group
        The group to draw.
    n : int, optional
        Base number of vertices per ellipse.
    color : str or tuple, optional
        Stroke colour.
    width : float, optional
        Stroke width.
    opacity : float, optional
        Stroke opacity.
    """

    def __init__(self, group, *, n=160, color="grey", width=1.0, opacity=0.35):
        super().__init__()
        self.group, self.n = group, n
        self.curves = (VMobject(), VMobject())
        self.col, self.width, self.opacity = to_manim_color(parse_color(color)), width, opacity
        for c in self.curves:
            self.mob.add(c)

    def update(self, frame):
        g = frame.system.resolve(self.group)
        on = bool(frame.active[g])
        mech = frame.system.mechanics_for(OrbitPlacement)
        # more vertices for eccentric ellipses, whose periapsis end curves tightly
        e = float(mech.orbit_state(g, float(frame.s))["e"])
        n = int(self.n / np.sqrt(1.0 - e * e))
        for curve, pts in zip(self.curves, mech.orbit_curve(g, float(frame.s), n), strict=False):
            # orbit_curve works in the system's own units; the camera turns
            # them into screen coordinates.  The whole curve is drawn at
            # the current instant, so one zoom and one pan apply to all of it.
            if frame.camera is not None:
                pts = frame.camera.apply(pts, zoom=frame.zoom, pan=frame.camera.pan_at(float(frame.s)))
            elif frame.zoom is not None:
                pts = pts * frame.zoom
            curve.set_points_as_corners(pts)
            curve.set_stroke(self.col, width=self.width, opacity=self.opacity if on else 0.0)

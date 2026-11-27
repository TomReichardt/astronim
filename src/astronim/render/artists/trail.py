"""Recent path of a node, drawn as a fading trail."""

import numpy as np
from manim import VMobject

from ...quantities import parse_color
from ..base import Artist, resolve, sample_path, to_manim_color, vec3

__all__ = ["TrailArtist"]


class TrailArtist(Artist):
    """Recent path of any node (body, group barycentre, switch).

    Parameters
    ----------
    node : str or Node
        The node whose path to draw.
    relative_to : str or Node, optional
        None (default) = static screen frame: the trail is exactly where the
        node has been on screen.  Or a Group/node: draw the path relative to
        that node's barycentre, riding along with it, which turns the
        lab-frame spiral into the closed orbit about it.
    orbits : tuple, optional
        ``(group, n)``: trail covers the last ``n`` visual orbits of that
        group (so it stays a sensible length however fast things turn).
    window : float, optional
        Otherwise: trail covers this much animation progress.
    stroke_color : str or tuple, optional
        None = the body's own colour at the moment (or ``fallback`` for
        non-bodies).
    n_points : int, optional
        Base number of samples.
    stroke_width : float, optional
        Stroke width.
    opacity : float, optional
        Stroke opacity at the head of the trail; it fades to zero at the
        tail.
    fallback : str, optional
        Colour for non-body nodes when ``color`` is None.
    turn_tol : float, optional
        Adaptive-refinement turn threshold (radians).
    max_points : int, optional
        Maximum number of samples.
    name : str, optional
        Artist name, used by ``node.artist(...)``.  Defaults to
        ``"trail"``.
    """

    def __init__(
        self,
        node,
        *,
        relative_to=None,
        orbits=None,
        window=0.05,
        n_points=120,
        width=2.0,
        opacity=0.85,
        color=None,
        fallback="lightgrey",
        turn_tol=0.08,
        max_points=900,
        name="trail",
    ):
        super().__init__(name=name)
        self.node, self.relative_to, self.orbits, self.window = node, relative_to, orbits, window
        self.n_points, self.stroke_width, self.opacity = n_points, width, opacity
        self.turn_tol, self.max_points = turn_tol, max_points
        self.stroke_color, self.fallback = color, fallback
        #: One mobject for the whole trail.  The fade is a per-point
        #: opacity ramp on its stroke, so there is no need to split the
        #: path into separately-stroked pieces.
        self.curve = VMobject()
        self.add(self.curve)

    def _colour(self, frame):
        if self.stroke_color is not None:
            return to_manim_color(parse_color(resolve(self.stroke_color, frame)))
        props = frame.props.get(self.node)
        if props is not None:
            return to_manim_color(props["color"])
        return to_manim_color(parse_color(self.fallback))

    def update_from_frame(self, frame):
        sysm, s = frame.system, frame.progress
        if self.orbits is not None:
            g, n = self.orbits
            s0 = float(sysm.resolve(g).placement.s_back(s, n))
        else:
            s0 = max(0.0, s - self.window)
        if s - s0 < 1e-9:
            self.curve.clear_points()
            return
        ss, pts, act = sample_path(
            sysm,
            self.node,
            s0,
            s,
            n_points=self.n_points,
            relative_to=self.relative_to,
            turn_tol=self.turn_tol,
            max_points=self.max_points,
        )
        # sample_path works in the system's own units; to_scene converts
        # them to scene units.  The camera does the projecting.
        pts = frame.to_scene(pts)
        if self.relative_to is not None:
            pts = pts + vec3(frame[self.relative_to].pos)
        ss, pts = ss[act], pts[act]
        if len(pts) < 2:
            self.curve.clear_points()
            return
        # The fade follows progress, not vertex count, so a dense patch of
        # samples does not darken its own stretch of the trail.
        fade = np.interp(ss, [s0, s], [0.0, 1.0])
        self.curve.set_points_as_corners(pts)
        # Write the alpha channel directly.  ``set_stroke(opacity=array)``
        # rebuilds the whole rgba array through a Python list
        # comprehension and is 28x slower; the array is already the right
        # length after set_points_as_corners.  stroke_opacity is reset
        # because set_opacity(0.0) on a hidden artist leaves it at zero.
        rgba = np.ones((len(pts), 4))
        rgba[:, :3] = self._colour(frame).to_rgb()
        rgba[:, 3] = resolve(self.opacity, frame) * fade
        self.curve.stroke_rgbas = rgba
        self.curve.stroke_width = resolve(self.stroke_width, frame)
        self.curve.stroke_opacity = 1.0

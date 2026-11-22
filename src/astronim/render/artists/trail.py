"""Recent path of a node, drawn as a fading trail."""

import numpy as np
from manim import VMobject

from ...orbit.group import OrbitPlacement
from ...quantities import parse_color
from ..base import Artist, _vec3, sample_path, to_manim_color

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
    color : str or tuple, optional
        None = the body's own colour at the moment (or ``fallback`` for
        non-bodies).
    n_points : int, optional
        Base number of samples.
    segments : int, optional
        Number of fade steps; the trail fades towards its tail in equal steps
        of progress (time).
    width : float, optional
        Stroke width.
    opacity : float, optional
        Stroke opacity.
    fallback : str, optional
        Colour for non-body nodes when ``color`` is None.
    turn_tol : float, optional
        Adaptive-refinement turn threshold (radians).
    max_points : int, optional
        Maximum number of samples.
    """

    def __init__(
        self,
        node,
        *,
        relative_to=None,
        orbits=None,
        window=0.05,
        n_points=120,
        segments=8,
        width=2.0,
        opacity=0.85,
        color=None,
        fallback="lightgrey",
        turn_tol=0.08,
        max_points=900,
    ):
        super().__init__()
        self.node, self.relative_to, self.orbits, self.window = node, relative_to, orbits, window
        self.n_points, self.width, self.opacity = n_points, width, opacity
        self.turn_tol, self.max_points = turn_tol, max_points
        self.color, self.fallback = color, fallback
        self.segments = [VMobject() for _ in range(segments)]
        for sg in self.segments:
            self.mob.add(sg)

    def _colour(self, frame):
        if self.color is not None:
            return to_manim_color(parse_color(self.color))
        props = frame.props.get(self.node)
        if props is not None:
            return to_manim_color(props["color"])
        return to_manim_color(parse_color(self.fallback))

    def update(self, frame):
        sysm, s = frame.system, float(frame.s)
        if self.orbits is not None:
            g, n = self.orbits
            s0 = float(sysm.mechanics_for(OrbitPlacement).s_back(g, s, n))
        else:
            s0 = max(0.0, s - self.window)
        if s - s0 < 1e-9:
            for sg in self.segments:
                sg.clear_points()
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
        # sample_path works in the system's own units; the camera turns
        # them into screen coordinates.  The zoom and pan may vary over the
        # trail (a time-varying zoom or an anchored camera), so resolve them
        # per sample.
        if frame.camera is not None:
            zoom = frame.camera.zoom_at(ss) if callable(frame.camera.zoom) else frame.zoom
            pan = frame.camera.pan_at(ss) if callable(frame.camera.pan) else frame.camera.pan
            pts = frame.camera.apply(pts, zoom=zoom, pan=pan)
        elif frame.zoom is not None:
            pts = pts * frame.zoom
        if self.relative_to is not None:
            pts = pts + _vec3(frame.pos[sysm.resolve(self.relative_to)])
        ss, pts = ss[act], pts[act]
        col = self._colour(frame)
        n_seg = len(self.segments)
        if len(pts) < 2:
            for sg in self.segments:
                sg.clear_points()
            return
        # segment boundaries at equal steps of progress, so the fade follows time, not vertex count
        edges = np.concatenate([[0], np.searchsorted(ss, np.linspace(s0, s, n_seg + 1)[1:-1]), [len(pts) - 1]])
        for i, sg in enumerate(self.segments):
            a, b = edges[i], edges[i + 1] + 1
            chunk = pts[a:b]
            if len(chunk) < 2:
                sg.clear_points()
                continue
            sg.set_points_as_corners(chunk)
            sg.set_stroke(col, width=self.width, opacity=self.opacity * (i + 1) / n_seg)

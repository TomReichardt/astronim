"""Recent path of a node, drawn as a fading trail."""

import numpy as np
from manim import VMobject

from ...quantities import parse_color
from ..base import Artist, resolve, sample_path, to_manim_color, vec3, within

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
        that node's barycentre, riding along with it, which turns the lab-frame
        spiral into the closed orbit about it.
    orbits : tuple, optional
        ``(group, n)``: trail covers the last ``n`` visual orbits of that group
        (so it stays a sensible length however fast things turn).
    window : float, optional
        Otherwise: trail covers this much animation progress.
    stroke_color : str or tuple, optional
        None = the body's own colour at the moment (or ``fallback`` for
        non-bodies).
    n_points : int, optional
        Base number of samples.
    segments : int, optional
        Number of fade steps; the trail fades towards its tail in equal steps
        of progress (time).
    stroke_width : float, optional
        Stroke width.
    opacity : float, optional
        Stroke opacity.
    fallback : str, optional
        Colour for non-body nodes when ``color`` is None.
    turn_tol : float, optional
        Adaptive-refinement turn threshold (radians).
    max_points : int, optional
        Maximum number of samples.
    name : str, optional
        Artist name, used by ``view.find(...)``.  Defaults to ``"trail"``.
    """

    relative_to = None
    orbits = None
    window = 0.05
    n_points = 120
    segments = 8
    stroke_width = 2.0
    opacity = 0.85
    stroke_color = None
    fallback = "lightgrey"
    turn_tol = 0.08
    max_points = 900
    dynamic = ("stroke_width", "opacity", "stroke_color")
    #: A trail draws a history, not the node: it keeps the path up to the
    #: moment the node stopped existing, and drops the samples after it.
    follows = False

    def __init__(self, subject, *, name="trail", **style):
        super().__init__(subject, name=name, **style)
        # Resolve the group to its orbit placement once, so the per-frame path
        # does no lookup.
        self._orbit = None
        if self.orbits is not None:
            from ...placements import orbit_of

            group, n = self.orbits
            self._orbit = orbit_of(group)
            if self._orbit is None:
                raise ValueError(f"{group.name!r} has no orbit to trail")
            self._orbit_n = n
            # The trail belongs to the orbit, so it stops drawing when the orbit does.
            self.visible = within(self._orbit.window)
        # ``segments`` is the count; the instance attribute of the same name is
        # the list of mobjects, one per fade step.
        self.segments = [VMobject() for _ in range(self.segments)]
        for sg in self.segments:
            self.add(sg)

    def _colour(self, frame):
        if self.stroke_color is not None:
            return to_manim_color(parse_color(resolve(self.stroke_color, frame)))
        props = frame.props.get(self.subject)
        if props is not None:
            return to_manim_color(props["color"])
        return to_manim_color(parse_color(self.fallback))

    def update_from_frame(self, frame):
        sysm, s = frame.system, frame.progress
        style = self.now(frame)
        s0 = float(self._orbit.s_back(s, self._orbit_n)) if self._orbit is not None else max(0.0, s - self.window)
        if s - s0 < 1e-9:
            for sg in self.segments:
                sg.clear_points()
            return
        ss, pts, act = sample_path(
            sysm,
            self.subject,
            s0,
            s,
            n_points=self.n_points,
            relative_to=self.relative_to,
            turn_tol=self.turn_tol,
            max_points=self.max_points,
        )
        # sample_path works in the system's own units; to_scene converts them to
        # scene units.  The camera does the projecting.
        pts = frame.to_scene(pts)
        if self.relative_to is not None:
            pts = pts + vec3(frame.get_node_state(self.relative_to).pos)
        ss, pts = ss[act], pts[act]
        col = self._colour(frame)
        width = style["stroke_width"]
        opacity = style["opacity"]
        n_seg = len(self.segments)
        if len(pts) < 2:
            for sg in self.segments:
                sg.clear_points()
            return
        # segment boundaries at equal steps of progress, so the fade follows time, not vertex count
        edges = np.concatenate([[0], np.searchsorted(ss, np.linspace(s0, s, n_seg + 1)[1:-1]), [len(pts) - 1]])
        rgb = col.to_rgb()
        for i, sg in enumerate(self.segments):
            a, b = edges[i], edges[i + 1] + 1
            chunk = pts[a:b]
            if len(chunk) < 2:
                sg.clear_points()
                continue
            sg.set_points_as_corners(chunk)
            # A segment is one flat colour, so its rgba array is a single row.
            # Writing it directly skips ``set_stroke``'s rebuild through a
            # Python list comprehension, which is the bulk of the cost.
            rgba = np.empty((1, 4))
            rgba[0, :3] = rgb
            rgba[0, 3] = opacity * (i + 1) / n_seg
            sg.stroke_rgbas = rgba
            sg.stroke_width = width
            sg.stroke_opacity = 1.0

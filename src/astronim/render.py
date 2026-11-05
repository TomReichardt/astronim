"""manim rendering layer.

``SystemView`` is a mobject that owns a progress tracker and a list of
*artists*.  Each frame it evaluates the ``System`` once and hands the
resulting ``Frame`` to every artist; artists decide how to draw it.  Add
your own by subclassing :class:`Artist` (or just :class:`SphereArtist`)
and overriding ``update``.

    view = SystemView(system, default_artists(system, guides=True))
    self.add(view)
    play_progress(self, view, run_time=40)
"""

import numpy as np
from manim import (
    UL,
    UP,
    Annulus,
    Circle,
    ManimColor,
    Text,
    ValueTracker,
    VGroup,
    VMobject,
    linear,
)

from .orbit.group import OrbitPlacement
from .quantities import parse_color

__all__ = [
    "Artist",
    "SphereArtist",
    "TrailArtist",
    "sample_path",
    "OrbitGuideArtist",
    "BarycentreArtist",
    "RingArtist",
    "LabelArtist",
    "ClockArtist",
    "SystemView",
    "default_artists",
    "play_progress",
    "to_manim_color",
]


def to_manim_color(rgb):
    """Convert an RGB array in ``[0, 1]`` to a manim colour.

    Parameters
    ----------
    rgb : array_like
        Shape ``(3,)`` RGB values in ``[0, 1]``.

    Returns
    -------
    ManimColor
        The corresponding manim colour.
    """
    rgb = tuple(float(x) for x in np.clip(np.asarray(rgb, dtype=float), 0.0, 1.0))
    return ManimColor.from_rgb(rgb)


def _vec3(x):
    return np.asarray(x, dtype=float).reshape(3)


class Artist:
    """Draws one aspect of the system.

    ``self.mob`` is what gets added to the scene.

    Attributes
    ----------
    mob : VGroup
        The mobject added to the scene.
    """

    def __init__(self):
        self.mob = VGroup()

    def update(self, frame):
        """Redraw this artist from a frame.

        Parameters
        ----------
        frame : Frame
            The evaluated frame.
        """
        raise NotImplementedError


class SphereArtist(Artist):
    """A body as a filled disc whose size, colour and opacity follow its quantities.

    ``fill_key`` / ``opacity_key`` name the body properties to bind (defaults
    ``'color'`` and ``'opacity'``), so e.g. ``SphereArtist(star,
    fill_key="surface_color")`` works with any property you attached to the
    body.  Radius comes from ``frame.radius`` (already mapped by
    ``System.radius_map``) times ``radius_scale``.  ``glow`` adds a soft
    halo of that relative size.

    Parameters
    ----------
    body : Body
        The body to draw.
    fill_key : str, optional
        Body property to use for the fill colour.
    opacity_key : str, optional
        Body property to use for the opacity.
    radius_scale : float, optional
        Multiplier on the mapped radius.
    min_radius : float, optional
        Minimum scene radius.
    glow : float, optional
        Relative size of a soft halo (0 = none).
    z_index : int, optional
        Manim z-index for the disc.
    """

    def __init__(
        self,
        body,
        *,
        fill_key="color",
        opacity_key="opacity",
        radius_scale=1.0,
        min_radius=0.03,
        glow=0.0,
        z_index=None,
    ):
        super().__init__()
        self.body = body
        self.fill_key, self.opacity_key = fill_key, opacity_key
        self.radius_scale, self.min_radius, self.glow = radius_scale, min_radius, glow
        self.disc = Circle(radius=1.0, stroke_width=0, fill_opacity=1.0)
        self._unit = self.disc.points.copy()
        self.halo = None
        if glow > 0:
            self.halo = Circle(radius=1.0, stroke_width=0, fill_opacity=0.0)
            self.mob.add(self.halo)
        self.mob.add(self.disc)
        if z_index is not None:
            self.mob.set_z_index(z_index)

    def update(self, frame):
        b = self.body
        p = _vec3(frame.pos[b])
        r = max(float(frame.radius[b]) * self.radius_scale, self.min_radius)
        props = frame.props[b]
        col = to_manim_color(props[self.fill_key])
        op = float(np.clip(props[self.opacity_key], 0, 1)) * (1.0 if bool(frame.active[b]) else 0.0)
        self.disc.set_points(self._unit * r + p)
        self.disc.set_fill(col, opacity=op)
        if self.halo is not None:
            self.halo.set_points(self._unit * r * (1.0 + self.glow) + p)
            self.halo.set_fill(col, opacity=0.22 * op)


def _vertex_turns(p):
    """Direction change (rad) at each interior vertex of a polyline.

    Parameters
    ----------
    p : ndarray
        Shape ``(n, 3)`` polyline points.

    Returns
    -------
    ndarray
        Shape ``(n-2,)`` turn angles; 0 where a segment is degenerate.
    """
    d = np.diff(p[:, :2], axis=0)
    length = np.linalg.norm(d, axis=1)
    ang = np.arctan2(d[:, 1], d[:, 0])
    turn = np.abs((np.diff(ang) + np.pi) % (2.0 * np.pi) - np.pi)
    return np.where((length[:-1] > 1e-9) & (length[1:] > 1e-9), turn, 0.0)


def sample_path(system, node, s0, s1, *, n_points=120, relative_to=None, turn_tol=0.08, max_points=900, passes=5):
    """Sample a node's on-screen path so it draws as a smooth curve.

    Starts from ``n_points`` samples uniform in progress and repeatedly halves
    the segments next to any vertex where the path turns by more than
    ``turn_tol`` radians.  Circular and gentle orbits cost one evaluation;
    sharp features, such as the fast periapsis passage of a very eccentric
    orbit, get dense samples exactly where they are needed.

    Parameters
    ----------
    system : System
        The system.
    node : str or Node
        The node to sample.
    s0, s1 : float
        Progress range to sample.
    n_points : int, optional
        Initial number of samples.
    relative_to : str or Node, optional
        If given, points are relative to this node's barycentre (with that
        barycentre at the origin).
    turn_tol : float, optional
        Turn threshold (radians) that triggers refinement.
    max_points : int, optional
        Maximum number of samples.
    passes : int, optional
        Maximum number of refinement passes.

    Returns
    -------
    tuple of ndarray
        ``(progress, points, active)``, all aligned; ``points`` are relative
        to ``relative_to``'s barycentre if given.
    """
    node = system.resolve(node)
    rel = system.resolve(relative_to) if relative_to is not None else None
    ss = np.linspace(s0, s1, n_points)
    for i in range(passes + 1):
        fr = system.evaluate(ss, with_props=False)
        p = fr.pos[node] - (fr.pos[rel] if rel is not None else 0.0)
        if i == passes:
            break
        turn = _vertex_turns(p)
        bad = np.nonzero(turn > turn_tol)[0] + 1  # interior vertex indices
        if len(bad) == 0:
            break
        seg = np.zeros(len(ss) - 1, dtype=bool)
        seg[bad - 1] = True
        seg[bad] = True
        if len(ss) + int(seg.sum()) > max_points:
            break
        ss = np.sort(np.concatenate([ss, 0.5 * (ss[:-1] + ss[1:])[seg]]))
    return ss, p, fr.active[node]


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
            curve.set_points_as_corners(pts)
            curve.set_stroke(self.col, width=self.width, opacity=self.opacity if on else 0.0)


class BarycentreArtist(Artist):
    """A small marker at a group's barycentre.

    Parameters
    ----------
    group : str or Group
        The group to mark.
    radius : float, optional
        Marker radius in scene units.
    color : str or tuple, optional
        Marker colour.
    opacity : float, optional
        Marker opacity.
    """

    def __init__(self, group, *, radius=0.03, color="white", opacity=0.6):
        super().__init__()
        self.group = group
        self.col, self.opacity = to_manim_color(parse_color(color)), opacity
        self.dot = Circle(radius=1.0, stroke_width=0, fill_opacity=1.0)
        self._unit = self.dot.points.copy() * radius
        self.mob.add(self.dot)

    def update(self, frame):
        g = frame.system.resolve(self.group)
        on = bool(frame.active[g])
        self.dot.set_points(self._unit + _vec3(frame.pos[g]))
        self.dot.set_fill(self.col, opacity=self.opacity if on else 0.0)


class RingArtist(Artist):
    """A continuous ring (annulus) around a parent body.

    Draws the ring bands of a :class:`~astronim.orbit.group.RingGroup`
    as filled annuli centred on the parent body.  The ring is a visual
    feature, not a set of discrete bodies, so it rides along with the
    parent rather than being a set of orbiting dots.

    Parameters
    ----------
    group : str or RingGroup
        The ring group to draw.
    """

    def __init__(self, group):
        super().__init__()
        self.group = group
        self._built = False

    def _build(self, frame):
        g = frame.system.resolve(self.group)
        for band in g.bands:
            inner = float(frame.system.sep_map(band["inner"]))
            outer = float(frame.system.sep_map(band["outer"]))
            ann = Annulus(
                inner_radius=inner,
                outer_radius=outer,
                fill_opacity=1.0,
                stroke_width=0,
            )
            self.mob.add(ann)
        self._built = True

    def update(self, frame):
        g = frame.system.resolve(self.group)
        on = bool(frame.active[g])
        if not self._built:
            self._build(frame)
        centre = _vec3(frame.pos[g])
        for ann, band in zip(self.mob, g.bands, strict=False):
            ann.move_to(centre)
            ann.set_fill(
                to_manim_color(parse_color(band.get("color", "grey"))),
                opacity=band.get("opacity", 0.6) if on else 0.0,
            )


class LabelArtist(Artist):
    """Text label that follows a body (hidden while the body is inactive).

    Parameters
    ----------
    body : Body
        The body to label.
    text : str, optional
        Label text (defaults to the body's name).
    font_size : float, optional
        Font size.
    gap : float, optional
        Gap between the body and the label.
    color : str or tuple, optional
        Text colour.
    """

    def __init__(self, body, text=None, *, font_size=20, gap=0.12, color="white"):
        super().__init__()
        self.body, self.gap = body, gap
        self.text = Text(text or body.name, font_size=font_size, color=to_manim_color(parse_color(color)))
        self.mob.add(self.text)

    def update(self, frame):
        p = _vec3(frame.pos[self.body])
        r = max(float(frame.radius[self.body]), 0.03)
        self.text.move_to(p + UP * (r + self.gap + self.text.height / 2))
        self.text.set_opacity(1.0 if bool(frame.active[self.body]) else 0.0)


class ClockArtist(Artist):
    """Readout of simulation time.

    Parameters
    ----------
    fmt : callable, optional
        Maps simulation time -> string (default ``"t = {t:.4g}"``).
    font_size : float, optional
        Font size.
    corner : manim direction, optional
        Screen corner for the readout.
    """

    def __init__(self, fmt=None, *, font_size=24, corner=UL):
        super().__init__()
        self.fmt = fmt or (lambda t: f"t = {t:.4g}")
        self.font_size, self.corner = font_size, corner
        self._last = None
        self.text = Text(self.fmt(0.0), font_size=font_size).to_corner(corner)
        self.mob.add(self.text)

    def update(self, frame):
        label = self.fmt(float(frame.t))
        if label != self._last:
            self._last = label
            self.text.become(Text(label, font_size=self.font_size).to_corner(self.corner))


class SystemView(VGroup):
    """Mobject that renders a ``System``.

    Animate ``view.progress`` from 0 to 1.

    Parameters
    ----------
    system : System
        The system to render.
    artists : iterable of Artist, optional
        Artists to use (defaults to :func:`default_artists`).
    progress : float, optional
        Initial progress value.
    **kwargs
        Passed to ``VGroup``.

    Attributes
    ----------
    progress : ValueTracker
        The animation progress.
    """

    def __init__(self, system, artists=None, progress: float = 0.0, **kwargs):
        super().__init__(**kwargs)
        self.system = system
        self.progress = ValueTracker(progress)
        self.artists = list(artists) if artists is not None else default_artists(system)
        for a in self.artists:  # list order is draw order
            self.add(a.mob)
        self.add_updater(lambda m: m.refresh())
        self.refresh()

    def refresh(self):
        frame = self.system.evaluate(self.progress.get_value())
        for a in self.artists:
            a.update(frame)
        return self


def default_artists(
    system,
    *,
    trails=True,
    trail_orbits=0.85,
    trail_frame="lab",
    guides=False,
    barycentres=False,
    labels=False,
    glow=0.0,
):
    """A sensible starting set of artists; build your own list for full control.

    Trails: every child of every group (bodies and sub-system barycentres)
    leaves a trail covering the last ``trail_orbits`` visual orbits of the
    group it belongs to.  ``trail_frame="lab"`` (default) draws them in the
    static screen frame, exactly where things have been on screen;
    ``"parent"`` draws each relative to its parent group's barycentre
    (riding along with it), which shows the closed orbit instead.

    Parameters
    ----------
    system : System
        The system.
    trails : bool, optional
        Whether to include trails.
    trail_orbits : float, optional
        Number of visual orbits each trail covers.
    trail_frame : str, optional
        ``"lab"`` or ``"parent"`` (see above).
    guides : bool, optional
        Whether to include orbit guides.
    barycentres : bool, optional
        Whether to include barycentre markers.
    labels : bool, optional
        Whether to include body labels.
    glow : float, optional
        Relative halo size for the sphere artists.

    Returns
    -------
    list of Artist
        The artist list.
    """
    if trail_frame not in ("lab", "parent"):
        raise ValueError("trail_frame must be 'lab' or 'parent'")
    out = []
    if guides:
        out += [OrbitGuideArtist(g) for g in system.orbit_groups]
    if trails:
        for g in system.orbit_groups:
            for child in (g.a, g.b):
                out.append(
                    TrailArtist(child, relative_to=g if trail_frame == "parent" else None, orbits=(g, trail_orbits))
                )
    if barycentres:
        out += [BarycentreArtist(g) for g in system.orbit_groups]
    out += [RingArtist(g) for g in system.ring_groups]
    out += [SphereArtist(b, glow=glow) for b in system.bodies]
    if labels:
        out += [LabelArtist(b) for b in system.bodies]
    return out


def play_progress(scene, view, *, to=1.0, run_time=10.0, start=None, rate_func=linear):
    """Run the animation from ``start`` (default: current) to ``to`` over ``run_time`` seconds.

    Call it several times with different run_times to speed up or slow down
    parts of the evolution on top of the system's TimeMap.

    Parameters
    ----------
    scene : Scene
        The manim scene.
    view : SystemView
        The view to animate.
    to : float, optional
        Target progress.
    run_time : float, optional
        Animation duration in seconds.
    start : float, optional
        Starting progress (default: current).
    rate_func : callable, optional
        Manim rate function.
    """
    if start is not None:
        view.progress.set_value(start)
        view.refresh()
    scene.play(view.progress.animate.set_value(to), run_time=run_time, rate_func=rate_func)

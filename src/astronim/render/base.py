"""Base classes and helpers for the manim rendering layer.

:class:`Artist` is the base class for anything that draws one aspect of
a :class:`~astronim.systems.base.System`.  It is a manim ``VGroup``, so
an artist *is* a mobject: ``set_opacity``, ``move_to``, ``animate`` and
every other manim operation work on it directly.  ``to_manim_color`` and
``vec3`` are small helpers shared by the artists; ``sample_path``
samples a node's on-screen path so it can be drawn as a smooth curve;
``resolve`` turns a style attribute into a value for one frame.

An artist's look lives in its own attributes, so two artists of the same
class on one node are styled independently.  Any attribute may be a
plain value, a :class:`~astronim.quantities.Quantity`, or any callable
``t -> value``; :func:`resolve` evaluates those per frame, so the look
can follow the physics.

An artist draws in the system's own 3D space: positions come from the
frame already converted to scene units, and the camera projects them.
A flat shape like a disc or a label therefore lies in the plane it was
built in and is foreshortened when the camera tilts.  To keep a mobject
facing the camera instead, pass it to :func:`pin_to_frame` with
``billboard=True``, or call ``camera.add_fixed_orientation_mobjects``
yourself.
"""

import copy

import numpy as np
from manim import ManimColor, VGroup

__all__ = ["Artist", "pin_to_frame", "to_manim_color", "vec3", "sample_path", "resolve"]


def pin_to_frame(camera, mobject, *, billboard=False):
    """Keep ``mobject``'s whole family registered on ``camera``.

    manim's ``add_fixed_in_frame_mobjects`` and
    ``add_fixed_orientation_mobjects`` register every submobject that
    exists *at the moment you call them*.  A ``Text`` that is later
    rebuilt with ``become`` gets brand new glyph submobjects, and those
    are not in the registry -- so they are projected like ordinary
    geometry and drift, rotate or foreshorten while the rest of the text
    stays put.  The same happens to a ``DecimalNumber`` whose digit count
    changes.

    This installs an updater that re-registers whenever the family
    changes, so the registry always matches what is actually drawn.

    The updater must run *after* whatever rebuilds the mobject.  A
    ``SystemView`` refreshes its artists from its own updater, and manim
    runs a parent's updaters before its children's, so an updater on the
    artist is already late enough.

    Parameters
    ----------
    camera : Camera
        The scene's camera.  A camera without the fixed-mobject API (the
        plain 2D one) is ignored, so this is safe to call anywhere.
    mobject : Mobject
        The mobject to keep registered.
    billboard : bool, optional
        Register for fixed *orientation* (face the viewer) instead of
        fixed *position* (stay put on screen).

    Returns
    -------
    Mobject
        ``mobject``, for chaining.
    """
    if billboard:
        add = getattr(camera, "add_fixed_orientation_mobjects", None)
        remove = getattr(camera, "remove_fixed_orientation_mobjects", None)
    else:
        add = getattr(camera, "add_fixed_in_frame_mobjects", None)
        remove = getattr(camera, "remove_fixed_in_frame_mobjects", None)
    if add is None:
        return mobject

    known = set()

    def sync(m, _dt=0):
        nonlocal known
        family = set(m.get_family())
        if family == known:
            return
        if family - known:
            add(*(family - known))
        if remove is not None and known - family:
            remove(*(known - family))
        known = family

    mobject.add_updater(sync)
    sync(mobject)
    return mobject


def resolve(value, frame):
    """Resolve a style attribute for one frame.

    A style attribute is either a plain value or something time-varying:
    a :class:`~astronim.quantities.Quantity`, a
    :class:`~astronim.quantities.ColorQuantity`, or any callable
    ``t -> value``.  Callables are evaluated at the frame's simulation
    time, so an artist's look can follow the physics::

        star.artist("sphere").glow = Quantity.linear(0.2, 1.0)

    Parameters
    ----------
    value : object
        The attribute value.
    frame : Frame
        The frame being drawn.

    Returns
    -------
    object
        ``value`` itself if it is not callable, otherwise its value at
        the frame's simulation time.
    """
    if callable(value):
        return value(frame.now)
    return value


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


def vec3(x):
    """Coerce a position to a plain ``(3,)`` float array.

    Frames carry positions as ``(..., 3)`` arrays so they can be
    evaluated in bulk, but an artist drawing one mobject wants a single
    point.  This flattens the common case and raises if the input is not
    a single 3-vector, which catches a batch frame reaching an artist
    that expected a scalar one.

    Parameters
    ----------
    x : array_like
        A single 3-vector.

    Returns
    -------
    ndarray
        Shape ``(3,)``, dtype float.
    """
    return np.asarray(x, dtype=float).reshape(3)


def _copy_keeping_nodes(value, memo):
    """Deepcopy ``value``, but keep any :class:`~astronim.nodes.Node` as-is.

    An artist's attributes are mostly mobjects and style values, which
    should be copied, plus references to the nodes it draws, which must
    not be.  Nodes can also be nested inside a container (a trail holds
    ``orbits=(group, n)``), so containers are rebuilt element by element
    rather than deep-copied wholesale.

    Parameters
    ----------
    value : object
        The attribute value to copy.
    memo : dict
        The ``deepcopy`` memo, so shared submobjects stay shared.

    Returns
    -------
    object
        A copy of ``value`` with node references preserved.
    """
    from ..nodes import Node

    if isinstance(value, Node):
        return value
    if isinstance(value, tuple):
        return tuple(_copy_keeping_nodes(v, memo) for v in value)
    if isinstance(value, list):
        return [_copy_keeping_nodes(v, memo) for v in value]
    if isinstance(value, dict):
        return {k: _copy_keeping_nodes(v, memo) for k, v in value.items()}
    return copy.deepcopy(value, memo)


class Artist(VGroup):
    """Draws one aspect of the system.

    An artist *is* a manim mobject, so everything manim knows how to do
    to a mobject works on it directly::

        star.artist("sphere").set_opacity(0.5)
        star.artist("sphere").move_to(ORIGIN)

    Subclasses build their submobjects in ``__init__`` and override
    :meth:`update_from_frame` to redraw themselves from a frame.

    An artist's look lives in its own attributes, so two artists of the
    same class on one node are styled independently::

        star.artists = [
            SphereArtist(star, glow=0.9),
            SphereArtist(star, glow=0.2, name="inner"),
        ]

    Any attribute may be a plain value or something time-varying (a
    :class:`~astronim.quantities.Quantity` or a callable ``t -> value``);
    :func:`resolve` evaluates those per frame.

    Attributes
    ----------
    name : str
        What this artist draws (``"sphere"``, ``"label"``, ``"guide"``,
        ...).  This is manim's own ``Mobject.name``, so it also shows up
        in ``repr``.  It is not a key: several artists may share a name,
        and :meth:`~astronim.nodes.Node.artist` returns the first.  Pass
        a different ``name`` when a node has two artists of one class.
    visible : bool, Quantity, or callable
        Whether to draw this artist.  May be time-varying, so an artist
        can fade in or out with the physics.
    """

    def __init__(self, *, name=None, **kwargs):
        super().__init__(name=name, **kwargs)
        self.visible = True
        #: Whether this artist draws a flat shape that should always face
        #: the viewer.  A body is a sphere, so its disc must stay circular
        #: however the camera is tilted; a ring or a disc really does lie
        #: in a plane, so it must foreshorten.  ``SystemView.add_to``
        #: reads this and asks the camera to billboard the artist.
        self.billboard = False
        #: Whether this artist is screen furniture -- a clock, a caption --
        #: that must stay put on screen however the camera moves.
        #: ``SystemView.add_to`` reads this and pins the artist to the
        #: frame.
        self.hud = False

    def __deepcopy__(self, memo):
        """Copy this artist, keeping the nodes it draws.

        An artist holds references to the nodes it draws (``self.body``,
        ``self.group``, ...).  A plain deepcopy would duplicate those
        nodes too, and the copy would then look up a node that is not in
        the system.  Nodes are therefore shared, and everything else --
        the mobjects, the style attributes -- is copied.

        This is what lets two views of one system coexist: each gets its
        own mobjects, so redrawing one does not move the other's.
        """
        cls = self.__class__
        new = cls.__new__(cls)
        memo[id(self)] = new
        for key, value in self.__dict__.items():
            new.__dict__[key] = _copy_keeping_nodes(value, memo)
        return new

    def shown(self, frame):
        """Whether this artist should be drawn for ``frame``.

        Parameters
        ----------
        frame : Frame
            The evaluated frame.

        Returns
        -------
        bool
            ``visible`` resolved for this frame.
        """
        return bool(resolve(self.visible, frame))

    def update_from_frame(self, frame):
        """Redraw this artist from a frame.

        The frame is a complete description of the system at one instant,
        so this is a *synchronisation*, not an increment: read the state
        you need and write it onto your submobjects.  It is called once
        per frame by :class:`~astronim.render.SystemView`, which has
        already evaluated the system and mapped positions and radii into
        scene units.

        Parameters
        ----------
        frame : Frame
            The evaluated frame.
        """
        raise NotImplementedError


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


def sample_path(
    system,
    node,
    s0,
    s1,
    *,
    n_points=120,
    relative_to=None,
    turn_tol=0.08,
    max_points=900,
    passes=5,
):
    """Sample a node's on-screen path so it draws as a smooth curve.

    Starts from ``n_points`` samples uniform in progress and repeatedly halves
    the segments next to any vertex where the path turns by more than
    ``turn_tol`` radians.  Circular and gentle orbits cost one evaluation;
    sharp features, such as the fast periapsis passage of a very eccentric
    orbit, get dense samples exactly where they are needed.

    The path is sampled in the system's own units (log-compressed when the
    system was built with ``log=True``).  Callers that need scene units
    should map the result through the view's scale.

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

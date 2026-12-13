"""Base classes and helpers for the manim rendering layer.

:class:`Artist` is the base class for anything that draws one aspect of a
:class:`~astronim.systems.base.System`.  It is a manim ``VGroup``, so an artist
*is* a mobject.

An artist's look lives in its own class attributes, so two artists of the same
class are styled independently and a style keyword the class does not declare is
a ``TypeError`` rather than a silently dead attribute.  Any attribute may be a
plain value, a :class:`~astronim.quantities.Quantity`, or any callable
``t -> value``; :func:`resolve` evaluates those per frame.

An artist draws in the system's own 3D space: positions come from the frame
already converted to scene units, and the camera projects them.  To keep a
mobject facing the camera instead, set ``space = "billboard"``; to pin it to the
screen, set ``space = "hud"``.
"""

import copy

import numpy as np
from manim import ManimColor, VGroup

__all__ = [
    "Artist",
    "Wrapped",
    "on_frame",
    "pin_to_frame",
    "unpin_from_frame",
    "to_manim_color",
    "vec3",
    "flat3",
    "binary_frame",
    "camera_axes",
    "sample_path",
    "resolve",
    "drawn_radius",
    "within",
]


def pin_to_frame(camera, mobject, *, billboard=False):
    """Keep ``mobject``'s whole family registered on ``camera``.

    manim's ``add_fixed_in_frame_mobjects`` and
    ``add_fixed_orientation_mobjects`` register every submobject that exists *at
    the moment you call them*.  A ``Text`` later rebuilt with ``become`` gets
    brand new glyph submobjects, and those are not in the registry -- so they are
    projected like ordinary geometry and drift while the rest of the text stays
    put.

    This installs an updater that re-registers whenever the family changes.  It
    must run *after* whatever rebuilds the mobject; a ``SystemView`` refreshes
    its artists from its own updater, and manim runs a parent's updaters before
    its children's, so an updater on the artist is already late enough.

    Parameters
    ----------
    camera : Camera
        The scene's camera.  A camera without the fixed-mobject API (the plain
        2D one) is ignored.
    mobject : Mobject
        The mobject to keep registered.
    billboard : bool, optional
        Register for fixed *orientation* (face the viewer) instead of fixed
        *position* (stay put on screen).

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

    # A billboard is oriented about its ``anchor``, not about its bounding-box
    # centre.  The two differ for an asymmetric shape under tilt: the lobe's
    # centre is not the donor, so orienting about it would slide the star off
    # its own position.  The anchor is a live attribute, so the camera reads it
    # fresh on every projection.  Only the billboard registry takes a centre.
    anchor = getattr(mobject, "anchor", None)
    extra = {"center_func": lambda: mobject.anchor} if billboard and anchor is not None else {}

    known = set()

    def sync(m, _dt=0):
        nonlocal known
        family = set(m.get_family())
        if family == known:
            return
        if family - known:
            add(*(family - known), **extra)
        if remove is not None and known - family:
            remove(*(known - family))
        known = family

    mobject.add_updater(sync)
    # Remembered so ``unpin_from_frame`` can take it off again.
    mobject._pin_updater = sync
    sync(mobject)
    return mobject


def unpin_from_frame(camera, mobject, *, billboard=False):
    """Undo :func:`pin_to_frame`.

    Removing an artist from a view has to take its pinning with it, or the camera
    keeps a reference to a mobject that is no longer drawn.

    Parameters
    ----------
    camera : Camera
        The scene's camera.  A camera without the fixed-mobject API is ignored.
    mobject : Mobject
        The mobject to unpin.
    billboard : bool, optional
        Which registry to leave, matching the ``billboard`` argument that pinned
        it.

    Returns
    -------
    Mobject
        ``mobject``, for chaining.
    """
    if billboard:
        remove = getattr(camera, "remove_fixed_orientation_mobjects", None)
    else:
        remove = getattr(camera, "remove_fixed_in_frame_mobjects", None)
    if remove is None:
        return mobject
    # The updater ``pin_to_frame`` installed is what keeps re-registering the
    # family, so it has to go too.
    updater = getattr(mobject, "_pin_updater", None)
    if updater is not None:
        mobject.remove_updater(updater)
        mobject._pin_updater = None
    remove(*mobject.get_family())
    return mobject


def resolve(value, frame):
    """Resolve a style attribute for one frame.

    A style attribute is either a plain value or something time-varying: a
    :class:`~astronim.quantities.Quantity`, a
    :class:`~astronim.quantities.ColorQuantity`, any callable ``t -> value``, or
    a manim ``ValueTracker``.  Callables are evaluated at the frame's simulation
    time; a tracker is read with ``get_value()``, which is what makes
    ``self.play(tracker.animate.set_value(...))`` animate a style.

    A ``Quantity`` is callable and has no ``get_value``; a ``ValueTracker`` has
    ``get_value`` and is not callable.  So both are tested, and neither form
    shadows the other.

    Unlike :meth:`Artist.now`, which resolves an artist's whole declared style
    surface into a dict, this resolves one value you already hold.

    Parameters
    ----------
    value : object
        The attribute value.
    frame : Frame
        The frame being drawn.

    Returns
    -------
    object
        ``value`` itself if it is neither callable nor a tracker, otherwise its
        value at the frame's simulation time.
    """
    if callable(value):
        return value(frame.now)
    if hasattr(value, "get_value"):
        return value.get_value()
    return value


def within(window):
    """A ``visible`` callable that is true only inside a simulation-time window.

    An artist that belongs to a placement with a finite window (an orbit that
    ends at a release) should stop drawing when the placement does.  Pass the
    result as ``visible``.

    Parameters
    ----------
    window : tuple of float
        ``(lo, hi)`` simulation-time bounds, inclusive at ``lo`` and exclusive at
        ``hi``.

    Returns
    -------
    callable
        ``t -> bool``.
    """
    lo, hi = window
    return lambda t: bool(lo <= t < hi)


def drawn_radius(radius, minimum):
    """The radius to draw a body at, given a minimum drawn size.

    A body smaller than ``minimum`` is drawn at ``minimum`` so it stays visible,
    but a radius of exactly 0 means "not drawn" and stays 0.  Without that rule
    a destroyed star would keep a visible dot, and a tiny positive radius would
    be indistinguishable from none.

    Parameters
    ----------
    radius : float
        The body's radius in scene units.
    minimum : float
        The smallest radius to draw a visible body at.

    Returns
    -------
    float
        ``0.0`` for a zero radius, otherwise at least ``minimum``.
    """
    radius = float(radius)
    return 0.0 if radius == 0.0 else max(radius, float(minimum))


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


def binary_frame(frame, a, b):
    """The geometry of the pair ``a``, ``b``: direction, separation and mass ratio.

    The one place that turns two nodes into the numbers a Roche shape needs, so
    the star, the stream and the disc cannot disagree about them.

    Parameters
    ----------
    frame : Frame
        The evaluated frame.
    a, b : Node
        The donor and the accretor, in that order.

    Returns
    -------
    tuple
        ``(e1, sep, q)``: the unit vector from ``a`` to ``b``, their separation
        in scene units, and ``m_b / m_a``. ``e1`` is ``+x`` when they coincide.
    """
    pa, pb = vec3(frame.get_node_state(a).pos), vec3(frame.get_node_state(b).pos)
    d = pb - pa
    sep = float(np.linalg.norm(d))
    e1 = d / sep if sep > 1e-9 else np.array([1.0, 0.0, 0.0])
    m_a = float(frame.system.resolve(a).mass_at(frame.now))
    m_b = float(frame.system.resolve(b).mass_at(frame.now))
    return e1, sep, m_b / m_a if m_a > 0.0 else 1.0


def vec3(x):
    """Coerce a position to a plain ``(3,)`` float array.

    Frames carry positions as ``(..., 3)`` arrays so they can be evaluated in
    bulk, but an artist drawing one mobject wants a single point.  This raises if
    the input is not a single 3-vector, which catches a batch frame reaching an
    artist that expected a scalar one.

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


def flat3(points2d):
    """Lift ``(N, 2)`` points to the ``z = 0`` plane as ``(N, 3)``.

    Billboard artists draw in the plane, but manim's mobjects are 3D: a gradient
    fill asks for the mobject's centre, and that indexes the third column.  A 2D
    array raises ``IndexError`` deep in the camera, so every artist that builds
    points from a 2D outline goes through here.

    Parameters
    ----------
    points2d : array_like
        Shape ``(N, 2)``.

    Returns
    -------
    ndarray
        Shape ``(N, 3)``, dtype float.
    """
    p = np.asarray(points2d, dtype=float)
    return np.column_stack([p, np.zeros(len(p))])


def camera_axes(camera):
    """The camera's screen axes as ``(right, up)`` unit 3-vectors.

    A billboard artist draws a flat shape in the plane the viewer sees, so it
    needs to know which way that plane is.  manim's camera already knows: the
    first two rows of its rotation matrix are the screen's ``x`` and ``y``.

    ``generate_rotation_matrix`` rather than ``get_rotation_matrix``: the latter
    is a cached value that can lag a frame behind a camera move.

    Parameters
    ----------
    camera : Camera or None
        The scene's camera.  ``None``, or a camera without a rotation matrix
        (the plain 2D one), gives the face-on axes.

    Returns
    -------
    tuple of ndarray
        ``(right, up)``, each a unit 3-vector.
    """
    make = getattr(camera, "generate_rotation_matrix", None)
    if make is None:
        return np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    rotation = np.asarray(make(), dtype=float)
    return rotation[0], rotation[1]


def _style_names(cls):
    """The style attributes ``cls`` declares as class attributes.

    The ones that may be set from outside are exactly the ones the class declares
    with a default; anything else is a typo, so :meth:`Artist.__init__` rejects
    it rather than silently creating a dead attribute.

    Read-only properties (``billboard``, ``hud``) are derived from ``space``.
    manim's ``__init_subclass__`` writes ``animation_overrides`` into every
    subclass; that is mobject machinery, not style.  Upper-case names are class
    constants, not style.

    Parameters
    ----------
    cls : type
        The artist class.

    Returns
    -------
    set of str
        The names that may be passed as style keywords.
    """
    names = set()
    for c in cls.__mro__:
        for k, v in vars(c).items():
            if k.startswith("_") or k.isupper() or callable(v) or hasattr(v, "__get__"):
                continue
            names.add(k)
        if c is Artist:
            break
    names.discard("animation_overrides")
    return names


class Artist(VGroup):
    """Draws one aspect of the system.

    Subclasses declare their look as class attributes with defaults and build
    their submobjects in ``__init__``, passing any style keywords straight
    through to this constructor::

        class Flare(Artist):
            glow = 0.5
            stroke_color = "white"
            dynamic = ("glow",)

            def __init__(self, subject, *, name="flare", **style):
                super().__init__(subject, name=name, **style)

    The subject is the first positional argument and the base class stores it as
    ``self.subject``, so a subclass never keeps its own ``self.body`` /
    ``self.group`` / ``self.node``.  That makes the style surface explicit:
    ``Flare(star, glow=0.9)`` works, ``Flare(star, glwo=0.9)`` raises
    ``TypeError``.

    Attributes
    ----------
    visible : bool, Quantity, or callable
        Whether to draw this artist.  May be time-varying.
    space : str
        How the camera should treat this artist:

        * ``"world"`` (default) -- ordinary geometry, projected like everything
          else.  A ring or a disc really does lie in a plane, so it must
          foreshorten.
        * ``"billboard"`` -- a flat shape that must always face the viewer.
        * ``"hud"`` -- screen furniture (a clock, a caption) that must stay put
          on screen however the camera moves.
    dynamic : tuple of str
        The style attributes that may be a callable ``frame -> value`` and are
        therefore re-resolved every frame.  Everything else is read once, in
        ``__init__``, and is static thereafter.

        This is what makes ``view.find(...).set(glow=...)`` honest: a name in
        ``dynamic`` takes effect on the next frame, and a name outside it is a
        structural attribute (``n_particles``, ``layers``) that sizes the
        mobject's children and so cannot be changed after construction.
    subject : Node, Event or None
        What this artist draws, set from the first positional argument.
    follows : bool
        Whether this artist stops drawing when its subject stops existing.
        True for anything that draws the subject *itself*; False for an artist
        that draws a history or an aftermath, which outlives the node it is
        anchored to.  The view hides a non-existent subject in one place, so an
        artist that draws the subject needs no check of its own.
    """

    visible = True
    follows = True
    space = "world"
    dynamic = ()

    def __init__(self, subject=None, *, name=None, **style):
        super().__init__(name=name)  # name = the key within its subject
        self.subject = subject
        allowed = _style_names(type(self))
        # ``VGroup.__init__`` writes a few of its own attributes onto the
        # instance (``stroke_width``, ``z_index``, ...).  Those would
        # shadow a subclass's class-level default, so drop them and let
        # the class attribute show through again.
        for k in allowed:
            if k in self.__dict__:
                del self.__dict__[k]
        for k, v in style.items():
            if k not in allowed:
                raise TypeError(
                    f"{type(self).__name__} has no style attribute {k!r}; expected one of {sorted(allowed)}"
                )
            setattr(self, k, v)

    @property
    def billboard(self):
        """Whether this artist must always face the viewer."""
        return self.space == "billboard"

    @property
    def hud(self):
        """Whether this artist is screen furniture."""
        return self.space == "hud"

    def __deepcopy__(self, memo):
        """Copy this artist, keeping the subjects it draws.

        An artist holds references to the nodes and events it draws
        (``self.subject``, ``self.source``, ...).  A plain deepcopy would
        duplicate those too, and the copy would then look up a subject that is
        not in the system.  Subjects are therefore shared, and everything else --
        the mobjects, the style attributes -- is copied.

        Parameters
        ----------
        memo : dict
            The ``deepcopy`` memo, so shared submobjects stay shared.

        Returns
        -------
        Artist
            The copy.
        """
        from ..events.base import Event
        from ..nodes import Node

        def keep(value):
            if isinstance(value, (Node, Event)):
                return value
            if isinstance(value, tuple):
                return tuple(keep(v) for v in value)
            if isinstance(value, list):
                return [keep(v) for v in value]
            if isinstance(value, dict):
                return {k: keep(v) for k, v in value.items()}
            return copy.deepcopy(value, memo)

        cls = self.__class__
        new = cls.__new__(cls)
        memo[id(self)] = new
        for key, value in self.__dict__.items():
            new.__dict__[key] = keep(value)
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

    def now(self, frame):
        """This artist's style attributes, resolved for ``frame``.

        Every name in :attr:`dynamic` is resolved through :func:`resolve`, so a
        plain value comes back unchanged and a callable or
        :class:`~astronim.quantities.Quantity` is evaluated at the frame's
        simulation time.  The result is a dict of plain values, ready to draw
        with.

        Unlike :func:`resolve`, which resolves one value you already hold, this
        resolves the whole declared style surface at once and returns a dict.

        Attributes outside :attr:`dynamic` are not included: they are structural
        (they size the mobject's children) and are read once, in ``__init__``.

        Parameters
        ----------
        frame : Frame
            The evaluated frame.

        Returns
        -------
        dict
            ``{name: value}`` for each dynamic attribute.
        """
        return {name: resolve(getattr(self, name), frame) for name in self.dynamic}

    def update_from_frame(self, frame):
        """Redraw this artist from a frame.

        Parameters
        ----------
        frame : Frame
            The evaluated frame.
        """
        raise NotImplementedError


class Wrapped(Artist):
    """An artist that draws one arbitrary mobject.

    The escape hatch for a shape the library does not have: wrap any manim
    mobject and give it an update function.  :func:`on_frame` builds one for
    you, which is usually what you want.

    Wrapping rather than attaching ``update_from_frame`` to the mobject keeps one
    protocol: everything in the view is an :class:`Artist`, so ``shown``,
    ``space`` and ``__deepcopy__`` keep working and the view needs no special
    cases.

    Parameters
    ----------
    subject : Node, Event or None
        What the mobject is drawn for.
    mobject : Mobject
        The mobject to draw.
    update : callable or None, optional
        ``(mobject, frame, subject) -> None``, called once per frame.  ``None``
        draws the mobject as it is, which is what a static backdrop wants.
    name : str, optional
        Artist name, used by ``view.find(...)``.  Defaults to ``"wrapped"``.
    """

    def __init__(self, subject, mobject, update=None, *, name="wrapped", **style):
        super().__init__(subject, name=name, **style)
        self.mobject = mobject
        self.update = update
        self.add(mobject)

    def update_from_frame(self, frame):
        if self.update is not None:
            self.update(self.mobject, frame, self.subject)


def on_frame(make, update=None, *, space="world", visible=True, **fixed):
    """Build a factory that draws a plain mobject as an artist.

    The result is a factory in the shape :meth:`SystemView.add_artist` expects,
    so it works for one subject or for a whole class::

        view.add_artist(star, "halo", on_frame(
            Circle, radius=0.3, color=YELLOW,
            update=lambda m, f, s: m.move_to(f.get_node_state(s).pos)))

        view.add_artist(view, "grid", on_frame(NumberPlane, space="hud"))

    Parameters
    ----------
    make : type or callable
        The mobject class, or any callable returning a mobject.
    update : callable or None, optional
        ``(mobject, frame, subject) -> None``, called once per frame.  Omit for
        a static mobject.
    space : str, optional
        ``"world"`` (default), ``"billboard"`` or ``"hud"`` -- see
        :attr:`Artist.space`.
    visible : bool, Quantity or callable, optional
        Whether to draw it.  May be time-varying.
    **fixed
        Constructor keywords for ``make``, applied to every subject.  Keywords
        passed to ``add_artist`` win over these.

    Returns
    -------
    callable
        ``subject -> Wrapped``.
    """

    def factory(subject, **style):
        mobject = make(**{**fixed, **style})
        return Wrapped(subject, mobject, update, space=space, visible=visible)

    return factory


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
    ``turn_tol`` radians.  Circular and gentle orbits cost one evaluation; sharp
    features, such as the fast periapsis passage of a very eccentric orbit, get
    dense samples exactly where they are needed.

    The path is sampled in the system's own units (log-compressed when the system
    was built with ``log=True``).  Callers that need scene units should map the
    result through the view's scale.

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
        ``(progress, points, active)``, all aligned; ``points`` are relative to
        ``relative_to``'s barycentre if given.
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

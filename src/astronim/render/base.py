"""Base classes and helpers for the manim rendering layer.

:class:`Artist` is the base class for anything that draws one aspect of
a :class:`~astronim.systems.base.System`.  It is a manim ``VGroup``, so
an artist *is* a mobject: ``set_opacity``, ``move_to``, ``animate`` and
every other manim operation work on it directly.  ``to_manim_color`` and
``vec3`` are small helpers shared by the artists; ``sample_path``
samples a node's on-screen path so it can be drawn as a smooth curve;
``resolve`` turns a style attribute into a value for one frame.

An artist's look lives in its own attributes, declared as class
attributes with defaults, so two artists of the same class are styled
independently and a style keyword that the class does not declare is a
``TypeError`` rather than a silently dead attribute.  Any attribute may
be a plain value, a :class:`~astronim.quantities.Quantity`, or any
callable ``t -> value``; :func:`resolve` evaluates those per frame, so
the look can follow the physics.

An artist draws in the system's own 3D space: positions come from the
frame already converted to scene units, and the camera projects them.
A flat shape like a disc or a label therefore lies in the plane it was
built in and is foreshortened when the camera tilts.  To keep a mobject
facing the camera instead, set ``space = "billboard"``; to pin it to
the screen, set ``space = "hud"``.  :class:`~astronim.render.view.SystemView`
reads that one attribute and registers the artist accordingly.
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
    "sample_path",
    "resolve",
]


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
    # Remembered so ``unpin_from_frame`` can take it off again.
    mobject._pin_updater = sync
    sync(mobject)
    return mobject


def unpin_from_frame(camera, mobject, *, billboard=False):
    """Undo :func:`pin_to_frame`.

    Removing an artist from a view has to take its pinning with it, or
    the camera keeps a reference to a mobject that is no longer drawn
    and keeps re-registering its family every frame.

    Parameters
    ----------
    camera : Camera
        The scene's camera.  A camera without the fixed-mobject API is
        ignored, matching :func:`pin_to_frame`.
    mobject : Mobject
        The mobject to unpin.
    billboard : bool, optional
        Which registry to leave, matching the ``billboard`` argument
        that pinned it.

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
    # The updater ``pin_to_frame`` installed is the one that keeps
    # re-registering the family, so it has to go too.
    updater = getattr(mobject, "_pin_updater", None)
    if updater is not None:
        mobject.remove_updater(updater)
        mobject._pin_updater = None
    remove(*mobject.get_family())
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


def _style_names(cls):
    """The style attributes ``cls`` declares as class attributes.

    An artist's look lives in its own attributes, and the ones that may
    be set from outside are exactly the ones the class declares with a
    default.  Anything else is a typo, so :meth:`Artist.__init__`
    rejects it rather than silently creating a dead attribute.

    Two things are filtered out.  Read-only properties (``billboard``,
    ``hud``) are derived from ``space``, so they cannot be set.  And
    manim's ``__init_subclass__`` writes ``animation_overrides`` into
    every subclass; that is mobject machinery, not style.  Upper-case
    names are class constants (``ClockArtist.UNITS``), not style.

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

    Subclasses declare their look as class attributes with defaults and
    build their submobjects in ``__init__``, passing any style keywords
    straight through to this constructor::

        class Flare(Artist):
            glow = 0.5
            stroke_color = "white"
            dynamic = ("glow",)

            def __init__(self, subject, *, name="flare", **style):
                super().__init__(subject, name=name, **style)

    The subject is the first positional argument and the base class
    stores it as ``self.subject``, so a subclass never keeps its own
    ``self.body`` / ``self.group`` / ``self.node``.  That makes the
    style surface explicit: ``Flare(star, glow=0.9)`` works,
    ``Flare(star, glwo=0.9)`` raises ``TypeError``.

    Attributes
    ----------
    visible : bool, Quantity, or callable
        Whether to draw this artist.  May be time-varying, so an artist
        can fade in or out with the physics.
    space : str
        How the camera should treat this artist:

        * ``"world"`` (default) -- ordinary geometry, projected like
          everything else.  A ring or a disc really does lie in a plane,
          so it must foreshorten.
        * ``"billboard"`` -- a flat shape that must always face the
          viewer.  A body is a sphere, so its disc must stay circular
          however the camera is tilted.
        * ``"hud"`` -- screen furniture (a clock, a caption) that must
          stay put on screen however the camera moves.
    dynamic : tuple of str
        The style attributes that may be a callable ``frame -> value``
        and are therefore re-resolved every frame.  Everything else is
        read once, in ``__init__``, and is static thereafter.

        This is what makes ``view.find(...).set(glow=...)`` honest: a
        name in ``dynamic`` takes effect on the next frame, and a name
        outside it is a structural attribute (``n_particles``,
        ``layers``) that sizes the mobject's children and so cannot be
        changed after construction.
    subject : Node, Event or None
        What this artist draws.  Set by :meth:`Artist.__init__` from the
        first positional argument, so every artist has one uniform way
        to reach its subject without each subclass storing its own
        ``self.body`` / ``self.group`` / ``self.node``.
    """

    visible = True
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
        duplicate those too, and the copy would then look up a subject
        that is not in the system.  Subjects are therefore shared, and
        everything else -- the mobjects, the style attributes -- is
        copied.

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

        Every name in :attr:`dynamic` is resolved through
        :func:`resolve`, so a plain value comes back unchanged and a
        callable or :class:`~astronim.quantities.Quantity` is evaluated
        at the frame's simulation time.  The result is a dict of plain
        values, ready to draw with::

            style = self.now(frame)
            self.disc.set_fill(style["stroke_color"], opacity=style["opacity"])

        Attributes outside :attr:`dynamic` are not included: they are
        structural (they size the mobject's children) and are read once,
        in ``__init__``.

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

    The escape hatch for a shape the library does not have: wrap any
    manim mobject and give it an update function.  :func:`on_frame`
    builds one for you, which is usually what you want.

    Wrapping rather than attaching ``update_from_frame`` to the mobject
    keeps one protocol: everything in the view is an :class:`Artist`, so
    ``shown``, ``space`` and ``__deepcopy__`` keep working and the view
    needs no special cases.

    Parameters
    ----------
    subject : Node, Event or None
        What the mobject is drawn for.
    mobject : Mobject
        The mobject to draw.
    update : callable or None, optional
        ``(mobject, frame, subject) -> None``, called once per frame.
        ``None`` draws the mobject as it is, which is what a static
        backdrop wants.
    name : str, optional
        Artist name, used by ``view.find(...)``.  Defaults to
        ``"wrapped"``.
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

    The result is a factory in the shape :meth:`SystemView.add_artist`
    expects, so it works for one subject or for a whole class::

        view.add_artist(star, "halo", on_frame(
            Circle, radius=0.3, color=YELLOW,
            update=lambda m, f, s: m.move_to(f.get_node_state(s).pos)))

        view.add_artist(view, "grid", on_frame(NumberPlane, space="hud"))

    Parameters
    ----------
    make : type or callable
        The mobject class, or any callable returning a mobject.
    update : callable or None, optional
        ``(mobject, frame, subject) -> None``, called once per frame.
        Omit for a static mobject.
    space : str, optional
        ``"world"`` (default), ``"billboard"`` or ``"hud"`` -- see
        :attr:`Artist.space`.
    visible : bool, Quantity or callable, optional
        Whether to draw it.  May be time-varying.
    **fixed
        Constructor keywords for ``make``, applied to every subject.
        Keywords passed to ``add_artist`` win over these.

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

"""The ``SystemView`` mobject and the ``play_progress`` helper.

``SystemView`` is a plain manim ``VGroup``.  It knows nothing about cameras,
zoom or pan: it draws the system in the system's own units and applies one
constant unit conversion, :attr:`SystemView.unit`, to turn those units into
scene units.  Everything about *looking* at the result -- zooming, panning,
tilting -- is ordinary manim, done on the scene's camera.

Add a view with ``view.add_to(scene)`` rather than ``scene.add(view)``.  The
camera is only known once the view joins a scene, and artists whose ``space`` is
``"billboard"`` or ``"hud"`` need to be registered on it.

Editing the artists
-------------------
The view is the one place that knows what is currently drawn, so it is also the
place to change it.  There is one selector and four verbs::

    view.find(star, "sphere").set(glow=0.9)   # restyle what is there
    view.find(SphereArtist).set(glow=0.9)     # ... every sphere
    view.find().set(opacity=0.5)              # ... everything
    view.add_artist(star, "halo", Halo)       # draw something new
    view.remove_artist(star, "label")         # stop drawing something
    view.replace_artist(star, "sphere", Big)  # swap one for another

The view itself is a subject, so its own furniture is addressed the same way:
``view.add_artist(view, "clock", ClockArtist)``.  Nothing is added to the view
by default.

These verbs are named ``*_artist`` rather than ``add``/``remove``/``replace``
because a ``SystemView`` is a manim ``VGroup``, and those three names are
already mobject operations -- ``VGroup.__init__`` calls ``self.add(...)``
itself.

Do structure edits first.  ``find`` returns the artists that exist *at that
moment*, so a type-wide ``set`` cannot reach an artist added after it.
"""

import numpy as np
from manim import ValueTracker, VGroup, linear

from ..scale import fit_scale
from .base import Artist, _style_names
from .defaults import DEFAULT_KINDS, EVENT_OVERRIDES, PLACEMENT_KINDS

__all__ = [
    "SystemView",
    "Selection",
    "play_progress",
    "DEFAULT_FRAME",
    "assemble",
    "pin_to_frame",
    "unpin_from_frame",
    "camera_axes",
]

#: Default manim frame size in scene units (width, height).
DEFAULT_FRAME = (14.222, 8.0)


class Selection(list):
    """The artists a :meth:`SystemView.find` matched.

    A plain list of artists, plus :meth:`set` for the common case of restyling
    all of them at once.  Being a list means it can be iterated, indexed and
    unpacked like any other sequence.
    """

    def set(self, **attrs):
        """Set style attributes on every artist in the selection.

        Only attributes the artist declares as style are accepted.  That check is
        what stops ``set(scale=2.0)`` from quietly replacing manim's
        ``Mobject.scale`` method with a number -- the same hazard that made the
        view's own unit conversion a ``unit`` rather than a ``scale``.

        A value may be a plain value, a :class:`~astronim.quantities.Quantity` or
        any callable ``t -> value``, exactly as in the constructor.  Testing the
        *current* value for callability would be wrong: a dynamic style that has
        already been set to a ``Quantity`` is callable, and could then never be
        set again.

        Parameters
        ----------
        **attrs
            Style attribute names and their new values.

        Returns
        -------
        Selection
            ``self``, so calls can be chained.

        Raises
        ------
        AttributeError
            If an artist has no such style attribute.
        """
        for artist in self:
            allowed = _style_names(type(artist))
            for name, value in attrs.items():
                if name not in allowed:
                    raise AttributeError(f"{type(artist).__name__} has no style attribute {name!r}")
                setattr(artist, name, value)
        return self


class SystemView(VGroup):
    """Mobject that renders a ``System``.

    Animate ``view.progress`` from 0 to 1.

    Parameters
    ----------
    system : System
        The system to render.
    kinds : dict, optional
        Entries keyed by type, merged with the defaults *by artist name*.  A
        type named here changes only the artists it names, so
        ``{Star: {"label": None}}`` drops the label and leaves the sphere.
    progress : float, optional
        Initial progress value.
    unit : float or None, optional
        Scene units per system unit.  ``None`` (default) fits the system's whole
        life to the frame.  Pass a number to override it -- a plain unit
        conversion, not a camera move.
    **kwargs
        Passed to ``VGroup``.

    Attributes
    ----------
    progress : ValueTracker
        The animation progress.
    unit : float
        Scene units per system unit.  Assigning to it re-fits the next frame, so
        a scene can change the zoom part-way through without touching the
        physics.
    artists : list of Artist
        The artists, in draw order.
    by_key : dict
        ``{(subject, name): Artist}``, the same artists keyed by what they draw.
        Use :meth:`find` rather than indexing this.
    """

    def __init__(
        self,
        system,
        kinds=None,
        *,
        placement_kinds=None,
        overrides=None,
        progress: float = 0.0,
        unit: float | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.system = system
        self.progress = ValueTracker(progress)
        # The unit conversion belongs to the view, not the system: two
        # views of one system may want different zooms, and ``scale`` is
        # already a method on ``Mobject``.
        self.unit = float(fit_scale(system) if unit is None else unit)
        self._scene = None
        self.by_key = assemble(system, kinds, placement_kinds, EVENT_OVERRIDES if overrides is None else overrides)
        self.artists = []
        for artist in self.by_key.values():  # order is draw order
            self._mount(artist)
        self.add_updater(lambda m: m.refresh())
        self.refresh()

    # -- selecting --------------------------------------------------------

    def _subjects(self, target):
        """The subjects ``target`` names.

        Parameters
        ----------
        target : SystemView, type, Node, Event or str
            The view itself, an artist class, a subject class, or one subject
            (by object or by name).

        Returns
        -------
        list
            The matching subjects.
        """
        if target is self:
            return [self]
        if isinstance(target, type):
            return [s for s in (*self.system.nodes, *self.system.events) if isinstance(s, target)]
        return [self.system.resolve(target)]

    def find(self, target=None, name=None):
        """The artists matching ``target`` and ``name``.

        Parameters
        ----------
        target : SystemView, type, Node, Event or str, optional
            What to match:

            * ``None`` -- every artist in the view.
            * the view itself -- the view's own furniture (clock, starfield,
              ...).
            * an :class:`~astronim.render.base.Artist` subclass -- every artist
              of that class, whatever it draws.
            * a subject class -- every artist drawing a subject of that type.
            * a node, event or name -- the artists drawing that subject.
        name : str, optional
            The artist's name within its subject (``"sphere"``, ``"stream"``,
            ...).  Omit to match every name.

        Returns
        -------
        Selection
            The matching artists, in draw order.  Empty if nothing matches,
            unless ``target`` is one specific subject.

        Raises
        ------
        KeyError
            If ``target`` is one specific subject and it has no artist with that
            name.  A type target or ``None`` may legitimately match nothing, but
            a named subject that matches nothing is almost always a typo.
        """
        by_class = isinstance(target, type) and issubclass(target, Artist)
        subjects = None if target is None or by_class else self._subjects(target)
        out = Selection()
        for (subject, artist_name), artist in self.by_key.items():
            if name is not None and artist_name != name:
                continue
            if by_class and not isinstance(artist, target):
                continue
            if subjects is not None and subject not in subjects:
                continue
            out.append(artist)
        if not out and name is not None and subjects is not None and not isinstance(target, type):
            subject = subjects[0]
            have = sorted(n for (s, n) in self.by_key if s is subject)
            raise KeyError(f"{getattr(subject, 'name', subject)!r} has no artist {name!r}; it has {have}")
        return out

    # -- editing ----------------------------------------------------------

    def add_artist(self, target, name, make, **style):
        """Draw a new artist on ``target``.

        Parameters
        ----------
        target : SystemView, Node, Event or str
            The subject to draw on.  Must name exactly one subject.
        name : str
            The artist's name within that subject.  Must not already be taken --
            use :meth:`replace_artist` to swap an existing one.
        make : type, callable or Artist
            The artist class, a factory ``subject -> Artist``, or a ready-made
            artist instance.  An instance is used as it is, which is the way to
            add an artist that needs more than one subject (a stream needs a
            donor, an accretor and a rate).
        **style
            Style keywords for the artist.  Not allowed with an instance, which
            is already built.

        Returns
        -------
        Artist
            The artist that was added.

        Raises
        ------
        KeyError
            If ``target`` names more than one subject, or if the name is already
            taken.
        """
        subject = self._one(target)
        key = (subject, name)
        if key in self.by_key:
            raise KeyError(f"{subject!r} already has an artist named {name!r}; use replace_artist()")
        if isinstance(make, Artist):
            if style:
                raise TypeError("style keywords cannot be given with a ready-made artist")
            artist = make
        else:
            artist = make(subject, **style)
        self.by_key[key] = artist
        self._mount(artist)
        return artist

    def replace_artist(self, target, name, make, **style):
        """Swap the artist named ``name`` on ``target`` for a new one.

        Parameters
        ----------
        target : SystemView, Node, Event or str
            The subject whose artist to replace.
        name : str
            The artist's name within that subject.
        make : type or callable
            The replacement artist class, or a factory.
        **style
            Style keywords for the new artist.

        Returns
        -------
        Artist
            The new artist.
        """
        self.remove_artist(target, name)
        return self.add_artist(target, name, make, **style)

    def remove_artist(self, target, name):
        """Stop drawing the artist named ``name`` on ``target``.

        The artist is taken out of the view, out of :attr:`by_key`, and off the
        camera if it was pinned there, so nothing keeps drawing or re-registering
        it.

        Parameters
        ----------
        target : SystemView, Node, Event or str
            The subject whose artist to remove.
        name : str
            The artist's name within that subject.

        Returns
        -------
        Artist
            The artist that was removed.

        Raises
        ------
        KeyError
            If there is no such artist.
        """
        subject = self._one(target)
        artist = self.by_key.pop((subject, name))
        self.artists.remove(artist)
        self._pin(artist, undo=True)
        VGroup.remove(self, artist)
        return artist

    def _one(self, target):
        """Resolve ``target`` to exactly one subject.

        Parameters
        ----------
        target : SystemView, Node, Event or str
            The subject reference.

        Returns
        -------
        Node, Event or SystemView
            The single subject.

        Raises
        ------
        KeyError
            If ``target`` names no subject or more than one.
        """
        subjects = self._subjects(target)
        if len(subjects) != 1:
            raise KeyError(f"{target!r} names {len(subjects)} subjects; expected exactly one")
        return subjects[0]

    # -- drawing ----------------------------------------------------------

    def _mount(self, artist):
        """Add ``artist`` to the mobject tree and pin it if it needs it."""
        self.artists.append(artist)
        VGroup.add(self, artist)
        self._pin(artist)

    def _pin(self, artist, *, undo=False):
        """Register ``artist`` on the camera if it needs pinning, or undo that.

        A no-op until :meth:`add_to` has supplied a camera, and on a plain 2D
        camera, which ignores ``z`` anyway.
        """
        if self._scene is None:
            return
        camera = getattr(self._scene, "camera", None)
        if camera is None:
            return
        if artist.billboard:
            (unpin_from_frame if undo else pin_to_frame)(camera, artist, billboard=True)
        elif artist.hud:
            (unpin_from_frame if undo else pin_to_frame)(camera, artist)

    def add_to(self, scene):
        """Add this view to ``scene``, telling its camera how to draw it.

        A view is a plain mobject, so ``scene.add(view)`` works.  This does the
        same thing plus one extra step: it tells the camera which artists must
        not be projected like ordinary geometry.

        * A body is a sphere, so its disc must stay circular however the camera
          is tilted -- it is *billboarded*.
        * A clock or a caption is screen furniture, so it must stay put on screen
          however the camera moves -- it is *HUD*.

        A ring or a disc is neither: it really does lie in a plane, so it
        foreshortens, which is exactly right.

        Only a ``ThreeDScene``'s camera can do either, so on a plain ``Scene``
        this is just ``scene.add(self)``.

        Parameters
        ----------
        scene : Scene
            The scene to add the view to.

        Returns
        -------
        SystemView
            ``self``, for chaining.
        """
        self._scene = scene
        # Register on the camera rather than the scene, so the view stays one
        # mobject and can still be transformed as a whole.  pin_to_frame rather
        # than the camera's own methods: those register only the submobjects that
        # exist right now, and a text artist rebuilds its glyphs on every change.
        for artist in self.artists:
            self._pin(artist)
        scene.add(self)
        return self

    def refresh(self):
        """Evaluate the system and redraw every artist.

        The frame is evaluated in the system's own units and then given this
        view's :attr:`unit`, so the artists receive scene units and never need to
        know about the conversion.

        Returns
        -------
        SystemView
            ``self``, for chaining.
        """
        frame = self.system.evaluate(self.progress.get_value())
        frame.scale = self.unit
        # The camera's screen axes, so a billboard artist draws in the plane the
        # viewer actually sees.  Face-on before the view joins a scene, and on a
        # plain 2D camera, which has no rotation to read.
        frame.right, frame.up = camera_axes(getattr(self._scene, "camera", None))
        for artist in self.artists:
            if artist.follows and not self._subject_exists(artist, frame):
                artist.set_opacity(0.0)
                continue
            if artist.shown(frame):
                artist.update_from_frame(frame)
                # A hidden artist is left at zero opacity, and a static one would
                # never set it back.
                if artist.get_fill_opacity() == 0.0 and artist.get_stroke_opacity() == 0.0:
                    artist.set_opacity(1.0)
            else:
                artist.set_opacity(0.0)
        return self

    def _subject_exists(self, artist, frame):
        """Whether the node ``artist`` draws exists at this frame's time.

        The one place a node that has stopped existing is hidden, so no artist
        has to check for itself.  Only the current sample counts: an artist
        draws one instant, and a node that exists now is drawn now.

        Parameters
        ----------
        artist : Artist
            The artist to test.
        frame : Frame
            The evaluated frame.

        Returns
        -------
        bool
            False only when the subject is a node of this system that does not
            exist at this instant.  A subject that is not a node (the view's own
            clock, a starfield) is never hidden this way.
        """
        subject = frame.system.resolve(artist.subject)
        active = frame.active.get(subject)
        if active is None:
            return True
        return bool(np.asarray(active).reshape(-1)[0])


def play_progress(scene, view, *, to=1.0, run_time=10.0, start=None, rate_func=linear):
    """Run the animation from ``start`` (default: current) to ``to`` over ``run_time`` seconds.

    Call it several times with different run_times to speed up or slow down parts
    of the evolution on top of the system's TimeMap.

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


def assemble(system, kinds=None, placement_kinds=None, overrides=None):
    """Build the artists that draw ``system``.

    Parameters
    ----------
    system : System
        The system to draw.
    kinds : dict, optional
        Entries keyed by type, merged with :data:`~astronim.render.defaults.DEFAULT_KINDS`
        *by artist name*.  ``{Star: {"label": None}}`` drops the label and keeps
        the sphere; any other value replaces just that one artist.
    placement_kinds : dict, optional
        The same, merged with :data:`~astronim.render.defaults.PLACEMENT_KINDS`
        and keyed by placement class.  Separate from ``kinds`` because these
        factories take ``(group, placement)`` rather than ``(subject,)``.
    overrides : dict, optional
        Entries keyed by *event* type that replace one body artist, e.g.
        ``{MassTransfer: {"sphere": factory}}``.  Applied last, so an event can
        change how a body it involves is drawn without the body's own type
        knowing about the event.

    Returns
    -------
    dict
        ``{(subject, name): Artist}``, in draw order.
    """
    table = _registry(kinds, "kinds")
    by_placement = _registry(placement_kinds, "placement_kinds")
    out = {}
    for subject in (*system.nodes, *system.events):
        for name, entry in _merged(DEFAULT_KINDS, table, subject).items():
            make, kwargs = _split(entry)
            out[(subject, name)] = make(subject, **kwargs)
    for node in system.nodes:
        placement = getattr(node, "placement", None)
        if placement is None:
            continue
        for leaf in placement.leaves():
            entry = _merged(PLACEMENT_KINDS, by_placement, leaf)
            for name, spec in entry.items():
                if (node, name) in out:
                    raise ValueError(
                        f"{node.name!r} has a default artist {name!r} from both its type and its placement"
                    )
                make, kwargs = _split(spec)
                out[(node, name)] = make(node, leaf, **kwargs)
    _apply_overrides(out, system, overrides or {})
    return out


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


def _registry(table, argument):
    """Check that a registry argument is a ``{type: {name: entry}}`` dict.

    Parameters
    ----------
    table : dict or None
        The argument as the caller passed it.
    argument : str
        Its name, for the error message.

    Returns
    -------
    dict
        ``table``, or an empty dict when it is ``None``.

    Raises
    ------
    TypeError
        If it is not a dict of dicts.
    """
    if table is None:
        return {}
    if not isinstance(table, dict):
        raise TypeError(f"{argument} must be a dict of {{type: {{name: entry}}}}, got {type(table).__name__}")
    for key, entry in table.items():
        if not isinstance(entry, dict):
            raise TypeError(f"{argument}[{key!r}] must be a dict of {{name: entry}}, got {type(entry).__name__}")
    return table


def _split(factory):
    """Normalise a registry entry to a ``(factory, kwargs)`` pair.

    Parameters
    ----------
    factory : type, callable, or tuple
        The registry entry.

    Returns
    -------
    tuple
        ``(factory, kwargs)``.

    Raises
    ------
    TypeError
        If ``factory`` is not one of the three accepted shapes.
    """
    if isinstance(factory, tuple) and len(factory) == 2:
        make, kwargs = factory
    else:
        make, kwargs = factory, {}
    if not callable(make) or not isinstance(kwargs, dict):
        raise TypeError(
            "a registry entry must be an Artist subclass, a (class, style-dict) pair, "
            f"or a factory subject -> Artist; got {factory!r}"
        )
    return make, kwargs


def _nearest(table, subject):
    """The most specific entry in ``table`` for ``subject``'s type.

    Walks the subject's MRO, so a ``Star`` gets the ``Star`` entry and a
    ``Planet`` falls back to ``Body``.  A type with no entry gets an empty table.

    Parameters
    ----------
    table : dict
        A registry keyed by type.
    subject : Node or Event
        The subject to look up.

    Returns
    -------
    dict
        The matching ``{name: factory}`` table.
    """
    return next((table[c] for c in type(subject).__mro__ if c in table), {})


def _merged(default, kinds, subject):
    """The default entry for ``subject``, with the user's entry merged on top.

    Merging is by artist name, so ``{Star: {"label": None}}`` drops the label
    and leaves the sphere.  A name the default does not have is added.

    Parameters
    ----------
    default : dict
        The library registry, keyed by type.
    kinds : dict
        The user's entries, keyed by type.
    subject : Node or Event
        The subject to look up.

    Returns
    -------
    dict
        ``{name: entry}`` for this subject.
    """
    merged = dict(_nearest(default, subject))
    for name, entry in _nearest(kinds, subject).items():
        if entry is None:
            merged.pop(name, None)
        else:
            merged[name] = entry
    return merged


def _apply_overrides(out, system, overrides):
    """Let each event replace one body artist, in place.

    An override names a ``(subject, name)`` entry that must already exist.  Two
    events on the *same* subject may both claim it only if they agree on the
    companion: then they want the same artist, and building it twice would
    leave the second one dead.  Two events naming *different* companions want
    different shapes for one star, which no single artist can be, so that
    raises rather than letting the first event win in silence.
    """
    claimed = {}
    for event in system.events:
        # Exact type, not the MRO: an override names one event class, and
        # walking the MRO would let ``MassTransfer`` claim every ``Event``.
        for name, entry in overrides.get(type(event), {}).items():
            subject = getattr(event, "donor", None)
            if subject is None or (subject, name) not in out:
                raise ValueError(f"{type(event).__name__} overrides {name!r}, but no such artist exists")
            companion = getattr(event, "accretor", None)
            if (subject, name) in claimed:
                first = claimed[(subject, name)]
                if first.accretor is not companion:
                    raise ValueError(
                        f"{subject.name!r} is drawn as {name!r} by both "
                        f"{first.name!r} and {event.name!r}, which name different companions "
                        f"({first.accretor.name!r} and {companion.name!r}); one star cannot be two lobes"
                    )
                continue
            claimed[(subject, name)] = event
            make, kwargs = _split(entry)
            # The factory takes the event: it needs the companion to build the
            # lobe, and the subject alone does not know about it.
            out[(subject, name)] = make(event, **kwargs)

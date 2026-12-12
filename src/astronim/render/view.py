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
from .assembly import assemble
from .base import Artist, _style_names, camera_axes, pin_to_frame, unpin_from_frame
from .defaults import EVENT_OVERRIDES

__all__ = ["SystemView", "Selection", "play_progress", "DEFAULT_FRAME"]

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
        Replacement registry entries, keyed by type.  A type named here uses
        this entry instead of the default one, so a project can restyle a whole
        class without editing the library.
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
        self._unpin(artist)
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

    def _pin(self, artist):
        """Register ``artist`` on the camera if it needs pinning.

        A no-op until :meth:`add_to` has supplied a camera, and on a
        plain 2D camera, which ignores ``z`` anyway.
        """
        if self._scene is None:
            return
        camera = getattr(self._scene, "camera", None)
        if camera is None:
            return
        if artist.billboard:
            pin_to_frame(camera, artist, billboard=True)
        elif artist.hud:
            pin_to_frame(camera, artist)

    def _unpin(self, artist):
        """Undo :meth:`_pin` for an artist that is leaving the view."""
        if self._scene is None:
            return
        camera = getattr(self._scene, "camera", None)
        if camera is None:
            return
        if artist.billboard:
            unpin_from_frame(camera, artist, billboard=True)
        elif artist.hud:
            unpin_from_frame(camera, artist)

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

"""The ``SystemView`` mobject and the ``play_progress`` helper.

Building a visualisation is three steps, each in its own module:

1. **Build the system** -- :class:`~astronim.systems.base.System`, pure
   physics, no manim.
2. **Assemble the artists** -- :func:`~astronim.render.assembly.assemble`
   looks each subject's type up in the registry and builds its artists.
3. **Render it** -- this module: ``SystemView`` owns the progress tracker
   and the artists, and redraws them each frame.

``SystemView`` is a plain manim ``VGroup``.  It knows nothing about
cameras, zoom or pan: it draws the system in the system's own units and
applies one constant unit conversion, :attr:`SystemView.unit`, to turn
those units into scene units.  Everything about *looking* at the result
-- zooming, panning, tilting -- is ordinary manim, done on the scene's
camera.

That means a ``SystemView`` composes like any other mobject::

    view = SystemView(system)
    view.add_to(self)
    self.play(view.animate.shift(RIGHT))

and a ``ThreeDCamera`` scene gets a tilted view for free, because the
artists place their mobjects in 3D and the camera projects them.

Add a view with ``view.add_to(scene)`` rather than ``scene.add(view)``.
The camera is only known once the view joins a scene, and artists whose
``space`` is ``"billboard"`` or ``"hud"`` need to be registered on it.
"""

from manim import ValueTracker, VGroup, linear

from ..scale import fit_scale
from .assembly import assemble
from .base import pin_to_frame

__all__ = ["SystemView", "play_progress", "DEFAULT_FRAME"]

#: Default manim frame size in scene units (width, height).
DEFAULT_FRAME = (14.222, 8.0)


class SystemView(VGroup):
    """Mobject that renders a ``System``.

    Animate ``view.progress`` from 0 to 1.

    Parameters
    ----------
    system : System
        The system to render.
    kinds : dict, optional
        Extra or replacement registry entries, keyed by type.  Merged
        over :data:`~astronim.render.defaults.DEFAULT_KINDS`, so a
        project can restyle a whole class without editing the library.
    styles : dict, optional
        ``{factory: {kwarg: value}}``, applied to every artist built by
        that factory.
    overrides : dict, optional
        ``{subject: {name: ...}}``, for individual subjects.  A value of
        ``None`` removes that artist, a dict tweaks its style keywords,
        and a factory replaces or adds it.  See
        :func:`~astronim.render.assembly.assemble`.
    artists : list or dict, optional
        Full manual control, bypassing the registry.  A list is used as
        the whole set, in that order; a dict ``{subject: [artist, ...]}``
        gives those subjects exactly those artists and lets the rest use
        the registry.  Use this when you want to draw something the
        registry cannot express; otherwise prefer ``overrides``.
    progress : float, optional
        Initial progress value.
    unit : float or None, optional
        Scene units per system unit.  ``None`` (default) fits the
        system's whole life to the frame, which is the right choice for
        almost every scene.  Pass a number to override it -- a plain unit
        conversion, not a camera move.
    **kwargs
        Passed to ``VGroup``.

    Attributes
    ----------
    progress : ValueTracker
        The animation progress.
    unit : float
        Scene units per system unit.  Assigning to it re-fits the next
        frame, so a scene can change the zoom part-way through without
        touching the physics.
    artists : list of Artist
        The artists, in draw order.
    by_key : dict
        ``{(subject, name): Artist}``, the same artists keyed by what
        they draw.  Use :meth:`artist` rather than indexing this.
    """

    def __init__(
        self,
        system,
        kinds=None,
        styles=None,
        overrides=None,
        *,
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
        self._camera = None
        self.by_key = assemble(system, kinds, styles, overrides)
        self.artists = []
        for a in self.by_key.values():  # order is draw order
            self.add_artist(a)
        self.add_updater(lambda m: m.refresh())
        self.refresh()

    def artist(self, subject, name):
        """The artist drawing ``name`` on ``subject``.

        The way to restyle one artist after the view is built::

            view.artist(star, "sphere").glow = 0.9
            view.artist(transfer, "stream").taper = 0.6

        Parameters
        ----------
        subject : str, Node or Event
            The subject the artist draws, or its name.
        name : str
            The artist's name within that subject (``"sphere"``,
            ``"stream"``, ...).

        Returns
        -------
        Artist
            The matching artist.

        Raises
        ------
        KeyError
            If the subject has no artist with that name.
        """
        return self.by_key[(self.system.resolve(subject), name)]

    def add_to(self, scene):
        """Add this view to ``scene``, telling its camera how to draw it.

        A view is a plain mobject, so ``scene.add(view)`` works.  This
        does the same thing plus one extra step: it tells the camera
        which artists must not be projected like ordinary geometry.

        * A body is a sphere, so its disc must stay circular however the
          camera is tilted -- it is *billboarded*.
        * A clock or a caption is screen furniture, so it must stay put
          on screen however the camera moves -- it is *HUD*.

        A ring or a disc is neither: it really does lie in a plane, so it
        foreshortens, which is exactly right.

        Only a ``ThreeDScene``'s camera can do either, so on a plain
        ``Scene`` this is just ``scene.add(self)`` -- the 2D camera
        ignores ``z`` anyway.

        Parameters
        ----------
        scene : Scene
            The scene to add the view to.

        Returns
        -------
        SystemView
            ``self``, for chaining.
        """
        camera = getattr(scene, "camera", None)
        self._camera = camera
        # Register on the camera rather than the scene, so the view stays
        # one mobject and can still be transformed as a whole.  Use
        # pin_to_frame rather than the camera's own methods: those
        # register only the submobjects that exist right now, and a text
        # artist rebuilds its glyphs every time the label changes.
        for artist in self.artists:
            self._pin(artist)
        scene.add(self)
        return self

    def _pin(self, artist):
        """Register ``artist`` on the camera if it needs pinning.

        A no-op until :meth:`add_to` has supplied a camera, and on a
        plain 2D camera, which ignores ``z`` anyway.
        """
        if self._camera is None:
            return
        if artist.billboard:
            pin_to_frame(self._camera, artist, billboard=True)
        elif artist.hud:
            pin_to_frame(self._camera, artist)

    def refresh(self):
        """Evaluate the system and redraw every artist.

        The frame is evaluated in the system's own units and then given
        this view's :attr:`unit`, so the artists receive scene units and
        never need to know about the conversion.

        Returns
        -------
        SystemView
            ``self``, for chaining.
        """
        frame = self.system.evaluate(self.progress.get_value())
        frame.scale = self.unit
        for a in self.artists:
            if a.shown(frame):
                a.update_from_frame(frame)
            else:
                a.set_opacity(0.0)
        return self

    def add_artist(self, artist):
        """Add an artist to this view (e.g. a ``ClockArtist`` overlay).

        Safe to call after :meth:`add_to`: the artist is pinned to the
        camera straight away if it is a billboard or HUD artist.

        Parameters
        ----------
        artist : Artist
            The artist to add.

        Returns
        -------
        SystemView
            ``self``, for chaining.
        """
        self.artists.append(artist)
        self.add(artist)
        self._pin(artist)
        return self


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

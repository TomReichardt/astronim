"""The ``SystemView`` mobject and the ``play_progress`` helper.

Building a visualisation is three steps, each in its own module:

1. **Build the system** -- :class:`~astronim.systems.base.System`, pure
   physics, no manim.
2. **Assemble the artists** -- :func:`~astronim.render.assembly.assemble`
   asks each node how it looks.
3. **Render it** -- this module: ``SystemView`` owns the progress tracker
   and the artists, and redraws them each frame.

``SystemView`` is a plain manim ``VGroup``.  It knows nothing about
cameras, zoom or pan: it draws the system in the system's own units and
applies one constant scale, ``system.scale``, to convert those units to
scene units.  Everything about *looking* at the result -- zooming,
panning, tilting -- is ordinary manim, done on the scene's camera.

That means a ``SystemView`` composes like any other mobject::

    view = SystemView(system)
    view.add_to(self)
    self.play(view.animate.shift(RIGHT))

and a ``ThreeDCamera`` scene gets a tilted view for free, because the
artists place their mobjects in 3D and the camera projects them.

Add a view with ``view.add_to(scene)`` rather than ``scene.add(view)``.
The camera is only known once the view joins a scene, and artists that
set ``billboard`` or ``hud`` need to be registered on it.
"""

from manim import ValueTracker, VGroup, linear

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
    artists : dict, list, or None, optional
        How to choose the artists.  ``None`` (default) asks each node for
        its own; a dict ``{node: [artist, ...]}`` overrides individual
        nodes; a list of ``Artist`` replaces the whole assembly.  See
        :func:`~astronim.render.assembly.assemble`.
    progress : float, optional
        Initial progress value.
    scale : float or None, optional
        Scene units per system unit.  ``None`` (default) uses
        ``system.scale``, which fits the system's whole life to the
        frame.  Pass a number to override it.
    **kwargs
        Passed to ``VGroup``.

    Attributes
    ----------
    progress : ValueTracker
        The animation progress.
    scale : float
        Scene units per system unit.
    artists : list of Artist
        The artists, in draw order.
    """

    def __init__(self, system, artists=None, *, progress: float = 0.0, scale: float | None = None, **kwargs):
        super().__init__(**kwargs)
        self.system = system
        self.progress = ValueTracker(progress)
        self.scale = float(system.scale if scale is None else scale)
        self.artists = assemble(system, artists)
        for a in self.artists:  # list order is draw order
            self.add(a)
        self.add_updater(lambda m: m.refresh())
        self.refresh()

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
        billboards = [a for a in self.artists if getattr(a, "billboard", False)]
        hud = [a for a in self.artists if getattr(a, "hud", False)]
        # Register on the camera rather than the scene, so the view stays
        # one mobject and can still be transformed as a whole.  Use
        # pin_to_frame rather than the camera's own methods: those
        # register only the submobjects that exist right now, and a text
        # artist rebuilds its glyphs every time the label changes.
        for artist in billboards:
            pin_to_frame(camera, artist, billboard=True)
        for artist in hud:
            pin_to_frame(camera, artist)
        scene.add(self)
        return self

    def refresh(self):
        """Evaluate the system and redraw every artist.

        Returns
        -------
        SystemView
            ``self``, for chaining.
        """
        frame = self.system.evaluate(self.progress.get_value())
        for a in self.artists:
            if a.shown(frame):
                a.update_from_frame(frame)
            else:
                a.set_opacity(0.0)
        return self

    def add_artist(self, artist):
        """Add an artist to this view (e.g. a ``ClockArtist`` overlay).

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

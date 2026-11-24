"""The ``SystemView`` mobject and the ``play_progress`` helper.

Building a visualisation is four steps, each in its own module:

1. **Build the system** -- :class:`~astronim.systems.base.System`, pure
   physics, no manim.
2. **Assemble the artists** -- :func:`~astronim.render.assembly.assemble`
   asks each node how it looks.
3. **Frame it** -- :func:`~astronim.render.framing.fit_zoom` and friends
   choose the zoom and pan.
4. **Render it** -- this module: ``SystemView`` owns the progress
   tracker, the camera and the artists, and redraws them each frame.

``SystemView`` is the only piece that has to exist for all four; the
other three are plain functions you can call on their own.
"""

import numpy as np
from manim import ValueTracker, VGroup, linear

from .assembly import assemble
from .camera import DEFAULT_FRAME, Camera
from .framing import anchor_pan, fit_zoom, fit_zoom_at

__all__ = ["SystemView", "play_progress"]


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
    camera : Camera, optional
        Camera used to turn 3D positions into screen coordinates.  Its
        ``zoom`` is set from ``zoom`` (or the auto-fit), so pass a camera
        for its orientation, not its zoom.
    zoom : float, callable, or None, optional
        Scene units per system unit.  ``None`` (default) auto-fits the
        system to ``frame``.  Pass a callable of the animation progress
        ``s`` to zoom over time -- see :meth:`zoom_to_fit` for the common
        case of keeping the system the same size as it shrinks or grows.
        Log compression is not a rendering concern -- it changes which
        orbit is drawn -- so it lives on the geometry as
        ``System(..., log=True)``.
    frame : tuple of float, optional
        ``(width, height)`` of the frame in scene units, used to auto-fit
        ``zoom``.  Defaults to the manim frame.
    body_scale : float, optional
        Factor applied to body radii before the zoom, so bodies can be
        drawn larger (or smaller) than their true size relative to the
        orbits.  ``1.0`` (default) is physically faithful.
    margin : float, optional
        Fraction of the frame half-height the largest extent may occupy
        when auto-fitting ``zoom``.
    **kwargs
        Passed to ``VGroup``.

    Attributes
    ----------
    progress : ValueTracker
        The animation progress.
    camera : Camera
        The camera, including the current ``zoom``.
    artists : list of Artist
        The artists, in draw order.
    """

    def __init__(
        self,
        system,
        artists=None,
        *,
        progress: float = 0.0,
        camera=None,
        zoom: float | None = None,
        frame=DEFAULT_FRAME,
        body_scale: float = 1.0,
        margin: float = 0.9,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.system = system
        self.progress = ValueTracker(progress)
        self.camera = camera if camera is not None else Camera()
        self.frame = frame
        self.body_scale = float(body_scale)
        self.camera.zoom = (
            fit_zoom(system, frame, margin, self.body_scale, anchor=self.camera.anchor) if zoom is None else zoom
        )
        if self.camera.anchor:
            self.camera.pan = anchor_pan(system, self.camera.zoom, ease=self.camera.ease)
        self.artists = assemble(system, artists)
        for a in self.artists:  # list order is draw order
            self.add(a.mob)
        self.add_updater(lambda m: m.refresh())
        self.refresh()

    def fit(self, frame=None, *, margin: float = 0.9, body_scale: float | None = None):
        """Re-fit the zoom so the whole system fits ``frame``.

        Recomputes the zoom from the system's own extent so the largest
        extent fits within the given frame (in scene units) with
        ``margin`` to spare.  Call it after changing the system, or to
        fit a different frame (e.g. a 3D camera's view).

        Parameters
        ----------
        frame : tuple of float, optional
            ``(width, height)`` of the frame in scene units.  Defaults to
            the view's ``frame``.
        margin : float, optional
            Fraction of the frame half-height the largest extent may occupy.
        body_scale : float, optional
            Factor applied to body radii before the zoom.  Defaults to
            the view's current ``body_scale``.

        Returns
        -------
        SystemView
            ``self``, for chaining.
        """
        if frame is None:
            frame = self.frame
        if body_scale is not None:
            self.body_scale = float(body_scale)
        self.frame = frame
        self.camera.zoom = fit_zoom(self.system, frame, margin, self.body_scale)
        self.refresh()
        return self

    def zoom_to_fit(self, *, margin: float = 0.9, body_scale: float | None = None):
        """Make the zoom track the system's size as it evolves.

        Instead of one fixed zoom fitted to the system's whole life, the
        zoom is recomputed at every frame from the system's extent *at
        that moment*.  A system that shrinks (an inspiralling binary) or
        grows (an expanding envelope) then keeps a constant size on
        screen, instead of vanishing into a dot or overflowing the frame.

        The zoom stays a pure post-hoc transform, so the physics is
        untouched and the motion is still exactly what the ``System``
        says -- only the magnification changes.

        Parameters
        ----------
        margin : float, optional
            Fraction of the frame half-height the largest extent may occupy.
        body_scale : float, optional
            Factor applied to body radii before the zoom.  Defaults to
            the view's current ``body_scale``.

        Returns
        -------
        SystemView
            ``self``, for chaining.
        """
        if body_scale is not None:
            self.body_scale = float(body_scale)
        frame, scale = self.frame, self.body_scale
        self.camera.zoom = lambda s: fit_zoom_at(self.system, s, frame, margin, scale)
        self.refresh()
        return self

    def refresh(self):
        """Evaluate the system and redraw every artist.

        Returns
        -------
        SystemView
            ``self``, for chaining.
        """
        frame = self.system.evaluate(self.progress.get_value())
        frame.camera = self.camera
        # The system returns positions and radii in its own units (log-
        # compressed when it was built with log=True).  Turning them into
        # screen coordinates is this layer's job, and the camera does all
        # of it: orientation, then zoom, then pan.  Radii are lengths, so
        # they take the zoom (and the body exaggeration) but not the pan.
        #
        # The zoom is resolved once per frame so a time-varying zoom is
        # consistent across positions and radii.
        s = float(np.asarray(frame.s).reshape(-1)[0])
        zoom = self.camera.zoom_at(s)
        pan = self.camera.pan_at(s)
        frame.pos = {n: self.camera.apply(p, zoom=zoom, pan=pan) for n, p in frame.pos.items()}
        frame.radius = {b: r * self.body_scale * zoom for b, r in frame.radius.items()}
        frame.zoom = zoom
        for a in self.artists:
            if a.shown(frame):
                a.update(frame)
            else:
                a.mob.set_opacity(0.0)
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
        self.add(artist.mob)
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

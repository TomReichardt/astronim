"""The ``SystemView`` mobject and the ``play_progress`` helper.

Building a visualisation is four steps, each in its own module:

1. **Build the system** -- :class:`~astronim.systems.base.System`, pure
   physics, no manim.
2. **Assemble the artists** -- :func:`~astronim.render.assembly.assemble`
   asks each node how it looks.
3. **Frame it** -- :func:`~astronim.render.framing.fit_zoom` and friends
   choose the zoom and pan.
4. **Render it** -- this module: ``SystemView`` owns the progress
   tracker, the zoom and the artists, and redraws them each frame.

``SystemView`` is the only piece that has to exist for all four; the
other three are plain functions you can call on their own.

The *orientation* is not astronim's: it comes from the scene's own
manim camera, read via :func:`~astronim.render.projection.rotation`.  A
scene rendered with a ``ThreeDCamera`` therefore gets a tilted view for
free, and one rendered with the default 2D camera gets the top-down view
it always had.
"""

import numpy as np
from manim import ValueTracker, VGroup, linear

from .assembly import assemble
from .framing import anchor_pan, fit_zoom, fit_zoom_at
from .projection import project, rotation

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
    camera : manim.Camera, optional
        The scene's camera, used only for its orientation.  Pass
        ``self.camera`` from a ``ThreeDCamera`` scene to get a tilted
        view; ``None`` (default) is the top-down view.  The zoom is
        astronim's, not the camera's -- see ``zoom``.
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
    camera : manim.Camera or None
        The scene's camera, read for its orientation each frame.
    zoom : float or callable
        Scene units per system unit, or a callable of the progress.
    pan : array_like or callable
        ``(2,)`` screen offset, or a callable of the progress.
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
        anchor: bool = False,
        ease: float = 0.05,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.system = system
        self.progress = ValueTracker(progress)
        self.camera = camera
        self.frame = frame
        self.body_scale = float(body_scale)
        self.anchor = bool(anchor)
        self.ease = float(ease)
        self.zoom = fit_zoom(system, frame, margin, self.body_scale, anchor=self.anchor) if zoom is None else zoom
        self.pan = anchor_pan(system, self.zoom, ease=self.ease) if self.anchor else (0.0, 0.0)
        self.artists = assemble(system, artists)
        for a in self.artists:  # list order is draw order
            self.add(a)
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
        self.zoom = fit_zoom(self.system, frame, margin, self.body_scale, anchor=self.anchor)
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
        self.zoom = lambda s: fit_zoom_at(self.system, s, frame, margin, scale)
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
        # The system returns positions and radii in its own units (log-
        # compressed when it was built with log=True).  Turning them into
        # screen coordinates is this layer's job: the scene's camera says
        # which way to look, and the zoom and pan say how big and where.
        # Radii are lengths, so they take the zoom (and the body
        # exaggeration) but not the pan.
        #
        # The zoom is resolved once per frame so a time-varying zoom is
        # consistent across positions and radii.
        s = frame.progress
        zoom = self.zoom_at(s)
        pan = self.pan_at(s)
        rot = rotation(self.camera)
        frame.pos = {n: project(p, rot=rot, zoom=zoom, pan=pan) for n, p in frame.pos.items()}
        frame.radius = {b: r * self.body_scale * zoom for b, r in frame.radius.items()}
        # Artists that draw something the frame does not contain (an orbit
        # curve, a trail, a ring) map it through this, so they land where
        # the bodies did without knowing anything about cameras.
        frame.project = self._projection(rot)
        for a in self.artists:
            if a.shown(frame):
                a.update_from_frame(frame)
            else:
                a.set_opacity(0.0)
        return self

    def _projection(self, rot):
        """A ``(points, s) -> points`` mapping for this view.

        The zoom and pan may vary over time, so the mapping resolves them
        per sample: a trail spanning a range of progress needs each point
        mapped with the zoom in effect when it was drawn.

        Parameters
        ----------
        rot : ndarray
            Shape ``(3, 3)`` rotation to project with.

        Returns
        -------
        callable
            ``(points, s) -> points``, both shape ``(..., 3)``.
        """

        def project_at(points, s):
            return project(points, rot=rot, zoom=self.zoom_at(s), pan=self.pan_at(s))

        return project_at

    def zoom_at(self, s):
        """The zoom in effect at animation progress ``s``.

        Parameters
        ----------
        s : float or array_like
            Animation progress.  An array gives one zoom per value, which
            is what a trail needs when the zoom varies over time.

        Returns
        -------
        float or ndarray
            Scene units per system unit.
        """
        if not callable(self.zoom):
            return float(self.zoom)
        s = np.asarray(s, dtype=float)
        return float(self.zoom(float(s))) if s.ndim == 0 else np.asarray(self.zoom(s), dtype=float)

    def pan_at(self, s):
        """The pan in effect at animation progress ``s``.

        Parameters
        ----------
        s : float or array_like
            Animation progress.  An array gives one ``(x, y)`` offset per
            value, which is what a trail needs when the pan varies over
            time.

        Returns
        -------
        ndarray
            ``(2,)`` for scalar ``s``, ``(n, 2)`` for an array.
        """
        if not callable(self.pan):
            return np.asarray(self.pan, dtype=float)
        s = np.asarray(s, dtype=float)
        out = self.pan(float(s)) if s.ndim == 0 else self.pan(s)
        return np.asarray(out, dtype=float)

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

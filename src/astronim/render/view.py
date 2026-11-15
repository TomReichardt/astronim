"""The ``SystemView`` mobject and the ``play_progress`` helper.

``SystemView`` owns a progress tracker, a camera and a list of artists.
Each frame it evaluates the ``System`` once, hands the result to its
:class:`~astronim.render.camera.Camera` to turn into screen coordinates,
and passes the resulting :class:`~astronim.systems.base.Frame` to every
artist; artists decide how to draw it.

Scaling lives here rather than on the ``System`` because it is a
*rendering* concern: the same physical system can be drawn at different
zooms, in different frames, or from different cameras without changing
the physics.

Artists can be supplied in three ways:

* ``artists=None`` (default): auto-built from the
  :data:`~astronim.render.registry.ARTIST_REGISTRY` by walking the
  system's nodes, plus trails (unless ``trails=False``).
* ``artists={node: [artist, ...]}``: a dict keyed by node — those
  nodes use the given artists, the rest are auto-built (plus trails
  unless ``trails=False``).
* ``artists=[artist, ...]``: a plain list — full manual control (no
  auto trails).
"""

import numpy as np
from manim import ValueTracker, VGroup, linear

from ..scale import system_extent, system_extent_at
from .camera import DEFAULT_FRAME, Camera
from .registry import artists_for
from .trails import trails

__all__ = ["SystemView", "play_progress"]


def _fit_zoom(system, frame, margin, body_scale):
    """Zoom that makes the system's largest extent fill ``frame``.

    The system's extent is measured in its own units (log-compressed when
    it was built with ``log=True``), so this is a plain linear zoom on top
    of whatever geometry the system already has.

    Parameters
    ----------
    system : System
        The system to fit.
    frame : tuple of float
        ``(width, height)`` of the frame in scene units.
    margin : float
        Fraction of the frame half-height the largest extent may occupy.
    body_scale : float
        Factor applied to body radii before measuring.

    Returns
    -------
    float
        Scene units per system unit.
    """
    width, height = frame
    half = min(width, height) / 2.0 * margin
    _, hi = system_extent(system, body_scale)
    return half / hi if hi > 0 else 1.0


def _fit_zoom_at(system, s, frame, margin, body_scale):
    """Zoom that makes the system's extent *at progress* ``s`` fill ``frame``.

    The time-varying counterpart of :func:`_fit_zoom`: it measures the
    system at one instant instead of over its whole life, so a system
    that shrinks or grows keeps a constant size on screen.

    Parameters
    ----------
    system : System
        The system to fit.
    s : float
        Animation progress to measure at.
    frame : tuple of float
        ``(width, height)`` of the frame in scene units.
    margin : float
        Fraction of the frame half-height the largest extent may occupy.
    body_scale : float
        Factor applied to body radii before measuring.

    Returns
    -------
    float
        Scene units per system unit.
    """
    width, height = frame
    half = min(width, height) / 2.0 * margin
    s = np.asarray(s, dtype=float)
    hi = system_extent_at(system, system.time_map(s), body_scale)
    zoom = np.where(hi > 0, half / np.where(hi > 0, hi, 1.0), 1.0)
    return float(zoom) if s.ndim == 0 else zoom


class SystemView(VGroup):
    """Mobject that renders a ``System``.

    Animate ``view.progress`` from 0 to 1.

    Parameters
    ----------
    system : System
        The system to render.
    artists : iterable of Artist, dict, or None, optional
        How to choose the artists:

        * ``None`` (default): auto-build from the artist registry by
          walking the system's nodes.
        * a dict ``{node: [artist, ...]}``: use the given artists for
          those nodes, auto-build the rest.
        * a list of ``Artist``: use exactly those (full manual control).
    trails : bool or dict, optional
        Whether to add trails to the auto-built artists.  ``True``
        (default) uses the default trail settings; a dict is passed as
        keyword arguments to :func:`~astronim.render.trails.trails`.
        Ignored when ``artists`` is a plain list.
    progress : float, optional
        Initial progress value.
    camera : Camera, optional
        Camera used to turn 3D positions into screen coordinates.  Its
        ``zoom`` is set from ``zoom`` (or the auto-fit), so pass a camera
        for its orientation, not its zoom.
    zoom : float, callable, or None, optional
        Scene units per system unit.  ``None`` (default) auto-fits the
        system to ``frame``.  Pass a callable of the animation progress
        ``s`` to zoom over time — see :meth:`zoom_to_fit` for the common
        case of keeping the system the same size as it shrinks or grows.
        Log compression is not a rendering concern — it changes which
        orbit is drawn — so it lives on the geometry as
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
    """

    def __init__(
        self,
        system,
        artists=None,
        *,
        trails=True,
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
        self.camera.zoom = _fit_zoom(system, frame, margin, self.body_scale) if zoom is None else zoom
        self.artists = _resolve_artists(system, artists, trails)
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
        self.camera.zoom = _fit_zoom(self.system, frame, margin, self.body_scale)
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
        says — only the magnification changes.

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
        self.camera.zoom = lambda s: _fit_zoom_at(self.system, s, frame, margin, scale)
        self.refresh()
        return self

    def refresh(self):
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
        frame.pos = {n: self.camera.apply(p, zoom=zoom) for n, p in frame.pos.items()}
        frame.radius = {b: r * self.body_scale * zoom for b, r in frame.radius.items()}
        frame.zoom = zoom
        for a in self.artists:
            a.update(frame)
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


def _resolve_artists(system, artists, trails):
    """Turn the ``artists`` argument into a flat list of artists."""
    if artists is None:
        out = _auto_artists(system)
        out += _trails_for(system, trails)
        return out
    if isinstance(artists, dict):
        overrides = artists
        out = []
        for node in system.nodes:
            if node in overrides:
                out.extend(overrides[node])
            else:
                out.extend(artists_for(node, system))
        out += _trails_for(system, trails)
        return out
    return list(artists)


def _trails_for(system, trails_arg):
    """Build trails from the ``trails`` argument (True or a dict of kwargs)."""
    if not trails_arg:
        return []
    if trails_arg is True:
        return trails(system)
    return trails(system, **trails_arg)


def _auto_artists(system):
    """Auto-build artists for every node from the registry."""
    from .defaults import register_defaults

    register_defaults()
    out = []
    for node in system.nodes:
        out.extend(artists_for(node, system))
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

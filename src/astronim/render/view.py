"""The ``SystemView`` mobject and the ``play_progress`` helper.

``SystemView`` owns a progress tracker, a length scale and a list of
artists.  Each frame it evaluates the ``System`` once, maps the physical
result into scene units with its :class:`~astronim.scale.LengthScale`,
and hands the resulting :class:`~astronim.systems.base.Frame` to every
artist; artists decide how to draw it.

Scaling lives here rather than on the ``System`` because it is a
*rendering* concern: the same physical system can be drawn at different
scales, in different frames, or from different cameras without changing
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

from manim import ValueTracker, VGroup, linear

from ..scale import DEFAULT_FRAME, LengthScale
from .camera import Camera
from .registry import artists_for
from .trails import trails

__all__ = ["SystemView", "play_progress"]


def _resolve_scale(scale, body_scale):
    """Turn the ``scale`` argument into a :class:`LengthScale`.

    The view's scale is always **linear**: it maps the system's own length
    units onto the screen.  Log compression is not a rendering concern —
    it changes which orbit is drawn, so it lives on the geometry as
    ``System(..., log=True)``.

    Parameters
    ----------
    scale : LengthScale or None
        ``None`` (default) -> a linear scale, auto-fitted to the system.
        A :class:`LengthScale` -> used as-is (explicit).
    body_scale : float
        Radius exaggeration factor (applied when building a new scale).

    Returns
    -------
    LengthScale
        The scale to use.

    Raises
    ------
    ValueError
        If a log scale is requested, or if ``body_scale`` is passed
        alongside an explicit ``LengthScale``.
    """
    if isinstance(scale, LengthScale):
        if body_scale != 1.0 and body_scale != scale.body_scale:
            raise ValueError("pass body_scale on the LengthScale itself, not alongside an explicit scale")
        return scale
    if scale is not None:
        raise ValueError(
            f"scale={scale!r} is not supported: the view's scale is always linear. "
            "For log-compressed orbits pass log=True to System(...) instead."
        )
    return LengthScale("linear", body_scale=body_scale)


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
        Camera used to project 3D positions onto the screen plane.
    scale : LengthScale or None, optional
        How to map the system's length units to scene units:

        * ``None`` (default): a linear :class:`~astronim.scale.LengthScale`
          auto-fitted to the system and ``frame``.
        * a :class:`~astronim.scale.LengthScale`: used as-is (explicit).

        This scale is always linear.  Log compression is not a rendering
        concern — it changes which orbit is drawn — so it lives on the
        geometry as ``System(..., log=True)``.  Separations and radii
        share this one scale, so drawn sizes are physically comparable.
    frame : tuple of float, optional
        ``(width, height)`` of the frame in scene units, used to auto-fit
        ``scale``.  Defaults to the manim frame.
    body_scale : float, optional
        Factor applied to body radii before the shared conversion, so
        bodies can be drawn larger (or smaller) than their true size
        relative to the orbits.  ``1.0`` (default) is physically faithful.
    margin : float, optional
        Fraction of the frame half-height the largest extent may occupy
        when auto-fitting ``scale``.
    **kwargs
        Passed to ``VGroup``.

    Attributes
    ----------
    progress : ValueTracker
        The animation progress.
    scale : LengthScale
        The physical -> scene length scale.
    """

    def __init__(
        self,
        system,
        artists=None,
        *,
        trails=True,
        progress: float = 0.0,
        camera=None,
        scale=None,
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
        self.scale = _resolve_scale(scale, body_scale)
        if self.scale.domain is None or self.scale.range is None:
            self.scale.fit(system, frame=frame, margin=margin)
        self.artists = _resolve_artists(system, artists, trails)
        for a in self.artists:  # list order is draw order
            self.add(a.mob)
        self.add_updater(lambda m: m.refresh())
        self.refresh()

    def fit(self, frame=None, *, margin: float = 0.9, body_scale: float | None = None):
        """Re-fit the length scale so the whole system fits ``frame``.

        Rebuilds the scale from the system's own extent so the largest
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
            Factor applied to body radii before the shared conversion.
            Defaults to the current scale's ``body_scale``.

        Returns
        -------
        SystemView
            ``self``, for chaining.
        """
        if frame is None:
            frame = self.frame
        if body_scale is None:
            body_scale = self.scale.body_scale
        self.frame = frame
        self.scale = LengthScale("linear", body_scale=body_scale).fit(self.system, frame=frame, margin=margin)
        self.refresh()
        return self

    def refresh(self):
        frame = self.system.evaluate(self.progress.get_value())
        frame.camera = self.camera
        # The system returns positions and radii in its own units (log-
        # compressed when it was built with log=True).  Mapping them to
        # scene units is this layer's job.  The scale is linear with a
        # zero-based domain, so it is a pure scalar multiply and can be
        # applied to whole position vectors.
        frame.pos = {n: self.scale.sep(p) for n, p in frame.pos.items()}
        frame.radius = {b: self.scale.radius(r) for b, r in frame.radius.items()}
        frame.scale = self.scale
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

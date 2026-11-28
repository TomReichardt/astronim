"""Mapping physical units to scene units (no manim dependency).

Manim draws in *scene units* (roughly -7 to +7 across the frame), but
simulation output is in physical units (separations in AU, radii in
solar radii, ...).  These can span orders of magnitude, so a linear
map would make the inner parts of a system invisible next to the outer
parts.

:class:`Scale` is a callable physical -> scene map.  :func:`log_scale`
and :func:`linear_scale` build the two useful kinds, and
:func:`system_extent` measures a system's own length range so the render
layer can fit it to the frame.

Log compression of *orbits* is not a rendering concern — it changes
which orbit is drawn — so it lives on the geometry as
``System(..., log=True)``.  The render layer's own mapping is a plain
linear scale, :func:`fit_scale`.
"""

import numpy as np

__all__ = ["Scale", "log_scale", "linear_scale", "system_extent", "system_extent_at", "fit_scale"]


class Scale:
    """A callable mapping physical values -> scene values.

    Parameters
    ----------
    fn : callable
        Maps physical -> scene.
    name : str, optional
        Short description (e.g. ``"AU -> scene"``) used in diagnostics.
    """

    def __init__(self, fn, name: str = ""):
        self._fn = fn
        self.name = name

    def __call__(self, x):
        return np.asarray(self._fn(np.asarray(x, dtype=float)), dtype=float)

    def __repr__(self):
        return f"Scale({self.name or '...'})"


def log_scale(lo, hi, *, span: float = 14.0, center: bool = True, offset: float = 0.0, name: str = ""):
    """Map physical values in ``[lo, hi]`` to scene values.

    Uses a log transform, so values spanning orders of magnitude are
    compressed onto the screen.  ``lo`` and ``hi`` are the smallest and
    largest physical values you expect (e.g. the smallest and largest
    separation in your system).  Values outside ``[lo, hi]`` are clamped.

    Parameters
    ----------
    lo, hi : float
        Smallest and largest physical values to map.
    span : float, optional
        Total scene range the values map to.
    center : bool, optional
        If True (default), maps ``[lo, hi]`` to ``[-span/2, span/2]`` (good
        for separations, so the system is centred on screen); if False, maps
        to ``[0, span]`` (good for radii, so the smallest body is tiny).
    offset : float, optional
        Added to every output value, so ``lo`` maps to ``offset`` instead of
        0 (useful to give the smallest orbit a visible size).
    name : str, optional
        Short name for diagnostics.

    Returns
    -------
    Scale
        The log scale.

    Raises
    ------
    ValueError
        If ``lo`` and ``hi`` do not satisfy ``0 < lo < hi``.
    """
    lo, hi = float(lo), float(hi)
    if not (0 < lo < hi):
        raise ValueError("need 0 < lo < hi")
    llo, lhi = np.log(lo), np.log(hi)
    off = -span / 2.0 if center else 0.0

    def fn(x):
        x = np.clip(np.asarray(x, dtype=float), lo, hi)
        return (np.log(x) - llo) / (lhi - llo) * span + off + offset

    return Scale(fn, name or f"log_scale({lo:g}..{hi:g})")


def linear_scale(lo, hi, *, span: float = 14.0, name: str = ""):
    """Map physical values in ``[lo, hi]`` to scene values in ``[-span/2, span/2]``.

    Linear version of :func:`log_scale`; use when your values span a small
    range (less than about an order of magnitude).

    Parameters
    ----------
    lo, hi : float
        Smallest and largest physical values to map.
    span : float, optional
        Total scene range the values map to.
    name : str, optional
        Short name for diagnostics.

    Returns
    -------
    Scale
        The linear scale.

    Raises
    ------
    ValueError
        If ``lo`` and ``hi`` do not satisfy ``lo < hi``.
    """
    lo, hi = float(lo), float(hi)
    if not (lo < hi):
        raise ValueError("need lo < hi")

    def fn(x):
        x = np.clip(np.asarray(x, dtype=float), lo, hi)
        return (x - lo) / (hi - lo) * span - span / 2.0

    return Scale(fn, name or f"linear_scale({lo:g}..{hi:g})")


def _extent_values(system, t, body_scale):
    """All the lengths in a system at time(s) ``t``, as one ``(n_t, n_v)`` array.

    Rows are times, columns are the individual lengths (separations,
    radii, and how far each node actually sits from the root).

    Each column is measured in the units the frame reports it in, so the
    extent describes the same geometry the renderer will draw.  For a
    log-compressed system that means separations go through the map (the
    placement compresses them before the Kepler solve) while radii do not
    (the frame reports radii raw).  Mapping radii here as well would make
    the extent disagree with the frame, and would collapse the smallest
    body to zero length.

    The reach column is what makes a custom :class:`~astronim.placements.Placement`
    visible to the auto-fit: a placement can put a body anywhere, and
    nothing in the tree records that distance except the evaluated
    positions themselves.  It is *additive* -- for the built-in
    placements the separation already dominates, so existing systems keep
    exactly the extent they had before.

    The separation column comes from each placement's own
    :meth:`~astronim.placements.base.Placement.extent`, so this function
    stays generic: it asks the tree what lengths it spans rather than
    knowing about orbits.
    """
    from .bodies import Body

    t = np.atleast_1d(np.asarray(t, dtype=float))
    cols = []
    for p in getattr(system, "placements", ()):
        cols.extend(p.extent(system, t))
    for b in system.nodes_of(Body):
        cols.append(np.asarray(b.props["radius"](t), dtype=float) * body_scale)
    # Where the nodes actually are.  Positions are already in the units
    # the system's geometry produces, so they are not mapped again.
    frame = system.evaluate(system.time_map.inverse(t), with_props=False)
    reach = np.zeros(t.shape, dtype=float)
    for p in frame.pos.values():
        reach = np.maximum(reach, np.linalg.norm(np.asarray(p, dtype=float), axis=-1))
    cols.append(reach)
    if not cols:
        return np.ones((t.size, 1))
    return np.stack([np.broadcast_to(np.asarray(c, dtype=float), t.shape) for c in cols], axis=-1)


def system_extent(system, body_scale: float = 1.0, *, t=None):
    """Return the ``(lo, hi)`` length extent of a system, in its own units.

    Considers orbit separations and body radii (times ``body_scale``).
    Falls back to ``(1.0, 1.0)`` if the system has no lengths.

    When the system log-compresses its orbits, the separations are mapped
    through that same map, so the result is in the units the system's
    positions actually use.  This matters: a linear fit over raw physical
    separations would be wrong for a log system.

    Parameters
    ----------
    system : System
        The system (must expose ``nodes_of`` and ``t_grid``).
    body_scale : float, optional
        Factor applied to body radii before measuring.
    t : array_like, optional
        Simulation time(s) to measure at.  Defaults to the system's whole
        ``t_grid``, i.e. the extent over its entire life.  Pass a single
        time to measure the extent at that instant.

    Returns
    -------
    tuple of float
        ``(lo, hi)`` extent, in the system's own length units.
    """
    if t is None:
        t = system.t_grid
    v = _extent_values(system, t, body_scale).ravel()
    v = v[np.isfinite(v) & (v > 0)]
    if v.size == 0:
        return (1.0, 1.0)
    lo, hi = float(v.min()), float(v.max())
    if lo == hi:
        # Degenerate: give a small non-zero span so the transform is valid.
        hi = lo * 1.0001 if lo > 0 else 1.0
    return (lo, hi)


def system_extent_at(system, t, body_scale: float = 1.0):
    """Return the largest length in a system at each time in ``t``.

    The per-instant counterpart of :func:`system_extent`: instead of one
    ``(lo, hi)`` over the system's whole life, this gives the extent at
    every time.

    Parameters
    ----------
    system : System
        The system to measure.
    t : array_like
        Simulation time(s) to measure at.
    body_scale : float, optional
        Factor applied to body radii before measuring.

    Returns
    -------
    ndarray
        The largest length at each time, in the system's own units.  Has
        the same shape as ``t``.
    """
    t = np.asarray(t, dtype=float)
    v = _extent_values(system, t, body_scale)
    v = np.where(np.isfinite(v) & (v > 0), v, 0.0)
    hi = v.max(axis=-1)
    hi = np.where(hi > 0, hi, 1.0)
    return hi.reshape(t.shape) if t.ndim > 0 else float(hi.reshape(-1)[0])


def fit_scale(system, frame=(14.222, 8.0), margin: float = 0.9, body_scale: float = 1.0):
    """The factor that maps a system's own units onto the scene.

    A system is built in whatever units its physics uses -- AU,
    solar radii, or log-compressed units -- and those can span orders of
    magnitude.  Manim, meanwhile, draws in scene units where the frame is
    about 14 wide.  This is the one number that converts between them::

        scene_point = fit_scale(system) * system_point

    It is measured over the system's *whole life*, so a system that grows
    or shrinks never overflows the frame.  It is a constant, computed
    once, so it is a plain unit conversion rather than a camera move --
    zooming and panning are the scene's business, not the system's.

    Parameters
    ----------
    system : System
        The system to measure.
    frame : tuple of float, optional
        ``(width, height)`` of the frame in scene units.
    margin : float, optional
        Fraction of the frame half-height the largest extent may occupy.
    body_scale : float, optional
        Factor applied to body radii before measuring, so bodies drawn
        larger than life are still fitted.

    Returns
    -------
    float
        Scene units per system unit.
    """
    width, height = frame
    half = min(width, height) / 2.0 * margin
    _, hi = system_extent(system, body_scale)
    return half / hi if hi > 0 else 1.0

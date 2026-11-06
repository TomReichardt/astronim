"""Automatic physical -> scene scaling for a System (no manim dependency).

When a user builds a ``System`` without explicit ``sep_map`` /
``radius_map``, we choose sensible defaults from the system's own
physical extent so the whole system fits the frame and bodies stay
visible but small relative to their orbits.

Separations are mapped to positive scene distances so the largest orbit
fits the frame (log scale, one-sided; the root is placed at the
origin, so the system is centred on screen).  Radii are mapped so the
largest body is a small fraction of the frame (log scale, one-sided),
keeping bodies visible but small relative to their orbits.

The frame size is explicit: :func:`auto_scale` takes a ``frame``
argument (a ``(width, height)`` pair in scene units, defaulting to the
manim frame) so the mapping is guaranteed to fit on screen rather than
relying on hidden magic numbers.
"""

import numpy as np

from ..bodies import Body
from ..scale import log_scale
from .group import OrbitGroup

__all__ = ["auto_scale", "fit_to_frame"]

#: Default manim frame size in scene units (width, height).
DEFAULT_FRAME = (14.222, 8.0)


def _extent(system):
    """Return ``(sep_lo, sep_hi, rad_lo, rad_hi)`` over the whole run."""
    sep_vals, rad_vals = [], []
    for g in system.nodes_of(OrbitGroup):
        sep_vals.append(np.asarray(g.sep(system.t_grid), dtype=float))
    for b in system.nodes_of(Body):
        rad_vals.append(np.asarray(b.props["radius"](system.t_grid), dtype=float))
    sep_vals = np.concatenate(sep_vals) if sep_vals else np.array([1.0])
    rad_vals = np.concatenate(rad_vals) if rad_vals else np.array([1.0])
    sep_vals = sep_vals[np.isfinite(sep_vals) & (sep_vals > 0)]
    rad_vals = rad_vals[np.isfinite(rad_vals) & (rad_vals > 0)]
    return (
        float(sep_vals.min()),
        float(sep_vals.max()),
        float(rad_vals.min()),
        float(rad_vals.max()),
    )


def fit_to_frame(system, frame=DEFAULT_FRAME, *, margin: float = 0.9):
    """Build ``sep_map`` / ``radius_map`` so the whole system fits ``frame``.

    The largest orbit maps to a radius that fits within the frame's
    half-height (times ``margin``), so the whole system is guaranteed
    visible on screen.  Bodies are mapped to small visible dots.

    Parameters
    ----------
    system : System
        The system (must expose ``nodes_of`` and ``t_grid``).
    frame : tuple of float, optional
        ``(width, height)`` of the frame in scene units.
    margin : float, optional
        Fraction of the frame half-height the largest orbit may occupy
        (``0 < margin <= 1``; smaller leaves more room).

    Returns
    -------
    tuple of callable
        ``(sep_map, radius_map)``.
    """
    width, height = frame
    half = min(width, height) / 2.0 * margin
    sep_lo, sep_hi, rad_lo, rad_hi = _extent(system)
    if sep_lo < sep_hi:
        sep_map = log_scale(sep_lo, sep_hi, span=half, center=False, offset=0.5)
    else:
        def sep_map(a):
            return half * np.asarray(a, dtype=float) / sep_hi
    if rad_lo < rad_hi:
        radius_map = log_scale(rad_lo, rad_hi, span=0.15, center=False, offset=0.02)
    else:
        def radius_map(r):
            return 0.15 * np.asarray(r, dtype=float) / rad_hi
    return sep_map, radius_map


def auto_scale(system, sep_map, radius_map, *, frame=DEFAULT_FRAME, margin: float = 0.9):
    """Return ``(sep_map, radius_map)``, filling in any that are None.

    Parameters
    ----------
    system : System
        Must expose ``nodes_of`` (with ``sep`` / ``props["radius"]``) and
        ``t_grid`` (the simulation-time grid).
    sep_map : callable or None
        Existing separation map, or None to auto-generate.
    radius_map : callable or None
        Existing radius map, or None to auto-generate.
    frame : tuple of float, optional
        ``(width, height)`` of the frame in scene units (defaults to the
        manim frame).  Used only when a map is auto-generated.
    margin : float, optional
        Fraction of the frame half-height the largest orbit may occupy.

    Returns
    -------
    tuple of callable
        ``(sep_map, radius_map)`` with any None values filled in.
    """
    if sep_map is None or radius_map is None:
        auto_sep, auto_rad = fit_to_frame(system, frame=frame, margin=margin)
        if sep_map is None:
            sep_map = auto_sep
        if radius_map is None:
            radius_map = auto_rad
    return sep_map, radius_map

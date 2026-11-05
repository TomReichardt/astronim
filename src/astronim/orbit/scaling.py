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
"""

import numpy as np

from ..bodies import Body
from ..scale import log_scale
from .group import OrbitGroup

__all__ = ["auto_scale"]


def auto_scale(system, sep_map, radius_map):
    """Return ``(sep_map, radius_map)``, filling in any that are None.

    Parameters
    ----------
    system : System
        Must expose ``groups`` (with ``sep``), ``bodies`` (with
        ``props["radius"]``) and ``t_grid`` (the simulation-time grid).
    sep_map : callable or None
        Existing separation map, or None to auto-generate.
    radius_map : callable or None
        Existing radius map, or None to auto-generate.

    Returns
    -------
    tuple of callable
        ``(sep_map, radius_map)`` with any None values filled in.
    """
    # Physical extent of separations and radii over the whole run.
    sep_vals, rad_vals = [], []
    for g in system.nodes_of(OrbitGroup):
        sep_vals.append(np.asarray(g.sep(system.t_grid), dtype=float))
    for b in system.nodes_of(Body):
        rad_vals.append(np.asarray(b.props["radius"](system.t_grid), dtype=float))
    sep_vals = np.concatenate(sep_vals) if sep_vals else np.array([1.0])
    rad_vals = np.concatenate(rad_vals) if rad_vals else np.array([1.0])
    sep_vals = sep_vals[np.isfinite(sep_vals) & (sep_vals > 0)]
    rad_vals = rad_vals[np.isfinite(rad_vals) & (rad_vals > 0)]
    sep_lo, sep_hi = float(sep_vals.min()), float(sep_vals.max())
    rad_lo, rad_hi = float(rad_vals.min()), float(rad_vals.max())

    if sep_map is None:
        if sep_lo < sep_hi:
            # Map separations to positive scene distances (the root is
            # placed at the origin, so the system is centred on screen).
            # The largest orbit maps to a radius that fits within the
            # manim frame (half-height 4.0), so the whole system is
            # visible with a little margin; the smallest orbit maps to a
            # small positive value so it keeps a visible size.
            sep_map = log_scale(sep_lo, sep_hi, span=3.0, center=False, offset=0.5)
        else:
            # Constant separation: scale it so the orbit fits the frame.
            def sep_map(a):
                return 3.0 * np.asarray(a, dtype=float) / sep_hi
    if radius_map is None:
        if rad_lo < rad_hi:
            # Map the largest radius to a small scene size so bodies are
            # visible dots, small relative to the frame and their orbits.
            # The smallest body maps to a small positive value so it
            # stays visible too.
            radius_map = log_scale(rad_lo, rad_hi, span=0.15, center=False, offset=0.02)
        else:
            # Constant radius: keep it a small visible dot.
            def radius_map(r):
                return 0.15 * np.asarray(r, dtype=float) / rad_hi
    return sep_map, radius_map

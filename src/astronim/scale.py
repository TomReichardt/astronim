"""Mapping physical units to scene units (no manim dependency).

Manim draws in *scene units* (roughly -7 to +7 across the frame), but
simulation output is in physical units (separations in AU, radii in
solar radii, ...).  These can span orders of magnitude, so a linear
map would make the inner parts of a system invisible next to the outer
parts.

A :class:`Scale` is a named, reusable mapping from physical values to
scene values.  It makes the unit conversion explicit and lets you share
one mapping across many systems, instead of hand-writing magic log
formulas in every script.

The default :func:`log_scale` compresses a range of physical values
into the scene frame using a log transform, which is what you want when
separations or radii span orders of magnitude.
"""

import numpy as np

__all__ = ["Scale", "log_scale", "linear_scale"]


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

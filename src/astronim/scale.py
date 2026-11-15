"""Mapping physical units to scene units (no manim dependency).

Manim draws in *scene units* (roughly -7 to +7 across the frame), but
simulation output is in physical units (separations in AU, radii in
solar radii, ...).  These can span orders of magnitude, so a linear
map would make the inner parts of a system invisible next to the outer
parts.

:class:`LengthScale` is the high-level tool: it maps *physical length*
to *scene length* with one transform (linear or log), and applies an
optional ``body_scale`` exaggeration to radii.  Because separations and
radii are both lengths, they share one scale, so drawn sizes are
physically comparable (a body that engulfs an orbit visibly does so).

A ``LengthScale`` is owned by the render layer
(:class:`~astronim.render.view.SystemView`), not by the
:class:`~astronim.systems.base.System`: the system is purely physical,
and scaling is a rendering concern.

:class:`Scale`, :func:`log_scale` and :func:`linear_scale` are the
low-level primitives that :class:`LengthScale` is built from; use them
directly only if you need a custom mapping.
"""

import numpy as np

__all__ = ["Scale", "log_scale", "linear_scale", "LengthScale", "system_extent"]

#: Default manim frame size in scene units (width, height).
DEFAULT_FRAME = (14.222, 8.0)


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


class LengthScale:
    """Maps physical length -> scene length with one transform.

    This is the single scaling concept the render layer needs (see
    :class:`~astronim.render.view.SystemView`).  Separations and radii
    are both lengths, so they share one transform; drawn sizes are
    therefore physically comparable (a body whose physical radius
    exceeds an orbit's separation visibly reaches past it).

    The pipeline is::

        physical length
          -> [optional exaggeration]   radius *= body_scale
          -> [world transform]         linear or log, domain -> range
          -> scene length

    Parameters
    ----------
    kind : str, optional
        ``"linear"`` (default; physically faithful) or ``"log"``
        (compresses values spanning orders of magnitude).
    domain : tuple of float, optional
        Physical ``(lo, hi)`` to map.  ``None`` (default) means "fit to
        the system" via :meth:`fit`.
    range : tuple of float, optional
        Scene ``(lo, hi)`` to map onto.  ``None`` (default) means "fit to
        the frame" via :meth:`fit`.
    body_scale : float, optional
        Factor applied to body radii *before* the transform, so bodies can
        be drawn larger (or smaller) than their true size relative to the
        orbits.  ``1.0`` (default) is physically faithful.

    Attributes
    ----------
    kind : str
        The transform kind (``"linear"`` or ``"log"``).
    domain : tuple of float or None
        The physical domain.
    range : tuple of float or None
        The scene range.
    body_scale : float
        The radius exaggeration factor.
    """

    def __init__(self, kind="linear", *, domain=None, range=None, body_scale: float = 1.0):
        if kind not in ("linear", "log"):
            raise ValueError("kind must be 'linear' or 'log'")
        self.kind = kind
        self.domain = tuple(domain) if domain is not None else None
        self.range = tuple(range) if range is not None else None
        self.body_scale = float(body_scale)
        self._fn = None
        self._rebuild()

    def _rebuild(self):
        """(Re)build the underlying transform from domain/range/kind."""
        if self.domain is None or self.range is None:
            self._fn = None
            return
        lo, hi = self.domain
        rlo, rhi = self.range
        span = rhi - rlo
        if self.kind == "log":
            if not (0 < lo < hi):
                raise ValueError("log scale needs 0 < domain_lo < domain_hi")
            llo, lhi = np.log(lo), np.log(hi)

            def fn(x):
                x = np.clip(np.asarray(x, dtype=float), lo, hi)
                return (np.log(x) - llo) / (lhi - llo) * span + rlo

        else:
            if not (lo < hi):
                raise ValueError("linear scale needs domain_lo < domain_hi")

            def fn(x):
                x = np.clip(np.asarray(x, dtype=float), lo, hi)
                return (x - lo) / (hi - lo) * span + rlo

        self._fn = fn

    def _world(self, x):
        if self._fn is None:
            raise ValueError("LengthScale has no domain/range; call fit() first")
        return self._fn(x)

    def sep(self, a):
        """Map a physical separation to a scene length.

        Separations are non-negative, so values are clipped to the domain.
        Use :meth:`pos` for position vectors, which are signed.

        Parameters
        ----------
        a : array_like
            Physical separation(s).

        Returns
        -------
        ndarray
            Scene length(s).
        """
        return self._world(a)

    def pos(self, p):
        """Map a position vector from system units to scene units.

        Positions are *signed*, so they must not be clipped to the domain
        the way :meth:`sep` clips lengths — doing so would fold every
        negative coordinate onto zero and squash the scene into one
        quadrant.  Instead the transform is applied to the magnitude and
        the original direction is preserved.

        Parameters
        ----------
        p : array_like
            Position(s), shape ``(..., 3)`` or any shape.

        Returns
        -------
        ndarray
            Scene position(s), same shape as ``p``.
        """
        p = np.asarray(p, dtype=float)
        r = np.linalg.norm(p, axis=-1, keepdims=True)
        safe = np.where(r > 0.0, r, 1.0)
        return self._world(r) * p / safe

    def radius(self, r):
        """Map a physical radius to a scene length (applies ``body_scale``).

        Parameters
        ----------
        r : array_like
            Physical radius(es).

        Returns
        -------
        ndarray
            Scene length(s).
        """
        return self._world(np.asarray(r, dtype=float) * self.body_scale)

    def fit(self, system, frame=DEFAULT_FRAME, *, margin: float = 0.9):
        """Fill in any missing ``domain`` / ``range`` from ``system`` and ``frame``.

        The physical domain is taken from the system's own extent (the
        largest separation and the largest body radius after
        ``body_scale``).  The scene range is ``(0, half_height * margin)``
        so the largest extent fits within the frame.

        Parameters
        ----------
        system : System
            The system (must expose ``nodes_of`` and ``t_grid``).
        frame : tuple of float, optional
            ``(width, height)`` of the frame in scene units.
        margin : float, optional
            Fraction of the frame half-height the largest extent may occupy.

        Returns
        -------
        LengthScale
            ``self``, for chaining.
        """
        width, height = frame
        half = min(width, height) / 2.0 * margin
        if self.range is None:
            self.range = (0.0, half)
        if self.domain is None:
            lo, hi = system_extent(system, self.body_scale)
            if self.kind == "linear":
                # Lengths are measured from zero, so a linear map is
                # proportional: domain starts at 0 and the largest extent
                # lands at the top of the range.  Starting at the smallest
                # positive length instead would collapse small bodies to
                # zero size and inflate everything else.
                lo = 0.0
            self.domain = (lo, hi)
        self._rebuild()
        return self

    def __repr__(self):
        return f"LengthScale({self.kind}, domain={self.domain}, range={self.range}, body_scale={self.body_scale:g})"


def system_extent(system, body_scale: float = 1.0):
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

    Returns
    -------
    tuple of float
        ``(lo, hi)`` extent, in the system's own length units.
    """
    from .bodies import Body
    from .orbit.group import OrbitGroup

    log_map = getattr(system, "log_map", None)
    vals = []
    for g in system.nodes_of(OrbitGroup):
        sep = np.asarray(g.sep(system.t_grid), dtype=float)
        vals.append(np.asarray(log_map(sep), dtype=float) if log_map is not None else sep)
    for b in system.nodes_of(Body):
        r = np.asarray(b.props["radius"](system.t_grid), dtype=float) * body_scale
        vals.append(np.asarray(log_map(r), dtype=float) if log_map is not None else r)
    if not vals:
        return (1.0, 1.0)
    v = np.concatenate(vals)
    v = v[np.isfinite(v) & (v > 0)]
    if v.size == 0:
        return (1.0, 1.0)
    lo, hi = float(v.min()), float(v.max())
    if lo == hi:
        # Degenerate: give a small non-zero span so the transform is valid.
        hi = lo * 1.0001 if lo > 0 else 1.0
    return (lo, hi)

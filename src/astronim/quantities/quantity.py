"""Scalar time-dependent quantities (no manim dependency).

A :class:`Quantity` is a scalar function of *simulation time*.  It is
vectorised: call it with an array of times and get an array back.

Anything that varies over a simulation (mass, radius, separation,
eccentricity, effective temperature, opacity, ...) is expressed as a
``Quantity``, so the rest of the framework never needs to know where the
numbers came from.

Interpolation is delegated to :mod:`scipy.interpolate` (``PchipInterpolator``
for the monotone cubic, ``interp1d`` for the rest), so we lean on a
well-tested, common library rather than hand-rolled code.
"""

import numpy as np
from scipy import interpolate

__all__ = ["Quantity", "as_quantity"]


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _interp1d(t, v, kind):
    """Wrap scipy.interpolate.interp1d with held values outside the table.

    Parameters
    ----------
    t : array_like
        Sample times (must be increasing).
    v : array_like
        Sample values.
    kind : str
        Interpolation kind passed to ``interp1d``.

    Returns
    -------
    callable
        Interpolating function with ``fill_value=(v[0], v[-1])``.
    """
    return interpolate.interp1d(t, v, kind=kind, bounds_error=False, fill_value=(v[0], v[-1]))


def _pchip(x, y):
    """Monotone cubic Hermite interpolant (scipy), held outside [x0, x-1].

    C1-continuous and never overshoots the data, so it has no slope jumps at
    the knots (unlike linear interpolation) and no ringing (unlike a spline).

    Parameters
    ----------
    x : array_like
        Strictly increasing sample points.
    y : array_like
        Sample values.

    Returns
    -------
    callable
        Interpolating function; outside the table the end values are held.
    """
    if len(x) == 1:
        return lambda q: np.full(np.shape(q), y[0])
    p = interpolate.PchipInterpolator(x, y, extrapolate=False)
    # Close over the underlying ``_PPoly`` rather than the full
    # ``PchipInterpolator``.  scipy >= 1.18 attaches an ``_xp`` array-API
    # module to the interpolator; manim's scene-caching hasher walks the
    # closure of the returned function and, through that module, reaches
    # ``numpy.random.mtrand._rand`` whose ``beta`` method is a cyfunction
    # that ``inspect.getclosurevars`` cannot handle.  ``_PPoly`` has no
    # such attribute, so hashing works while evaluation is unchanged.
    pp = p.__dict__["_delegate_to"]

    def f(q):
        q = np.asarray(q, dtype=float)
        return np.where(q < x[0], y[0], np.where(q > x[-1], y[-1], pp(q)))

    return f


class Quantity:
    """Scalar quantity as a function of simulation time.

    Parameters
    ----------
    fn : callable
        Function mapping an array of times to an array of values.
    name : str, optional
        Short name used in diagnostics and ``repr``.
    """

    def __init__(self, fn, name: str = ""):
        self._fn = fn
        self.name = name

    def __call__(self, t):
        t = np.asarray(t, dtype=float)
        out = np.asarray(self._fn(t), dtype=float)
        return np.array(np.broadcast_to(out, t.shape))

    # -- constructors -----------------------------------------------------
    @classmethod
    def constant(cls, value, name: str = ""):
        v = float(value)
        return cls(lambda t: np.full(t.shape, v), name or f"{v:g}")

    @classmethod
    def interp(cls, t, values, kind: str = "linear", name: str = ""):
        """Interpolate tabulated values over simulation time.

        This is the primary way to build a time-varying quantity from
        simulation output.  Outside the table the end values are held.

        Parameters
        ----------
        t : array_like
            Times (any units; must be increasing).
        values : array_like
            Values at those times.
        kind : str, optional
            How to interpolate between the samples:

            * ``"linear"`` (default) — straight lines between samples.
            * ``"log"`` — linear in log-space (values must be > 0); good
              for radii and luminosities that span orders of magnitude.
            * ``"pchip"`` — monotone cubic (smooth, no overshoot); good for
              coarse tables of masses and separations, where linear
              interpolation would put corners in the orbit paths.
            * ``"logpchip"`` — pchip in log-space (values must be > 0).
            * ``"step"`` — hold the previous value.
            * ``"smooth"`` — smoothstep between samples (zero slope at every
              knot).
        name : str, optional
            Short name for diagnostics.

        Returns
        -------
        Quantity
            The interpolated quantity.

        Raises
        ------
        ValueError
            If ``t`` and ``values`` are not equal-length 1-D arrays, or if a
            log kind is used with non-positive values.
        """
        t = np.asarray(t, dtype=float)
        v = np.asarray(values, dtype=float)
        if t.ndim != 1 or t.shape != v.shape or t.size == 0:
            raise ValueError("t and values must be 1-D arrays of equal, non-zero length")
        ok = np.isfinite(t) & np.isfinite(v)
        t, v = t[ok], v[ok]
        order = np.argsort(t, kind="stable")
        t, v = t[order], v[order]

        if kind == "linear":
            fn = _interp1d(t, v, "linear")
        elif kind == "log":
            if np.any(v <= 0):
                raise ValueError("kind='log' needs strictly positive values")
            lv = np.log(v)

            def fn(x):
                return np.exp(_interp1d(t, lv, "linear")(x))
        elif kind in ("pchip", "logpchip"):
            keep = np.concatenate([[True], np.diff(t) > 0])  # pchip needs strictly increasing t
            tk, vk = t[keep], v[keep]
            if kind == "logpchip":
                if np.any(vk <= 0):
                    raise ValueError("kind='logpchip' needs strictly positive values")
                f = _pchip(tk, np.log(vk))

                def fn(x):
                    return np.exp(f(x))
            else:
                fn = _pchip(tk, vk)
        elif kind == "step":

            def fn(x):
                return v[np.clip(np.searchsorted(t, x, side="right") - 1, 0, len(t) - 1)]
        elif kind == "smooth":

            def fn(x):
                if len(t) == 1:
                    return np.full(x.shape, v[0])
                i = np.clip(np.searchsorted(t, x, side="right") - 1, 0, len(t) - 2)
                dt = t[i + 1] - t[i]
                f = np.where(dt > 0, (x - t[i]) / np.where(dt > 0, dt, 1.0), 1.0)
                return v[i] + _smoothstep(f) * (v[i + 1] - v[i])
        else:
            raise ValueError(f"unknown kind {kind!r}")
        return cls(fn, name)

    @classmethod
    def table(cls, t, values, interp: str = "linear", name: str = ""):
        """Alias for :meth:`interp` (kept for backward compatibility).

        Parameters
        ----------
        t : array_like
            Times (must be increasing).
        values : array_like
            Values at those times.
        interp : str, optional
            Interpolation kind (see :meth:`interp`).
        name : str, optional
            Short name for diagnostics.

        Returns
        -------
        Quantity
            The interpolated quantity.
        """
        return cls.interp(t, values, kind=interp, name=name)

    @classmethod
    def ramp(cls, t0, t1, v0, v1, ease: str = "smooth", name: str = ""):
        """Go from ``v0`` to ``v1`` between ``t0`` and ``t1`` (held outside).

        Parameters
        ----------
        t0, t1 : float
            Start and end times.
        v0, v1 : float
            Start and end values.
        ease : str, optional
            Interpolation kind (see :meth:`interp`).
        name : str, optional
            Short name for diagnostics.

        Returns
        -------
        Quantity
            The ramped quantity.
        """
        return cls.interp([t0, t1], [v0, v1], kind=ease, name=name)

    # -- algebra ----------------------------------------------------------
    def map(self, f):
        return Quantity(lambda t: f(self(t)), self.name)

    def __neg__(self):
        return self.map(np.negative)

    def __add__(self, o):
        o = as_quantity(o)
        return Quantity(lambda t: self(t) + o(t))

    def __radd__(self, o):
        return as_quantity(o) + self

    def __sub__(self, o):
        o = as_quantity(o)
        return Quantity(lambda t: self(t) - o(t))

    def __rsub__(self, o):
        return as_quantity(o) - self

    def __mul__(self, o):
        o = as_quantity(o)
        return Quantity(lambda t: self(t) * o(t))

    def __rmul__(self, o):
        return as_quantity(o) * self

    def __truediv__(self, o):
        o = as_quantity(o)
        return Quantity(lambda t: self(t) / o(t))

    def __rtruediv__(self, o):
        return as_quantity(o) / self

    def __pow__(self, p):
        p = as_quantity(p)
        return Quantity(lambda t: self(t) ** p(t))

    def __repr__(self):
        return f"Quantity({self.name or '...'})"


def as_quantity(x) -> Quantity:
    """Coerce ``x`` into a :class:`Quantity`.

    Parameters
    ----------
    x : Quantity, callable, tuple, or number
        A quantity, a callable ``t -> values``, a ``(t, values)`` pair of
        1-D arrays, or a constant number.

    Returns
    -------
    Quantity
        The coerced quantity.

    Raises
    ------
    TypeError
        If ``x`` is a :class:`ColorQuantity` (a scalar is expected).
    """
    if isinstance(x, Quantity):
        return x
    from .color import ColorQuantity

    if isinstance(x, ColorQuantity):
        raise TypeError("expected a scalar quantity, got a ColorQuantity")
    if callable(x):
        return Quantity(x)
    if isinstance(x, tuple) and len(x) == 2 and np.ndim(x[0]) == 1:
        return Quantity.table(x[0], x[1])
    return Quantity.constant(x)

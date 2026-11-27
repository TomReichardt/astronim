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
        # ``broadcast_to`` is a view, so it has to be copied out; but a
        # function that already returns the right shape (the common case)
        # needs no broadcast at all, and skipping it is 8x cheaper.
        if out.shape == t.shape:
            return out.copy()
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

    @classmethod
    def step(cls, t0, v0, v1, name: str = ""):
        """Jump from ``v0`` to ``v1`` at ``t0`` (held either side).

        The instantaneous-change counterpart of :meth:`ramp`: use it for
        an event that happens at a definite moment (a supernova, a
        capture, a change of regime).

        Parameters
        ----------
        t0 : float
            Time of the jump.
        v0, v1 : float
            Values before and after ``t0``.
        name : str, optional
            Short name for diagnostics.

        Returns
        -------
        Quantity
            The stepped quantity.
        """
        v0, v1 = float(v0), float(v1)

        def fn(t):
            return np.where(np.asarray(t, dtype=float) < t0, v0, v1)

        return cls(fn, name)

    def then(self, t0, value, name: str = ""):
        """Follow this quantity, then jump to ``value`` at ``t0``.

        The composable form of :meth:`step`: it lets a quantity describe
        a whole history and then end in an instantaneous change, without
        having to write the history twice::

            # A star that evolves, then collapses to a fixed radius.
            radius = Quantity.interp(knots, values, kind="pchip").then(T_BOOM, 0.08)

        Parameters
        ----------
        t0 : float
            Time of the jump.
        value : float
            Value held from ``t0`` onwards.
        name : str, optional
            Short name for diagnostics.

        Returns
        -------
        Quantity
            The composed quantity.
        """
        value = float(value)

        def fn(t):
            t = np.asarray(t, dtype=float)
            return np.where(t < t0, self(t), value)

        return Quantity(fn, name or self.name)

    @classmethod
    def window(cls, t0, t1, *, lo=0.0, hi=1.0, fade=0.0, ease="smooth", name: str = ""):
        """A gate: ``lo`` outside ``[t0, t1]`` and ``hi`` inside.

        This answers "is this happening *now*?" — a mass-transfer
        episode, a flare, a body that is only visible for part of the
        animation.  Multiply it into any other quantity to switch that
        quantity on for the episode::

            # A donor that only loses mass during the transfer episode.
            rate = Quantity.window(3.0, 7.0, fade=0.5)
            mass = donor_mass - 0.5 * rate

        Note that a window *returns to* ``lo`` afterwards, so it is the
        right shape for a **rate** or a **visibility**, not for a
        cumulative change.  For "how much has happened by now?" use
        :meth:`ramp`, which holds its end value::

            # Cumulative fraction transferred: 0 -> 1, then stays at 1.
            done = Quantity.ramp(3.0, 7.0, 0.0, 1.0)
            donor_mass = 2.0 - 0.5 * done

        Parameters
        ----------
        t0, t1 : float
            Start and end of the window (``t0 < t1``).
        lo : float, optional
            Value outside the window (default 0).
        hi : float, optional
            Value inside the window (default 1).
        fade : float, optional
            Duration of the eased transition at each edge.  ``0``
            (default) gives a hard step at ``t0`` and ``t1``.
        ease : str, optional
            ``"smooth"`` (default; zero slope at the edges) or
            ``"linear"``.
        name : str, optional
            Short name for diagnostics.

        Returns
        -------
        Quantity
            The windowed quantity.

        Raises
        ------
        ValueError
            If ``t1 <= t0``, ``fade < 0``, ``fade`` is longer than half
            the window, or ``ease`` is unknown.
        """
        t0, t1 = float(t0), float(t1)
        lo, hi, fade = float(lo), float(hi), float(fade)
        if t1 <= t0:
            raise ValueError("window needs t1 > t0")
        if fade < 0:
            raise ValueError("fade must be >= 0")
        if fade > (t1 - t0) / 2.0:
            raise ValueError("fade must be at most half the window")
        if ease not in ("smooth", "linear"):
            raise ValueError("ease must be 'smooth' or 'linear'")
        ease_fn = _smoothstep if ease == "smooth" else (lambda x: np.clip(x, 0.0, 1.0))

        def fn(t):
            t = np.asarray(t, dtype=float)
            if fade == 0.0:
                return np.where((t >= t0) & (t < t1), hi, lo)
            up = ease_fn((t - t0) / fade)
            down = ease_fn((t1 - t) / fade)
            return lo + (hi - lo) * np.clip(np.minimum(up, down), 0.0, 1.0)

        return cls(fn, name)

    def rate(self, h=None, name: str = ""):
        """Time derivative ``d/dt`` of this quantity.

        Computed by central differences, so it works for any quantity
        (tabulated, analytic, or composed) without knowing its domain.
        This is how you get a *rate* out of a state — e.g. the mass
        transfer rate from a donor's mass history::

            transfer_rate = donor.props["mass"].rate()

        The step defaults to a small fraction of ``|t|``; pass ``h`` to
        override it.  A piecewise-linear table has a piecewise-constant
        derivative, so prefer ``kind="smooth"`` or ``"pchip"`` when you
        intend to differentiate.

        Parameters
        ----------
        h : float or array_like, optional
            Step size for the central difference.
        name : str, optional
            Short name for diagnostics.

        Returns
        -------
        Quantity
            The derivative.
        """

        def fn(t):
            t = np.asarray(t, dtype=float)
            hh = h if h is not None else np.maximum(np.abs(t) * 1e-6, 1e-9)
            return (self(t + hh) - self(t - hh)) / (2.0 * hh)

        return Quantity(fn, name or f"d({self.name})/dt")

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

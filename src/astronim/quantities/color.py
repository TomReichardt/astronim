"""Colour time-dependent quantities (no manim dependency).

A :class:`ColorQuantity` returns RGB triples in ``[0, 1]`` as a
function of simulation time.  It is vectorised: call it with an array
of times and get an array of shape ``(..., 3)`` back.

This module also provides the colour helpers used across the package:
:func:`parse_color` (hex / name / RGB -> RGB array),
:func:`blackbody_rgb` (effective temperature -> approximate colour) and
:func:`blackbody_hex` (the same, as a hex string).
"""

import numpy as np
from matplotlib.colors import to_rgb as _mpl_to_rgb

from .quantity import Quantity, as_quantity

__all__ = [
    "ColorQuantity",
    "as_color_quantity",
    "parse_color",
    "blackbody_rgb",
    "blackbody_hex",
]


# Custom palette for the handful of named colours we use in examples.  These
# are deliberately softer than matplotlib's pure primaries (e.g. our "red"
# is (0.95, 0.2, 0.15), not (1, 0, 0)).  Everything else (hex strings and
# standard colour names) is delegated to matplotlib.
_NAMED = {
    "white": (1.0, 1.0, 1.0),
    "black": (0.0, 0.0, 0.0),
    "red": (0.95, 0.2, 0.15),
    "orange": (1.0, 0.6, 0.15),
    "yellow": (1.0, 0.9, 0.3),
    "green": (0.3, 0.85, 0.4),
    "blue": (0.25, 0.5, 1.0),
    "cyan": (0.3, 0.9, 0.95),
    "purple": (0.6, 0.35, 0.9),
    "grey": (0.6, 0.6, 0.6),
    "gray": (0.6, 0.6, 0.6),
    "lightgrey": (0.8, 0.8, 0.8),
}


def parse_color(c) -> np.ndarray:
    """Parse a colour specification into an RGB array in ``[0, 1]``.

    Parameters
    ----------
    c : str, tuple, list, ndarray, or object with ``to_rgb``
        A hex string, colour name, ``(r, g, b)`` triple in 0-1 (or 0-255),
        or an object exposing a ``to_rgb()`` method (e.g. a manim colour).

    Returns
    -------
    ndarray
        Shape ``(3,)`` RGB array with values in ``[0, 1]``.

    Raises
    ------
    ValueError
        If ``c`` is not a recognised colour specification.
    """
    if hasattr(c, "to_rgb"):  # manim ManimColor
        return np.asarray(c.to_rgb(), dtype=float)
    if isinstance(c, str):
        s = c.strip().lower()
        if s in _NAMED:
            return np.array(_NAMED[s], dtype=float)
        # Hex strings and standard colour names are handled by matplotlib.
        return np.asarray(_mpl_to_rgb(s), dtype=float)
    a = np.asarray(c, dtype=float)
    if a.shape != (3,):
        raise ValueError(f"cannot parse colour {c!r}")
    return a / 255.0 if a.max() > 1.0 else a


def blackbody_rgb(teff):
    """Approximate colour of a blackbody from its effective temperature.

    Uses the common Tanner Helland fit (valid ~1000-40000 K; clamped
    outside).  Vectorised.

    Parameters
    ----------
    teff : array_like
        Effective temperature in Kelvin.

    Returns
    -------
    ndarray
        RGB array in ``[0, 1]``; shape ``(..., 3)`` matching ``teff``.
    """
    T = np.clip(np.asarray(teff, dtype=float), 1000.0, 40000.0) / 100.0
    hi = np.maximum(T - 60.0, 1e-6)
    r = np.where(T <= 66, 255.0, 329.698727446 * np.power(hi, -0.1332047592))
    g = np.where(
        T <= 66,
        99.4708025861 * np.log(T) - 161.1195681661,
        288.1221695283 * np.power(hi, -0.0755148492),
    )
    b = np.where(
        T >= 66,
        255.0,
        np.where(T <= 19, 0.0, 138.5177312231 * np.log(np.maximum(T - 10.0, 1e-6)) - 305.0447927307),
    )
    return np.clip(np.stack([r, g, b], axis=-1), 0.0, 255.0) / 255.0


def blackbody_hex(temperature: float) -> str:
    """Return an approximate hex colour for a given temperature (Kelvin).

    The hex-string form of :func:`blackbody_rgb`, for when a string is
    more convenient than an RGB triple.

    Parameters
    ----------
    temperature : float
        Stellar effective temperature in Kelvin.

    Returns
    -------
    str
        A hex colour string (e.g. ``"#9999FF"``).
    """
    r, g, b = blackbody_rgb(temperature)
    return f"#{int(round(r * 255)):02X}{int(round(g * 255)):02X}{int(round(b * 255)):02X}"


class ColorQuantity:
    """RGB colour as a function of simulation time.

    Parameters
    ----------
    fn : callable
        Function mapping an array of times to an array of shape ``(..., 3)``
        RGB values in ``[0, 1]``.
    """

    def __init__(self, fn):
        self._fn = fn

    def __call__(self, t):
        t = np.asarray(t, dtype=float)
        rgb = np.asarray(self._fn(t), dtype=float)
        return np.clip(np.broadcast_to(rgb, t.shape + (3,)), 0.0, 1.0)

    @classmethod
    def constant(cls, color):
        rgb = parse_color(color)
        return cls(lambda t: np.broadcast_to(rgb, t.shape + (3,)))

    @classmethod
    def keyframes(cls, pairs, ease: str = "linear"):
        """Build a colour quantity from keyframes, interpolated per RGB channel.

        Parameters
        ----------
        pairs : list of (float, colour)
            ``(time, colour)`` keyframes; colours are parsed with
            :func:`parse_color`.
        ease : str, optional
            Interpolation kind per channel (see :meth:`Quantity.interp`).

        Returns
        -------
        ColorQuantity
            The interpolated colour quantity.
        """
        pairs = sorted(pairs, key=lambda p: p[0])
        t = np.array([p[0] for p in pairs], dtype=float)
        C = np.array([parse_color(p[1]) for p in pairs])
        chans = [Quantity.table(t, C[:, i], interp=ease) for i in range(3)]
        return cls(lambda x: np.stack([c(x) for c in chans], axis=-1))

    @classmethod
    def step(cls, t0, c0, c1):
        """Jump from colour ``c0`` to colour ``c1`` at ``t0`` (held either side).

        The colour counterpart of :meth:`Quantity.step`: use it for an
        event that changes a body's appearance at a definite moment (a
        star collapsing to a neutron star, a body being captured).

        Parameters
        ----------
        t0 : float
            Time of the jump.
        c0, c1 : colour
            Colours before and after ``t0``, parsed with
            :func:`parse_color`.

        Returns
        -------
        ColorQuantity
            The stepped colour quantity.
        """
        rgb0, rgb1 = parse_color(c0), parse_color(c1)

        def fn(t):
            before = (np.asarray(t, dtype=float) < t0)[..., None]
            return np.where(before, rgb0, rgb1)

        return cls(fn)

    def then(self, t0, color):
        """Follow this colour, then jump to ``color`` at ``t0``.

        The colour counterpart of :meth:`Quantity.then`: it lets a
        colour describe a whole history and then end in an instantaneous
        change, without having to write the history twice::

            # A star that cools as it swells, then becomes a hot remnant.
            color = ColorQuantity.blackbody(teff).then(T_BOOM, "#cfe4ff")

        Parameters
        ----------
        t0 : float
            Time of the jump.
        color : colour
            Colour held from ``t0`` onwards, parsed with
            :func:`parse_color`.

        Returns
        -------
        ColorQuantity
            The composed colour quantity.
        """
        rgb = parse_color(color)

        def fn(t):
            before = (np.asarray(t, dtype=float) < t0)[..., None]
            return np.where(before, self(t), rgb)

        return ColorQuantity(fn)

    @classmethod
    def from_scalar(cls, quantity, mapper):
        """Derive a colour from a scalar quantity via a mapper.

        Parameters
        ----------
        quantity : Quantity or coercible
            The scalar quantity to map.
        mapper : callable
            ``mapper(values) -> (..., 3)`` RGB array.

        Returns
        -------
        ColorQuantity
            The derived colour quantity.
        """
        q = as_quantity(quantity)
        return cls(lambda t: mapper(q(t)))

    @classmethod
    def blackbody(cls, teff):
        """Colour from an effective-temperature quantity (K).

        Parameters
        ----------
        teff : Quantity or coercible
            Effective temperature in Kelvin.

        Returns
        -------
        ColorQuantity
            The blackbody colour quantity.
        """
        return cls.from_scalar(teff, blackbody_rgb)


def as_color_quantity(x) -> ColorQuantity:
    """Coerce ``x`` into a :class:`ColorQuantity`.

    Parameters
    ----------
    x : ColorQuantity, colour, list of keyframes, or callable
        A colour quantity, a colour (see :func:`parse_color`), a list of
        ``(t, colour)`` keyframes, or a callable ``t -> rgb``.

    Returns
    -------
    ColorQuantity
        The coerced colour quantity.

    Raises
    ------
    TypeError
        If ``x`` is a scalar :class:`Quantity` (a colour is expected).
    """
    if isinstance(x, ColorQuantity):
        return x
    if isinstance(x, Quantity):
        raise TypeError("expected a colour, got a scalar Quantity (use ColorQuantity.blackbody/from_scalar)")
    if isinstance(x, (list, tuple)) and len(x) > 0 and all(isinstance(p, (list, tuple)) and len(p) == 2 for p in x):
        return ColorQuantity.keyframes(x)
    if callable(x) and not hasattr(x, "to_rgb"):
        return ColorQuantity(x)
    return ColorQuantity.constant(x)

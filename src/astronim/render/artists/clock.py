"""Readout of simulation time."""

from manim import UL, Text

from ..base import Artist

__all__ = ["ClockArtist"]


class ClockArtist(Artist):
    """Readout of simulation time.

    Parameters
    ----------
    fmt : callable, optional
        Maps simulation time -> string.  Overrides ``unit``.
    unit : str, optional
        Time unit to display in: ``"yr"`` (default), ``"kyr"``, ``"Myr"``
        or ``"Gyr"``.  The time is divided by the matching factor, so
        ``ClockArtist(unit="kyr")`` prints ``t = 250 kyr`` for ``t=2.5e5``.
    decimals : int, optional
        Decimal places (default 0 for ``yr``/``kyr``, 2 for ``Myr``/``Gyr``).
    font_size : float, optional
        Font size.
    corner : manim direction, optional
        Screen corner for the readout.
    name : str, optional
        Artist name, used by ``node.artist(...)``.  Defaults to
        ``"clock"``.

    Examples
    --------
    >>> ClockArtist(unit="kyr")  # doctest: +SKIP
    >>> ClockArtist(unit="Myr", decimals=1)  # doctest: +SKIP
    """

    #: Unit name -> (divisor, default decimals).
    UNITS = {
        "yr": (1.0, 0),
        "kyr": (1e3, 0),
        "Myr": (1e6, 2),
        "Gyr": (1e9, 2),
    }

    def __init__(self, fmt=None, *, unit="yr", decimals=None, font_size=24, corner=UL, name="clock"):
        super().__init__(name=name)
        if fmt is None:
            if unit not in self.UNITS:
                raise ValueError(f"unit must be one of {sorted(self.UNITS)}, got {unit!r}")
            divisor, default_decimals = self.UNITS[unit]
            places = default_decimals if decimals is None else int(decimals)
            fmt = lambda t: f"t = {t / divisor:.{places}f} {unit}"  # noqa: E731
        self.fmt = fmt
        self.font_size, self.corner = font_size, corner
        self._last = None
        # Screen furniture: pinned to the corner, not to the world.
        self.hud = True
        self.text = Text(self.fmt(0.0), font_size=font_size).to_corner(corner)
        self.add(self.text)

    def update_from_frame(self, frame):
        label = self.fmt(frame.now)
        if label != self._last:
            self._last = label
            self.text.become(Text(label, font_size=self.font_size).to_corner(self.corner))

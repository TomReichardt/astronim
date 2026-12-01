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
        Artist name, used by ``view.find(...)``.  Defaults to
        ``"clock"``.

    Examples
    --------
    >>> ClockArtist(unit="kyr")  # doctest: +SKIP
    >>> ClockArtist(unit="Myr", decimals=1)  # doctest: +SKIP
    """

    #: Screen furniture: pinned to the corner, not to the world.
    space = "hud"
    dynamic = ("font_size", "corner")
    fmt = None
    unit = "yr"
    decimals = None
    font_size = 24
    corner = UL

    #: Unit name -> (divisor, default decimals).
    UNITS = {
        "yr": (1.0, 0),
        "kyr": (1e3, 0),
        "Myr": (1e6, 2),
        "Gyr": (1e9, 2),
    }

    def __init__(self, subject=None, *, name="clock", **style):
        super().__init__(subject, name=name, **style)
        if self.fmt is None:
            if self.unit not in self.UNITS:
                raise ValueError(f"unit must be one of {sorted(self.UNITS)}, got {self.unit!r}")
            divisor, default_decimals = self.UNITS[self.unit]
            places = default_decimals if self.decimals is None else int(self.decimals)
            self.fmt = lambda t: f"t = {t / divisor:.{places}f} {self.unit}"  # noqa: E731
        self._last = None
        self.text = Text(self.fmt(0.0), font_size=self.font_size).to_corner(self.corner)
        self.add(self.text)

    def update_from_frame(self, frame):
        label = self.fmt(frame.now)
        if label != self._last:
            self._last = label
            self.text.become(Text(label, font_size=self.font_size).to_corner(self.corner))

"""Readout of simulation time."""

from manim import UL, Text

from ..base import Artist

__all__ = ["ClockArtist"]


class ClockArtist(Artist):
    """Readout of simulation time.

    Parameters
    ----------
    fmt : callable, optional
        Maps simulation time -> string (default ``"t = {t:.4g}"``).
    font_size : float, optional
        Font size.
    corner : manim direction, optional
        Screen corner for the readout.
    """

    def __init__(self, fmt=None, *, font_size=24, corner=UL):
        super().__init__()
        self.fmt = fmt or (lambda t: f"t = {t:.4g}")
        self.font_size, self.corner = font_size, corner
        self._last = None
        self.text = Text(self.fmt(0.0), font_size=font_size).to_corner(corner)
        self.mob.add(self.text)

    def update(self, frame):
        label = self.fmt(float(frame.t))
        if label != self._last:
            self._last = label
            self.text.become(Text(label, font_size=self.font_size).to_corner(self.corner))

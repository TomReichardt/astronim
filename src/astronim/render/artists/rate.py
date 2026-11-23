"""A live readout of a rate, floating above a body.

:class:`RateArtist` is the pattern for any event-driven overlay: read
the frame, decide whether the event is happening, and set the mobject's
opacity accordingly.  It hides itself when the rate is negligible, so
the annotation only appears while something is actually happening.
"""

import numpy as np
from manim import Text

from ...quantities import parse_color
from ..base import Artist, to_manim_color

__all__ = ["RateArtist"]


class RateArtist(Artist):
    """Annotate a rate above a body, hiding when it is negligible.

    Parameters
    ----------
    body : Node
        The node to float the label above.
    rate : callable
        ``t -> float`` giving the rate.  Its magnitude is displayed.
    scale : float, optional
        Factor applied to the rate before display (default ``1e6``, so a
        rate in Msun/yr reads as ``x10^-6``).
    unit : str, optional
        Unit suffix (default ``"M☉/yr"``).
    symbol : str, optional
        Symbol shown before the value (default ``"Ṁ"``).
    font_size : int, optional
        Font size.
    gap : float, optional
        Distance above the body's surface, in scene units.
    color : str or tuple, optional
        Text colour.
    threshold : float, optional
        Rates below this magnitude hide the label.
    """

    def __init__(
        self,
        body,
        rate,
        *,
        scale=1e6,
        unit="M☉/yr",
        symbol="Ṁ",
        font_size=22,
        gap=0.45,
        color="#ffd27a",
        threshold=1e-9,
    ):
        super().__init__()
        self.body, self.rate = body, rate
        self.scale, self.unit, self.symbol = float(scale), unit, symbol
        self.gap, self.threshold = float(gap), float(threshold)
        self.font_size = int(font_size)
        self.color = to_manim_color(parse_color(color))
        self.text = Text("", font_size=self.font_size, color=self.color)
        self.mob.add(self.text)
        self._last = None

    def update(self, frame):
        """Redraw the label for ``frame``.

        Parameters
        ----------
        frame : Frame
            The evaluated frame.
        """
        t = float(np.asarray(frame.t).reshape(-1)[0])
        value = float(self.rate(t))
        if abs(value) < self.threshold:
            self.text.set_opacity(0.0)
            return
        label = f"{self.symbol} = {abs(value) * self.scale:.1f} {self.unit}"
        if label != self._last:
            self._last = label
            self.text.become(Text(label, font_size=self.font_size, color=self.color))
        p = frame.pos[self.body]
        r = max(float(frame.radius[self.body]), 0.03)
        self.text.move_to([float(p[0]), float(p[1]) + r + self.gap, 0.0])
        self.text.set_opacity(1.0 if bool(frame.active[self.body]) else 0.0)

"""A live readout of a rate, floating above a body.

:class:`RateArtist` is the pattern for any event-driven overlay: read
the frame, decide whether the event is happening, and set the mobject's
opacity accordingly.  It hides itself when the rate is negligible, so
the annotation only appears while something is actually happening.
"""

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
    stroke_color : str or tuple, optional
        Text colour.
    threshold : float, optional
        Rates below this magnitude hide the label.
    name : str, optional
        Artist name, used by ``view.find(...)``.  Defaults to
        ``"rate"``.
    """

    #: Text must stay readable from any angle.
    space = "billboard"
    dynamic = ("scale", "unit", "symbol", "font_size", "gap", "stroke_color", "threshold")
    scale = 1e6
    unit = "M☉/yr"
    symbol = "Ṁ"
    font_size = 22
    gap = 0.45
    stroke_color = "#ffd27a"
    threshold = 1e-9

    def __init__(self, subject, rate, *, name="rate", **style):
        super().__init__(subject, name=name, **style)
        self.rate = rate
        self.font_size = int(self.font_size)
        self.stroke_color = to_manim_color(parse_color(self.stroke_color))
        self.text = Text("", font_size=self.font_size, color=self.stroke_color)
        self.add(self.text)
        self._last = None

    def update_from_frame(self, frame):
        """Redraw the label for ``frame``.

        Parameters
        ----------
        frame : Frame
            The evaluated frame.
        """
        value = float(self.rate(frame.now))
        style = self.now(frame)
        if abs(value) < style["threshold"]:
            self.text.set_opacity(0.0)
            return
        label = f"{style['symbol']} = {abs(value) * style['scale']:.1f} {style['unit']}"
        if label != self._last:
            self._last = label
            self.text.become(Text(label, font_size=style["font_size"], color=style["stroke_color"]))
        st = frame.get_node_state(self.subject)
        p = st.pos
        r = max(float(st.radius), 0.03)
        self.text.move_to([float(p[0]), float(p[1]) + r + style["gap"], 0.0])
        self.text.set_opacity(1.0 if bool(st.active) else 0.0)

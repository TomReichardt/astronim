"""Text label that follows a body."""

from manim import UP, Text

from ...quantities import parse_color
from ..base import Artist, drawn_radius, to_manim_color, vec3

__all__ = ["LabelArtist"]


class LabelArtist(Artist):
    """Text label that follows a body (hidden while the body is inactive).

    Parameters
    ----------
    body : Body
        The body to label.
    text : str, optional
        Label text (defaults to the body's name).
    font_size : float, optional
        Font size.
    gap : float, optional
        Gap between the body and the label.
    stroke_color : str or tuple, optional
        Text colour.
    name : str, optional
        Artist name, used by ``view.find(...)``.  Defaults to ``"label"``.
    """

    #: Text must stay readable from any angle.
    space = "billboard"
    dynamic = ("font_size", "gap", "stroke_color")
    font_size = 20
    gap = 0.12
    stroke_color = "white"

    def __init__(self, subject, text=None, *, name="label", **style):
        super().__init__(subject, name=name, **style)
        self.text = Text(
            text or subject.name,
            font_size=self.font_size,
            color=to_manim_color(parse_color(self.stroke_color)),
        )
        self.add(self.text)

    def update_from_frame(self, frame):
        st = frame.get_node_state(self.subject)
        style = self.now(frame)
        p = vec3(st.pos)
        r = drawn_radius(float(st.radius), 0.03)
        gap = float(style["gap"])
        size = style["font_size"]
        if size != self.text.font_size:
            self.text.font_size = size
        self.text.set_color(to_manim_color(parse_color(style["stroke_color"])))
        self.text.move_to(p + UP * (r + gap + self.text.height / 2))
        self.text.set_opacity(1.0 if bool(st.active) else 0.0)

"""Text label that follows a body."""

from manim import UP, Text

from ...quantities import parse_color
from ..base import Artist, _vec3, resolve, to_manim_color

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
        Artist name, used by ``node.artist(...)``.  Defaults to
        ``"label"``.
    """

    def __init__(self, body, text=None, *, font_size=20, gap=0.12, color="white", name="label"):
        super().__init__(name=name)
        self.body, self.gap = body, gap
        self.font_size = font_size
        self.stroke_color = color
        # Text must stay readable from any angle.
        self.billboard = True
        self.text = Text(text or body.name, font_size=font_size, color=to_manim_color(parse_color(color)))
        self.add(self.text)

    def update_from_frame(self, frame):
        st = frame[self.body]
        p = _vec3(st.pos)
        r = max(float(st.radius), 0.03)
        gap = float(resolve(self.gap, frame))
        size = resolve(self.font_size, frame)
        if size != self.text.font_size:
            self.text.font_size = size
        self.text.set_color(to_manim_color(parse_color(resolve(self.stroke_color, frame))))
        self.text.move_to(p + UP * (r + gap + self.text.height / 2))
        self.text.set_opacity(1.0 if bool(st.active) else 0.0)

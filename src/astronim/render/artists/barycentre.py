"""A small marker at a group's barycentre."""

from manim import Circle

from ...quantities import parse_color
from ..base import Artist, resolve, to_manim_color

__all__ = ["BarycentreArtist"]


class BarycentreArtist(Artist):
    """A small marker at a group's barycentre.

    Parameters
    ----------
    group : str or Group
        The group to mark.
    radius : float, optional
        Marker radius in scene units.
    stroke_color : str or tuple, optional
        Marker colour.
    opacity : float, optional
        Marker opacity.
    name : str, optional
        Artist name, used by ``node.artist(...)``.  Defaults to
        ``"barycentre"``.
    """

    def __init__(self, group, *, radius=0.03, color="white", opacity=0.6, name="barycentre"):
        super().__init__(name=name)
        self.group = group
        self.stroke_color, self.opacity = color, opacity
        self.dot = Circle(radius=1.0, stroke_width=0, fill_opacity=1.0)
        self.radius = radius
        # A marker, not a physical object: it should stay circular.
        self.billboard = True
        self.add(self.dot)

    def update_from_frame(self, frame):
        st = frame[self.group]
        radius = float(resolve(self.radius, frame))
        col = to_manim_color(parse_color(resolve(self.stroke_color, frame)))
        self.dot.scale_to_fit_width(2.0 * radius).move_to(st.pos)
        self.dot.set_fill(col, opacity=resolve(self.opacity, frame) if bool(st.active) else 0.0)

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
        Artist name, used by ``view.artist(...)``.  Defaults to
        ``"barycentre"``.
    """

    #: A marker, not a physical object: it should stay circular.
    space = "billboard"
    radius = 0.03
    stroke_color = "white"
    opacity = 0.6

    def __init__(self, group, *, name="barycentre", **style):
        super().__init__(name=name, **style)
        self.group = group
        self.dot = Circle(radius=1.0, stroke_width=0, fill_opacity=1.0)
        self.add(self.dot)

    def update_from_frame(self, frame):
        st = frame.get_node_state(self.group)
        radius = float(resolve(self.radius, frame))
        col = to_manim_color(parse_color(resolve(self.stroke_color, frame)))
        self.dot.scale_to_fit_width(2.0 * radius).move_to(st.pos)
        self.dot.set_fill(col, opacity=resolve(self.opacity, frame) if bool(st.active) else 0.0)

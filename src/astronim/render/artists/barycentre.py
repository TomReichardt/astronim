"""A small marker at a group's barycentre."""

from manim import Circle

from ...quantities import parse_color
from ..base import Artist, to_manim_color, within

__all__ = ["BarycentreArtist"]


class BarycentreArtist(Artist):
    """A small marker at a group's barycentre.

    Parameters
    ----------
    group : str or Group
        The group to mark.
    placement : Placement
        The group's placement.  Unused, but every placement-keyed factory is
        called with it.
    radius : float, optional
        Marker radius in scene units.
    stroke_color : str or tuple, optional
        Marker colour.
    opacity : float, optional
        Marker opacity.
    name : str, optional
        Artist name, used by ``view.find(...)``.  Defaults to ``"barycentre"``.
    """

    #: A marker, not a physical object: it should stay circular.
    space = "billboard"
    dynamic = ("radius", "stroke_color", "opacity")
    radius = 0.03
    stroke_color = "white"
    opacity = 0.6

    def __init__(self, subject, placement=None, *, name="barycentre", **style):
        super().__init__(subject, name=name, **style)
        self.placement = placement
        # The marker belongs to the orbit, so it stops drawing when the orbit does.
        if placement is not None:
            self.visible = within(placement.window)
        self.dot = Circle(radius=1.0, stroke_width=0, fill_opacity=1.0)
        self.add(self.dot)

    def update_from_frame(self, frame):
        st = frame.get_node_state(self.subject)
        style = self.now(frame)
        radius = float(style["radius"])
        col = to_manim_color(parse_color(style["stroke_color"]))
        self.dot.scale_to_fit_width(2.0 * radius).move_to(st.pos)
        self.dot.set_fill(col, opacity=style["opacity"] if bool(st.active) else 0.0)

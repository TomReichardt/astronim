"""A small marker at a group's barycentre."""

from manim import Circle

from ...quantities import parse_color
from ..base import Artist, _vec3, resolve, to_manim_color

__all__ = ["BarycentreArtist"]


class BarycentreArtist(Artist):
    """A small marker at a group's barycentre.

    Parameters
    ----------
    group : str or Group
        The group to mark.
    radius : float, optional
        Marker radius in scene units.
    color : str or tuple, optional
        Marker colour.
    opacity : float, optional
        Marker opacity.
    """

    role = "barycentre"

    def __init__(self, group, *, radius=0.03, color="white", opacity=0.6):
        super().__init__()
        self.group = group
        self.color, self.opacity = color, opacity
        self.dot = Circle(radius=1.0, stroke_width=0, fill_opacity=1.0)
        self._unit = self.dot.points.copy()
        self.radius = radius
        self.mob.add(self.dot)

    def update(self, frame):
        g = frame.system.resolve(self.group)
        on = bool(frame.active[g])
        radius = float(resolve(self.radius, frame))
        col = to_manim_color(parse_color(resolve(self.color, frame)))
        self.dot.set_points(self._unit * radius + _vec3(frame.pos[g]))
        self.dot.set_fill(col, opacity=resolve(self.opacity, frame) if on else 0.0)

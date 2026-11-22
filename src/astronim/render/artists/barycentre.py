"""A small marker at a group's barycentre."""

from manim import Circle

from ...quantities import parse_color
from ..base import Artist, _vec3, to_manim_color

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

    def __init__(self, group, *, radius=0.03, color="white", opacity=0.6):
        super().__init__()
        self.group = group
        self.col, self.opacity = to_manim_color(parse_color(color)), opacity
        self.dot = Circle(radius=1.0, stroke_width=0, fill_opacity=1.0)
        self._unit = self.dot.points.copy() * radius
        self.mob.add(self.dot)

    def update(self, frame):
        g = frame.system.resolve(self.group)
        on = bool(frame.active[g])
        self.dot.set_points(self._unit + _vec3(frame.pos[g]))
        self.dot.set_fill(self.col, opacity=self.opacity if on else 0.0)

"""A continuous ring (annulus) around a parent body."""

from manim import Annulus

from ...quantities import parse_color
from ..base import Artist, _vec3, to_manim_color

__all__ = ["RingArtist"]


class RingArtist(Artist):
    """A continuous ring (annulus) around a parent body.

    Draws the ring bands of a :class:`~astronim.orbit.group.RingGroup`
    as filled annuli centred on the parent body.  The ring is a visual
    feature, not a set of discrete bodies, so it rides along with the
    parent rather than being a set of orbiting dots.

    Parameters
    ----------
    group : str or RingGroup
        The ring group to draw.
    """

    def __init__(self, group):
        super().__init__()
        self.group = group
        self._built = False

    def _build(self, frame):
        g = frame.system.resolve(self.group)
        for band in g.bands:
            inner = float(frame.system.sep_map(band["inner"]))
            outer = float(frame.system.sep_map(band["outer"]))
            ann = Annulus(
                inner_radius=inner,
                outer_radius=outer,
                fill_opacity=1.0,
                stroke_width=0,
            )
            self.mob.add(ann)
        self._built = True

    def update(self, frame):
        g = frame.system.resolve(self.group)
        on = bool(frame.active[g])
        if not self._built:
            self._build(frame)
        centre = _vec3(frame.pos[g])
        for ann, band in zip(self.mob, g.bands, strict=False):
            ann.move_to(centre)
            ann.set_fill(
                to_manim_color(parse_color(band.get("color", "grey"))),
                opacity=band.get("opacity", 0.6) if on else 0.0,
            )

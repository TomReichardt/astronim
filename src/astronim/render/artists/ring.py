"""A single ring (annulus) around a parent body."""

from manim import Annulus

from ...quantities import parse_color
from ..base import Artist, _vec3, resolve, to_manim_color

__all__ = ["RingArtist"]


class RingArtist(Artist):
    """A single ring (annulus) around a parent body.

    Draws a :class:`~astronim.bodies.Ring` as a filled annulus centred
    on the ring's position (which a
    :class:`~astronim.orbit.group.ConcentricGroup` places at the
    central body's barycentre).  The ring is a visual feature, not a
    set of discrete bodies, so it rides along with the parent rather
    than being a set of orbiting dots.

    ``glow`` adds a soft halo: a larger, semi-transparent annulus
    behind the ring.  Manim has no native glow effect, so this is done
    the same way as :class:`~astronim.render.SphereArtist` — by drawing
    a second, larger annulus at low opacity.

    Parameters
    ----------
    ring : str or Ring
        The ring node to draw.
    glow : float, optional
        Relative size of a soft halo (0 = none).
    name : str, optional
        Artist name, used by ``node.artist(...)``.  Defaults to
        ``"ring"``.
    """

    def __init__(self, ring, *, glow=0.0, name="ring"):
        super().__init__(name=name)
        self.ring = ring
        self.glow = float(glow)
        self._built = False
        self.halo = Annulus(inner_radius=1.0, outer_radius=1.0, fill_opacity=0.0, stroke_width=0)
        self.add(self.halo)

    def _build(self, frame):
        r = frame.system.resolve(self.ring)
        inner, outer = self._radii(frame, r)
        self.ann = Annulus(
            inner_radius=inner,
            outer_radius=outer,
            fill_opacity=1.0,
            stroke_width=0,
        )
        self.add(self.ann)
        self._built = True

    @staticmethod
    def _radii(frame, r):
        """Scene-unit ``(inner, outer)`` radii of the ring."""
        inner = float(r.inner(0.0))
        outer = float(r.outer(0.0))
        if frame.zoom is not None:
            inner *= frame.zoom
            outer *= frame.zoom
        return inner, outer

    def update_from_frame(self, frame):
        r = frame.system.resolve(self.ring)
        st = frame[r]
        if not self._built:
            self._build(frame)
        centre = _vec3(st.pos)
        col = to_manim_color(parse_color(r.color))
        self.ann.move_to(centre)
        self.ann.set_fill(col, opacity=r.opacity if bool(st.active) else 0.0)
        glow = float(resolve(self.glow, frame))
        if glow > 0:
            inner, outer = self._radii(frame, r)
            width = outer - inner
            self.halo.set_points(
                Annulus(
                    inner_radius=inner - glow * width,
                    outer_radius=outer + glow * width,
                    fill_opacity=0.0,
                    stroke_width=0,
                ).points
            )
            self.halo.move_to(centre)
            self.halo.set_fill(col, opacity=0.22 * r.opacity if bool(st.active) else 0.0)
        else:
            self.halo.set_fill(opacity=0.0)

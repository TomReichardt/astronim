"""A single ring (annulus) around a parent body."""

from manim import Annulus

from ...quantities import parse_color
from ..base import Artist, to_manim_color, vec3

__all__ = ["RingArtist"]


class RingArtist(Artist):
    """A single ring (annulus) around a parent body.

    Draws a :class:`~astronim.bodies.Ring` as a filled annulus centred
    on the ring's position (which a
    :class:`~astronim.nodes.concentric.ConcentricGroup` places at the
    central body's barycentre).  The ring is a visual feature, not a
    set of discrete bodies, so it rides along with the parent rather
    than being a set of orbiting dots.

    The annulus is built flat in the system's equatorial plane, so a
    tilted camera draws it as an ellipse rather than a circle -- the
    ring really does lie in that plane, and the camera does the
    foreshortening.

    ``glow`` adds a soft halo: a larger, semi-transparent annulus
    behind the ring.  Manim has no native glow effect, so this is done
    the same way as :class:`~astronim.render.SphereArtist` -- by drawing
    a second, larger annulus at low opacity.

    Parameters
    ----------
    ring : str or Ring
        The ring node to draw.
    glow : float, optional
        Relative size of a soft halo (0 = none).
    name : str, optional
        Artist name, used by ``view.find(...)``.  Defaults to
        ``"ring"``.
    """

    glow = 0.0
    dynamic = ("glow",)

    def __init__(self, subject, *, name="ring", **style):
        super().__init__(subject, name=name, **style)
        self._built = False
        self.halo = Annulus(inner_radius=1.0, outer_radius=1.0, fill_opacity=0.0, stroke_width=0)
        self.add(self.halo)

    def _build(self, frame):
        r = frame.system.resolve(self.subject)
        inner, outer = self._radii(r, frame.scale)
        self.ann = Annulus(
            inner_radius=inner,
            outer_radius=outer,
            fill_opacity=1.0,
            stroke_width=0,
        )
        self.add(self.ann)
        self._built = True

    @staticmethod
    def _radii(r, scale):
        """``(inner, outer)`` radii of the ring, in scene units."""
        return float(r.inner(0.0)) * scale, float(r.outer(0.0)) * scale

    @staticmethod
    def _shape(inner, outer):
        """A flat annulus in scene units, centred on the origin.

        The ring lies in the system's equatorial plane, so it is built
        flat and left for the camera to foreshorten: a tilted camera
        draws it as an ellipse, a top-down one as a circle.

        Parameters
        ----------
        inner, outer : float
            Radii in scene units.

        Returns
        -------
        ndarray
            Shape ``(n, 3)`` points, centred on the origin.
        """
        return Annulus(inner_radius=inner, outer_radius=outer, fill_opacity=1.0, stroke_width=0).points

    def update_from_frame(self, frame):
        r = frame.system.resolve(self.subject)
        st = frame.get_node_state(r)
        style = self.now(frame)
        if not self._built:
            self._build(frame)
        centre = vec3(st.pos)
        col = to_manim_color(parse_color(r.color))
        inner, outer = self._radii(r, frame.scale)
        self.ann.set_points(self._shape(inner, outer))
        self.ann.move_to(centre)
        self.ann.set_fill(col, opacity=r.opacity if bool(st.active) else 0.0)
        glow = float(style["glow"])
        if glow > 0:
            width = outer - inner
            self.halo.set_points(
                self._shape(inner - glow * width, outer + glow * width),
            )
            self.halo.move_to(centre)
            self.halo.set_fill(col, opacity=0.22 * r.opacity if bool(st.active) else 0.0)
        else:
            self.halo.set_fill(opacity=0.0)

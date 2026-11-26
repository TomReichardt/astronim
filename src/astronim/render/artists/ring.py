"""A single ring (annulus) around a parent body."""

from manim import Annulus

from ...quantities import parse_color
from ..base import Artist, _vec3, resolve, to_manim_color
from ..projection import screen_matrix

__all__ = ["RingArtist"]


class RingArtist(Artist):
    """A single ring (annulus) around a parent body.

    Draws a :class:`~astronim.bodies.Ring` as a filled annulus centred
    on the ring's position (which a
    :class:`~astronim.orbit.group.ConcentricGroup` places at the
    central body's barycentre).  The ring is a visual feature, not a
    set of discrete bodies, so it rides along with the parent rather
    than being a set of orbiting dots.

    The annulus is built flat in the system's own units and then mapped
    through the projection, so a tilted camera draws it as an ellipse
    rather than a circle -- the ring really does lie in the system's
    equatorial plane.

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
        inner, outer = self._radii(r)
        self.ann = Annulus(
            inner_radius=inner,
            outer_radius=outer,
            fill_opacity=1.0,
            stroke_width=0,
        )
        self.add(self.ann)
        self._built = True

    @staticmethod
    def _radii(r):
        """``(inner, outer)`` radii of the ring, in the system's units."""
        return float(r.inner(0.0)), float(r.outer(0.0))

    @staticmethod
    def _shape(inner, outer, frame):
        """A flat annulus in the system's units, mapped to the screen.

        The projection is affine, so mapping the control points of a
        flat annulus gives exactly the curve you would get by projecting
        every point of it -- which is an ellipse under a tilted camera.

        Parameters
        ----------
        inner, outer : float
            Radii in the system's own units.
        frame : Frame
            The evaluated frame, supplying the projection.

        Returns
        -------
        ndarray
            Shape ``(n, 3)`` screen points, centred on the origin.
        """
        flat = Annulus(inner_radius=inner, outer_radius=outer, fill_opacity=1.0, stroke_width=0)
        zoom = 1.0 if frame.zoom is None else frame.zoom
        return flat.points @ screen_matrix(frame.rot, zoom).T

    def update_from_frame(self, frame):
        r = frame.system.resolve(self.ring)
        st = frame[r]
        if not self._built:
            self._build(frame)
        centre = _vec3(st.pos)
        col = to_manim_color(parse_color(r.color))
        inner, outer = self._radii(r)
        self.ann.set_points(self._shape(inner, outer, frame))
        self.ann.move_to(centre)
        self.ann.set_fill(col, opacity=r.opacity if bool(st.active) else 0.0)
        glow = float(resolve(self.glow, frame))
        if glow > 0:
            width = outer - inner
            self.halo.set_points(
                self._shape(inner - glow * width, outer + glow * width, frame),
            )
            self.halo.move_to(centre)
            self.halo.set_fill(col, opacity=0.22 * r.opacity if bool(st.active) else 0.0)
        else:
            self.halo.set_fill(opacity=0.0)

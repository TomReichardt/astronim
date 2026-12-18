"""A star drawn as a flat shape facing the viewer, with a soft halo."""

import numpy as np
from manim import VMobject

from ..base import Artist, drawn_radius, flat3, to_manim_color, vec3
from ..shapes import ANCHORS, bezier_points

__all__ = ["StarArtist", "disc"]

#: Relative sizes and opacities of the halo copies, outermost first.  The sum is
#: about the opacity of the old single halo, spread over a soft edge.
_GLOW = ((1.20, 0.035), (1.13, 0.05), (1.07, 0.07), (1.03, 0.09))


def disc(frame, right, up, radius):
    """The default shape: a circle of ``radius``, as ``(M, 2)`` offsets."""
    return radius * unit_circle(ANCHORS)


class StarArtist(Artist):
    """A star as a flat shape facing the viewer, with a soft halo.

    Parameters
    ----------
    subject : Body
        The star to draw.
    shape : callable, optional
        ``(frame, right, up, radius) -> (M, 2)`` offsets from the star's centre,
        or ``None`` for nothing.  Defaults to :func:`disc`; pass
        :func:`astronim.render.artists.roche.roche_shape` for a Roche lobe.
    """

    space = "billboard"
    dynamic = ("radius_scale", "glow")
    fill_key = "color"
    opacity_key = "opacity"
    radius_scale = 1.0
    min_radius = 0.03
    glow = 0.2

    def __init__(self, subject, *, shape=disc, name="sphere", z_index=None, **style):
        super().__init__(subject, name=name, **style)
        self.shape = shape
        self.anchor = np.zeros(3)
        # The halo copies and the body are built once and only their points
        # change, so a per-frame update allocates no mobjects.
        self.polys = [VMobject(stroke_width=0) for _ in (*_GLOW, None)]
        self.add(*self.polys)
        if z_index is not None:
            self.set_z_index(z_index)

    @property
    def body_poly(self):
        """The opaque polygon, last in :attr:`polys`."""
        return self.polys[-1]

    @property
    def glow_polys(self):
        """The halo copies, outermost first."""
        return self.polys[:-1]

    def update_from_frame(self, frame):
        st, style = frame.get_node_state(self.subject), self.now(frame)
        self.anchor = vec3(st.pos)
        radius = drawn_radius(float(st.radius) * style["radius_scale"], self.min_radius)
        outline = self.shape(frame, frame.right, frame.up, radius) if radius > 0.0 else None
        colour = to_manim_color(st.props[self.fill_key])
        opacity = float(np.clip(st.props[self.opacity_key], 0, 1))

        # Every polygon is placed as anchor + (ox, oy, 0).  manim's camera adds
        # project(center) - center, so the centre must be the anchor itself;
        # placing the points at the projected centre would project it twice.
        glow = float(style["glow"])
        for poly, (size, alpha) in zip(self.polys, (*_GLOW, (1.0, 1.0)), strict=True):
            if outline is None:
                poly.set_fill(opacity=0.0)
                continue
            # ``glow`` is the halo's reach: 0 hides it, 0.2 is the default, 0.4
            # doubles how far it reaches past the body.
            pts = bezier_points(outline * (1.0 + (size - 1.0) * glow / 0.2))
            poly.set_points(self.anchor + flat3(pts))
            poly.set_fill(colour, opacity=alpha * opacity if glow > 0.0 else 0.0)


def unit_circle(n=ANCHORS):
    """``n`` points evenly spaced around the unit circle, counter-clockwise."""
    t = np.linspace(0.0, 2.0 * np.pi, int(n), endpoint=False)
    return np.stack([np.cos(t), np.sin(t)], axis=-1)

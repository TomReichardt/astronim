"""A body drawn as a filled disc whose size, colour and opacity follow its quantities."""

import numpy as np
from manim import Circle

from ..base import Artist, drawn_radius, to_manim_color

__all__ = ["SphereArtist"]


class SphereArtist(Artist):
    """A body as a filled disc whose size, colour and opacity follow its quantities.

    ``fill_key`` / ``opacity_key`` name the body properties to bind (defaults
    ``'color'`` and ``'opacity'``), so e.g. ``SphereArtist(star,
    fill_key="surface_color")`` works with any property you attached to the
    body.  Radius comes from ``frame.radius`` (already mapped to scene units by
    the view) times ``radius_scale``.  ``glow`` adds a soft halo of that
    relative size.

    Parameters
    ----------
    body : Body
        The body to draw.
    fill_key : str, optional
        Body property to use for the fill colour.
    opacity_key : str, optional
        Body property to use for the opacity.
    radius_scale : float, optional
        Multiplier on the mapped radius.
    min_radius : float, optional
        Minimum scene radius for a visible body.  A radius of exactly 0 draws
        nothing, whatever this is.
    glow : float, optional
        Relative size of a soft halo (0 = none).
    name : str, optional
        Artist name, used by ``view.find(...)``.  Defaults to ``"sphere"``.
    z_index : int, optional
        Manim z-index for the disc.
    """

    #: A body is a sphere, so its disc must stay circular however the camera is
    #: tilted.
    space = "billboard"
    dynamic = ("radius_scale", "glow")
    fill_key = "color"
    opacity_key = "opacity"
    radius_scale = 1.0
    min_radius = 0.03
    glow = 0.0

    def __init__(self, subject, *, name="sphere", z_index=None, **style):
        super().__init__(subject, name=name, **style)
        self.disc = Circle(radius=1.0, stroke_width=0, fill_opacity=1.0)
        self.halo = Circle(radius=1.0, stroke_width=0, fill_opacity=0.0)
        self.add(self.halo, self.disc)
        if z_index is not None:
            self.set_z_index(z_index)

    def update_from_frame(self, frame):
        st = frame.get_node_state(self.subject)
        style = self.now(frame)
        r = drawn_radius(float(st.radius) * style["radius_scale"], self.min_radius)
        col = to_manim_color(st.props[self.fill_key])
        op = float(np.clip(st.props[self.opacity_key], 0, 1)) * (1.0 if bool(st.active) else 0.0)
        glow = float(style["glow"])
        self.disc.scale_to_fit_width(2.0 * r).move_to(st.pos)
        self.disc.set_fill(col, opacity=op)
        # ``glow`` may be time-varying, so the halo is always built and simply
        # hidden when there is no glow.
        self.halo.scale_to_fit_width(2.0 * r * (1.0 + glow)).move_to(st.pos)
        self.halo.set_fill(col, opacity=0.22 * op if glow > 0 else 0.0)

"""A body drawn as a filled disc whose size, colour and opacity follow its quantities."""

import numpy as np
from manim import Circle

from ..base import Artist, _vec3, resolve, to_manim_color

__all__ = ["SphereArtist"]


class SphereArtist(Artist):
    """A body as a filled disc whose size, colour and opacity follow its quantities.

    ``fill_key`` / ``opacity_key`` name the body properties to bind (defaults
    ``'color'`` and ``'opacity'``), so e.g. ``SphereArtist(star,
    fill_key="surface_color")`` works with any property you attached to the
    body.  Radius comes from ``frame.radius`` (already mapped to scene units
    by the view's :class:`~astronim.render.camera.Camera`) times
    ``radius_scale``.  ``glow`` adds a soft halo of that relative size.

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
        Minimum scene radius.
    glow : float, optional
        Relative size of a soft halo (0 = none).
    z_index : int, optional
        Manim z-index for the disc.
    """

    role = "sphere"

    def __init__(
        self,
        body,
        *,
        fill_key="color",
        opacity_key="opacity",
        radius_scale=1.0,
        min_radius=0.03,
        glow=0.0,
        z_index=None,
    ):
        super().__init__()
        self.body = body
        self.fill_key, self.opacity_key = fill_key, opacity_key
        self.radius_scale, self.min_radius, self.glow = radius_scale, min_radius, glow
        self.disc = Circle(radius=1.0, stroke_width=0, fill_opacity=1.0)
        self._unit = self.disc.points.copy()
        self.halo = Circle(radius=1.0, stroke_width=0, fill_opacity=0.0)
        self.mob.add(self.halo)
        self.mob.add(self.disc)
        if z_index is not None:
            self.mob.set_z_index(z_index)

    def update(self, frame):
        b = self.body
        p = _vec3(frame.pos[b])
        r = max(float(frame.radius[b]) * resolve(self.radius_scale, frame), self.min_radius)
        props = frame.props[b]
        col = to_manim_color(props[self.fill_key])
        op = float(np.clip(props[self.opacity_key], 0, 1)) * (1.0 if bool(frame.active[b]) else 0.0)
        glow = float(resolve(self.glow, frame))
        self.disc.set_points(self._unit * r + p)
        self.disc.set_fill(col, opacity=op)
        # ``glow`` may be time-varying, so the halo is always built and
        # simply hidden when there is no glow.
        self.halo.set_points(self._unit * r * (1.0 + glow) + p)
        self.halo.set_fill(col, opacity=0.22 * op if glow > 0 else 0.0)

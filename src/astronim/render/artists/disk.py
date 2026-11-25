"""A disk of concentric annuli around a body."""

from manim import Annulus

from ...quantities import parse_color
from ..base import Artist, _vec3, resolve, to_manim_color

__all__ = ["DiskArtist"]


class DiskArtist(Artist):
    """A disk drawn as concentric annuli around a body.

    This is the generic piece: it knows how to draw a disk between two
    radii, and nothing about where those radii come from.  A subclass
    (e.g. :class:`~astronim.render.AccretionDiskArtist`) computes them
    from the physics and hands them over.

    The disk is brightest at the inner edge and fades outward, so
    whatever arrives at the rim blends into its faint outer edge instead
    of meeting a hard boundary.

    Parameters
    ----------
    body : str or Node
        The body the disk is centred on.
    inner, outer : float, optional
        Inner and outer radii in scene units.  Either may be a
        :class:`~astronim.quantities.Quantity` or a callable, resolved
        per frame.
    level : float, optional
        Overall brightness in ``[0, 1]``.  May be time-varying, so the
        disk can fade in and out with the physics.
    stroke_color : str or tuple, optional
        Disk colour.
    layers : int, optional
        Number of concentric annuli.  More rings give a smoother falloff.
    opacity : float, optional
        Opacity of the innermost ring at full level.
    z_index : int, optional
        Manim z-index for the disk.
    name : str, optional
        Artist name, used by ``node.artist(...)``.  Defaults to
        ``"disk"``.
    """

    def __init__(
        self,
        body,
        *,
        inner=0.0,
        outer=1.0,
        level=1.0,
        color="#ffb347",
        layers=8,
        opacity=0.5,
        z_index=None,
        name="disk",
    ):
        super().__init__(name=name)
        self.body = body
        self.inner, self.outer, self.level = inner, outer, level
        self.layers = max(int(layers), 1)
        self.stroke_color, self.opacity = color, opacity
        self.rings = [
            Annulus(inner_radius=1.0, outer_radius=1.0, fill_opacity=0.0, stroke_width=0) for _ in range(self.layers)
        ]
        for ring in self.rings:
            self.add(ring)
        if z_index is not None:
            self.set_z_index(z_index)

    def _hide(self):
        for ring in self.rings:
            ring.set_fill(opacity=0.0)

    def _geometry(self, frame):
        """``(centre, inner, outer, level)`` for this frame.

        Subclasses override this to work the radii out from the physics
        instead of taking them as attributes.  Returning ``None`` means
        "do not draw this frame".
        """
        st = frame[self.body]
        if not bool(st.active):
            return None
        return (
            _vec3(st.pos),
            float(resolve(self.inner, frame)),
            float(resolve(self.outer, frame)),
            float(resolve(self.level, frame)),
        )

    def update_from_frame(self, frame):
        geometry = self._geometry(frame)
        if geometry is None:
            self._hide()
            return
        self._draw(frame, *geometry)

    def _draw(self, frame, centre, inner, outer, level):
        """Draw the annuli for one frame."""
        col = to_manim_color(parse_color(resolve(self.stroke_color, frame)))
        opacity = float(resolve(self.opacity, frame))
        # Exposed so a debug overlay can draw the radius this artist used.
        self.centre, self.disk = centre, outer
        for i, ring in enumerate(self.rings):
            a = inner + (outer - inner) * i / self.layers
            b = inner + (outer - inner) * (i + 1) / self.layers
            ring.set_points(Annulus(inner_radius=a, outer_radius=b, fill_opacity=0.0, stroke_width=0).points)
            ring.move_to(centre)
            # Brightest at the inner edge, fading outward so the stream
            # arriving at the rim blends in rather than meeting a wall.
            # The exponent is gentle on purpose: a steep falloff leaves the
            # outer rings almost invisible, which reads as a transparent
            # disk rather than a bright one with a soft edge.
            x = 1.0 - i / self.layers
            ring.set_fill(col, opacity=opacity * level * x**0.6)

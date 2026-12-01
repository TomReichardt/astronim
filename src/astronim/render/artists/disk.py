"""A disk of concentric annuli around a body."""

from manim import Annulus

from ...quantities import parse_color
from ..base import Artist, to_manim_color, vec3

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
        Artist name, used by ``view.find(...)``.  Defaults to
        ``"disk"``.
    """

    inner = 0.0
    outer = 1.0
    level = 1.0
    stroke_color = "#ffb347"
    layers = 8
    opacity = 0.5
    dynamic = ("inner", "outer", "level", "stroke_color", "opacity")

    def __init__(self, subject, *, name="disk", z_index=None, **style):
        super().__init__(subject, name=name, **style)
        self.layers = max(int(self.layers), 1)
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
        st = frame.get_node_state(self.subject)
        if not bool(st.active):
            return None
        style = self.now(frame)
        return (
            vec3(st.pos),
            float(style["inner"]),
            float(style["outer"]),
            float(style["level"]),
        )

    def update_from_frame(self, frame):
        geometry = self._geometry(frame)
        if geometry is None:
            self._hide()
            return
        self._draw(frame, *geometry)

    def _draw(self, frame, centre, inner, outer, level):
        """Draw the annuli for one frame."""
        style = self.now(frame)
        col = to_manim_color(parse_color(style["stroke_color"]))
        opacity = float(style["opacity"])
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

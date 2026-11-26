"""A lower-left caption showing a body's name, mass and phase.

:class:`CaptionArtist` reads everything it displays out of the frame, so
it can never disagree with what the animation is doing: the mass comes
from the body itself, and the phase label comes from a caller-supplied
function of simulation time.
"""

import numpy as np
from manim import DL, DOWN, LEFT, Text, VGroup

from ...quantities import parse_color
from ..base import Artist, to_manim_color

__all__ = ["CaptionArtist"]


class CaptionArtist(Artist):
    """Name the current phase and a body's mass, lower-left.

    Parameters
    ----------
    body : Node
        The node whose mass is shown.  It is read from the node itself,
        so the caption follows any mass history without knowing its
        shape.
    phase : callable, optional
        ``t -> str`` naming the current phase.  Omit to show only the
        mass.
    unit : str, optional
        Suffix for the mass (default ``"M☉"``).
    font_size : int, optional
        Font size of the phase line; the mass line is slightly smaller.
    stroke_color : str or tuple, optional
        Text colour.
    corner : str, optional
        Which corner to sit in (default ``"lower_left"``).
    name : str, optional
        Artist name, used by ``node.artist(...)``.  Defaults to
        ``"caption"``.
    """

    def __init__(
        self,
        body,
        *,
        phase=None,
        unit="M☉",
        font_size=26,
        color="#cfd6e4",
        corner="lower_left",
        name="caption",
    ):
        super().__init__(name=name)
        self.body = body
        self.phase = phase
        self.unit = unit
        self.font_size = int(font_size)
        self.stroke_color = to_manim_color(parse_color(color))
        self.corner = corner
        # Screen furniture: pinned to the corner, not to the world.
        self.hud = True

        self.phase_text = Text("", font_size=self.font_size, color=self.stroke_color)
        self.mass_text = Text("", font_size=self.font_size - 6, color=self.stroke_color)
        self.group = VGroup(self.phase_text, self.mass_text)
        self._layout()
        self.add(self.group)
        self._last = None

    def _layout(self):
        """Arrange the two lines and pin them to the corner."""
        self.group.arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        corner = {"lower_left": DL}.get(self.corner, DL)
        self.group.to_corner(corner).shift([0.6, 0.6, 0.0])

    def update_from_frame(self, frame):
        """Redraw the caption for ``frame``.

        Parameters
        ----------
        frame : Frame
            The evaluated frame.
        """
        t = frame.now
        mass = float(np.asarray(self.body.mass_at(t)))
        label = (self.phase(t) if self.phase else "", f"{mass:.1f} {self.unit}")
        if label != self._last:
            self._last = label
            self.phase_text.become(Text(label[0], font_size=self.font_size, color=self.stroke_color))
            self.mass_text.become(Text(label[1], font_size=self.font_size - 6, color=self.stroke_color))
            self._layout()
        self.group.set_opacity(1.0)

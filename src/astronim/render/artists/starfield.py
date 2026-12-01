"""A fixed backdrop of faint stars.

Purely decorative: it gives the frame a sense of depth and makes a dark
background read as space rather than as an empty canvas.  The positions
are seeded, so the field is identical on every render.
"""

import numpy as np
from manim import Circle, VGroup

from ...quantities import parse_color
from ..base import Artist, to_manim_color

__all__ = ["StarfieldArtist"]


class StarfieldArtist(Artist):
    """A static field of faint dots behind everything else.

    Parameters
    ----------
    n : int, optional
        Number of stars.
    seed : int, optional
        Seed for the positions, so the field is reproducible.
    stroke_color : str or tuple, optional
        Colour of the stars.
    extent : tuple of float, optional
        ``(half_width, half_height)`` of the region to fill, in scene
        units.
    z_index : int or None, optional
        Draw order.  Defaults to ``-10`` so the field sits behind
        everything.
    name : str, optional
        Artist name, used by ``view.find(...)``.  Defaults to
        ``"starfield"``.
    """

    #: A backdrop, not part of the system: it should not tilt with the
    #: camera, or the stars would slide around as the view rotates.
    space = "hud"
    dynamic = ("stroke_color",)
    n = 220
    seed = 7
    stroke_color = "#8fa3c8"
    extent = (7.0, 4.0)

    def __init__(self, subject=None, *, name="starfield", z_index=-10, **style):
        super().__init__(subject, name=name, **style)
        rng = np.random.default_rng(self.seed)
        half_w, half_h = self.extent
        self.dots = VGroup()
        for _ in range(int(self.n)):
            x = rng.uniform(-half_w, half_w)
            y = rng.uniform(-half_h, half_h)
            r = rng.uniform(0.004, 0.016)
            op = rng.uniform(0.15, 0.65)
            dot = Circle(radius=r, stroke_width=0, fill_opacity=op)
            dot.set_fill(to_manim_color(parse_color(self.stroke_color)), opacity=op)
            dot.move_to([x, y, 0.0])
            self.dots.add(dot)
        self.add(self.dots)
        if z_index is not None:
            self.set_z_index(z_index)

    def update_from_frame(self, frame):
        """Do nothing: the field is static.

        Parameters
        ----------
        frame : Frame
            The evaluated frame (unused).
        """

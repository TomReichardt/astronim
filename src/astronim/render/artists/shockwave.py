"""The visual signature of an explosion: a flash and expanding rings.

:class:`ShockwaveArtist` is what makes a mass-loss event *read* as an
explosion rather than as a star quietly changing size.  It is driven by
the event's own timing, so the blast goes off when the physics says it
does, and it is centred on the body that exploded rather than on the
origin.
"""

import numpy as np
from manim import Circle

from ...quantities import parse_color
from ..base import Artist, resolve, to_manim_color

__all__ = ["ShockwaveArtist"]


class ShockwaveArtist(Artist):
    """A flash plus a set of expanding rings, centred on a body.

    The flash is brief and brightest at the instant of the event; the
    rings leave at staggered times so the front reads as a shell with
    depth rather than a single hard circle.

    Parameters
    ----------
    body : Node
        The node that explodes.  The blast is centred on its position,
        so it goes off where the star actually is.
    t_boom : float
        Simulation time of the explosion.
    duration : float
        How long the whole effect lasts, in simulation time.
    stroke_color : str or tuple, optional
        Colour of the flash and rings.
    opacity : float, optional
        Peak opacity.
    rings : int, optional
        Number of expanding rings (default 3).
    flash_radius : float, optional
        Radius of the flash in scene units.
    max_radius : float, optional
        Radius the outermost ring reaches, in scene units.
    z_index : int or None, optional
        Draw order.  Defaults to ``-1`` so the blast sits behind the
        stars.
    name : str, optional
        Artist name, used by ``node.artist(...)``.  Defaults to
        ``"shockwave"``.
    """

    def __init__(
        self,
        body,
        *,
        t_boom,
        duration,
        color="#ffe9bd",
        opacity=0.85,
        rings=3,
        flash_radius=0.55,
        max_radius=3.4,
        z_index=-1,
        name="shockwave",
    ):
        super().__init__(name=name)
        self.body = body
        self.t_boom = float(t_boom)
        self.duration = duration
        self.opacity = opacity
        self.flash_radius = flash_radius
        self.max_radius = max_radius
        self.stroke_color = color

        self.flash = Circle(radius=1.0, stroke_width=0, fill_opacity=0.0)
        self.add(self.flash)
        self.rings = []
        for _ in range(int(rings)):
            ring = Circle(radius=1.0, stroke_width=3, fill_opacity=0.0)
            self.add(ring)
            self.rings.append(ring)
        if z_index is not None:
            self.set_z_index(z_index)

    def update_from_frame(self, frame):
        """Redraw the blast for ``frame``.

        Parameters
        ----------
        frame : Frame
            The evaluated frame.
        """
        duration = float(resolve(self.duration, frame))
        opacity = float(resolve(self.opacity, frame))
        max_radius = float(resolve(self.max_radius, frame))
        col = to_manim_color(parse_color(resolve(self.stroke_color, frame)))
        u = (frame.now - self.t_boom) / duration
        if not (0.0 <= u <= 1.0):
            self.flash.set_fill(opacity=0.0)
            for ring in self.rings:
                ring.set_stroke(opacity=0.0)
            return

        centre = [float(v) for v in np.asarray(frame[self.body].pos)[:2]] + [0.0]

        # The flash is brief: brightest at the instant of the event.
        flash_op = opacity * max(0.0, 1.0 - u / 0.25) ** 2
        self.flash.set_points(Circle(radius=self.flash_radius, stroke_width=0, fill_opacity=0.0).points)
        self.flash.move_to(centre)
        self.flash.set_fill(col, opacity=flash_op)

        # The rings leave at staggered times.
        for i, ring in enumerate(self.rings):
            stagger = 0.06 * i
            v = (u - stagger) / (1.0 - stagger) if stagger < 1.0 else -1.0
            if not (0.0 <= v <= 1.0):
                ring.set_stroke(opacity=0.0)
                continue
            radius = 0.20 + (max_radius - 0.20) * v
            ring.set_points(Circle(radius=radius, stroke_width=3, fill_opacity=0.0).points)
            ring.move_to(centre)
            ring.set_stroke(col, width=3, opacity=opacity * (1.0 - v) ** 1.6)

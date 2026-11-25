"""Concentric wavefronts radiating from a source.

:class:`WavefrontArtist` draws a fixed set of rings whose radii advance
with animation progress and wrap around, so the pattern is continuous
and needs no per-frame state.  The amplitude is supplied by the caller,
which is what lets a gravitational-wave chirp brighten as the pair
closes in and fade once the remnant is left behind.
"""

import numpy as np
from manim import Circle

from ...quantities import parse_color
from ..base import Artist, _vec3, to_manim_color

__all__ = ["WavefrontArtist"]


class WavefrontArtist(Artist):
    """Rings marching outward from a node, wrapping continuously.

    Parameters
    ----------
    node : Node or str
        The node the waves radiate from.  Pass the root rather than a
        group that disappears part-way through, so the waves keep
        travelling after a merger.
    amplitude : callable, optional
        ``t -> float`` in ``[0, 1]`` scaling the brightness.  Omit for a
        constant amplitude.
    n_rings : int, optional
        Number of rings (default 5).
    stroke_color : str or tuple, optional
        Ring colour.
    opacity : float, optional
        Peak opacity.
    speed : float, optional
        How many times the rings cross the frame over the whole
        animation (default 3).
    inner_radius, outer_radius : float, optional
        Radii the rings sweep between, in scene units.
    z_index : int or None, optional
        Draw order (default ``-2``, behind the stars).
    name : str, optional
        Artist name, used by ``node.artist(...)``.  Defaults to
        ``"wavefront"``.
    """

    def __init__(
        self,
        node,
        *,
        amplitude=None,
        n_rings=5,
        color="#7fd4ff",
        opacity=0.55,
        speed=3.0,
        inner_radius=0.35,
        outer_radius=3.55,
        z_index=-2,
        name="wavefront",
    ):
        super().__init__(name=name)
        self.node = node
        self.amplitude = amplitude
        self.n_rings = max(int(n_rings), 1)
        self.opacity = float(opacity)
        self.speed = float(speed)
        self.inner_radius = float(inner_radius)
        self.outer_radius = float(outer_radius)
        self.stroke_color = to_manim_color(parse_color(color))
        self.rings = [Circle(radius=1.0, stroke_width=3, fill_opacity=0.0) for _ in range(self.n_rings)]
        for ring in self.rings:
            ring.set_stroke(self.stroke_color, width=3, opacity=0.0)
            self.add(ring)
        if z_index is not None:
            self.set_z_index(z_index)

    def update_from_frame(self, frame):
        """Redraw the wavefronts for ``frame``.

        Parameters
        ----------
        frame : Frame
            The evaluated frame.
        """
        node = frame.system.resolve(self.node)
        centre = _vec3(frame[node].pos)

        amp = 1.0
        if self.amplitude is not None:
            amp = float(np.clip(self.amplitude(frame.now), 0.0, 1.0))
        if amp <= 1e-3:
            for ring in self.rings:
                ring.set_stroke(opacity=0.0)
            return

        # Each ring is at a different phase of the same outward march.
        phase = frame.progress
        span = self.outer_radius - self.inner_radius
        for i, ring in enumerate(self.rings):
            u = (phase * self.speed + i / self.n_rings) % 1.0
            radius = self.inner_radius + span * u
            ring.set_points(Circle(radius=radius, stroke_width=3, fill_opacity=0.0).points)
            ring.move_to(centre)
            # Fade out as the front travels, so there is no hard edge.
            ring.set_stroke(self.stroke_color, width=3, opacity=self.opacity * amp * (1.0 - u) ** 1.5)

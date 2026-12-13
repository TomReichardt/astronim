#!/usr/bin/env python
"""A stream and a swelling star, built the way a user would.

The path is a plain function of the frame and the fill is a ``ValueTracker``,
so the donor can swell over its lobe without the masses knowing.

Run with:  uv run python examples/custom_visualisation.py --disable_caching
"""

import numpy as np
from manim import Scene, ValueTracker, config

from astronim import Body, OrbitGroup, System, TimeMap
from astronim.render import StarArtist, StreamArtist, SystemView, play_progress
from astronim.render.artists.roche import roche_shape

RUN_TIME, T_END = 12.0, 1.0e6

DONOR = Body("donor", 2.0, radius=0.22, color="#ffd9a0")
ACCRETOR = Body("accretor", 1.0, radius=0.20, color="#cfe4ff")
SYSTEM = System(OrbitGroup(DONOR, ACCRETOR, sep=1.0, name="binary"), TimeMap.linear(0.0, T_END))


def bow(sag=0.3):
    """A path from the donor to the accretor, bowed sideways by ``sag``."""

    def path(frame):
        a, b = (np.asarray(frame.get_node_state(n).pos, dtype=float) for n in (DONOR, ACCRETOR))
        mid = 0.5 * (a + b) + sag * np.cross(b - a, [0.0, 0.0, 1.0])
        t = np.linspace(0.0, 1.0, 60)[:, None]
        return (1 - t) ** 2 * a + 2 * (1 - t) * t * mid + t**2 * b

    return path


class OverflowScene(Scene):
    """Swell the donor over its lobe and let the stream run."""

    def construct(self):
        self.camera.background_color = "#0b0d12"
        fill = ValueTracker(0.5)
        shape = roche_shape(DONOR, ACCRETOR, fill=fill)
        view = SystemView(SYSTEM)
        # Replace the default spheres rather than adding a second star to each.
        view.replace_artist(DONOR, "sphere", lambda subject: StarArtist(subject, shape=shape))
        view.replace_artist(ACCRETOR, "sphere", StarArtist)
        view.add_artist(
            DONOR,
            "stream",
            StreamArtist(DONOR, bow(), lambda t: 1.0, shape=shape),
        )
        view.add_to(self)
        self.play(fill.animate.set_value(1.0), run_time=RUN_TIME)
        play_progress(self, view, to=1.0, run_time=RUN_TIME)
        self.wait(2)


if __name__ == "__main__":
    SYSTEM.check_motion(RUN_TIME)
    SYSTEM.check_layout()
    config.pixel_width, config.pixel_height, config.frame_rate = 960, 540, 10
    config.output_file = "custom_visualisation.mp4"
    scene = OverflowScene()
    scene.render()
    print(f"✓ Animation saved to: {scene.renderer.file_writer.movie_file_path}")

#!/usr/bin/env python
"""Gravitational waves from a compact binary merger.

Two 1.4 Msun compact objects spiral together and merge.  As they do, the
orbit shrinks and speeds up, and the gravitational waves they radiate
grow louder and higher-pitched -- the "chirp" that LIGO records.

This example is the reference for a *transient* event, as opposed to the
sustained episode in ``mass_transfer.py``:

  * the separation follows the Newtonian quadrupole inspiral,
    ``a(t) = a0 (1 - t/t_c)**(1/4)``, so the orbit shrinks ever faster
    and the animation naturally speeds up towards the merger,
  * a ``Switch`` swaps the binary for a single remnant at ``T_MERGE``,
    which is how a node disappears from the tree,
  * the wave amplitude and frequency are both derived from the same
    separation, so the chirp cannot disagree with what the stars are
    doing.

Run with:  uv run python examples/gravitational_wave.py --disable_caching
"""

import numpy as np
from manim import Scene, config

from astronim import (
    Body,
    ColorQuantity,
    FixedOrbits,
    OrbitGroup,
    Quantity,
    Switch,
    System,
    TimeMap,
)
from astronim.render import (
    ClockArtist,
    SystemView,
    WavefrontArtist,
    play_progress,
)

RUN_TIME = 30.0
T_END = 1.0e6  # yr

# The merger happens 85% of the way in, leaving room for the ringdown.
T_MERGE = 0.85 * T_END

M_STAR = 1.4  # Msun, each
SEP_0 = 0.5  # AU
SEP_MIN = 0.02  # AU, floor on the inspiral (see ``sep_fn``)


def chirp_amplitude(sep):
    """Wave amplitude: strongest when the pair is closest, then ringdown.

    The waves brighten as the orbit shrinks and fade once the remnant is
    left behind, which is what makes the chirp read.
    """

    def amplitude(t):
        amp = float(np.clip(1.0 - float(sep(t)) / SEP_0, 0.0, 1.0)) ** 2
        if t > T_MERGE:
            amp *= float(np.clip(1.0 - (t - T_MERGE) / (0.10 * T_END), 0.0, 1.0)) ** 2
        return amp

    return amplitude


def build_system() -> System:
    """A compact binary that merges (no Manim dependency)."""

    # 1. The Newtonian quadrupole inspiral: the separation shrinks as
    #    (t_c - t)**(1/4), so it decays ever faster and reaches zero at
    #    the merger.
    #
    #    The floor is essential, not cosmetic.  The orbital frequency goes
    #    as a**(-3/2), so a separation that actually reaches zero makes the
    #    phase integral diverge: the accumulated phase blows up to ~1e22
    #    and every later frame is garbage, which shows up as the binary
    #    sitting still instead of orbiting.  Stopping at SEP_MIN keeps the
    #    integrand finite; the ``Switch`` hides the pair at T_MERGE anyway,
    #    so the last sliver of inspiral is never seen.
    def sep_fn(t):
        frac = np.clip(1.0 - t / T_MERGE, 0.0, 1.0)
        return np.maximum(SEP_0 * frac**0.25, SEP_MIN)

    sep = Quantity(sep_fn, name="sep")

    # 2. Two compact objects.  They are hot and small, so they read as
    #    neutron stars rather than main-sequence stars.
    star1 = Body("star1", M_STAR, radius=0.012, color=ColorQuantity.blackbody(28000))
    star2 = Body("star2", M_STAR, radius=0.012, color=ColorQuantity.blackbody(28000))

    binary = OrbitGroup(star1, star2, sep=sep, ecc=0.0, name="binary")

    # 3. After the merger there is a single remnant at the barycentre.
    #    ``Switch`` places every stage at the same centre, so the remnant
    #    appears exactly where the binary's centre of mass was.
    remnant = Body(
        "remnant",
        2.0 * M_STAR,
        radius=0.020,
        color=ColorQuantity.blackbody(45000),
    )

    root = Switch([binary, remnant], [T_MERGE], name="merger")

    return System(
        root,
        TimeMap.linear(0, T_END),
        speed=FixedOrbits("binary", 14, gamma=0.5),
    )


class GravitationalWave(Scene):
    """Render a compact binary inspiral and merger."""

    def construct(self):
        self.camera.background_color = "#0b0d12"
        system = build_system()

        view = SystemView(system)
        view.add_artist(view, "clock", ClockArtist(unit="kyr"))

        # The waves themselves.  They radiate from the binary's centre of
        # mass and brighten as the pair closes in, so the chirp is visible
        # as well as implied by the shrinking orbit.
        view.add_artist(
            view,
            "wavefront",
            WavefrontArtist(
                system.root,
                amplitude=chirp_amplitude(system.get_node_by_name("binary").placement.sep),
                n_rings=5,
                stroke_color="#7fd4ff",
                opacity=0.55,
                z_index=-2,
            ),
        )

        view.add_to(self)
        self.wait(1)
        play_progress(self, view, to=1.0, run_time=RUN_TIME)
        self.wait(2)


if __name__ == "__main__":
    sysm = build_system()
    print(sysm.tree_str(0.0), "\n")

    sep = sysm.get_node_by_name("binary").placement.sep
    print("inspiral:")
    for frac in [0.0, 0.2, 0.4, 0.6, 0.8, 0.85, 0.9, 1.0]:
        t = frac * T_END
        print(f"  t={t / 1e3:6.0f} kyr  sep={float(sep(t)):.4f} AU")

    config.pixel_width = 960
    config.pixel_height = 540
    config.frame_rate = 10
    config.output_file = "gravitational_wave.mp4"

    scene = GravitationalWave()
    scene.render()
    print(f"✓ Animation saved to: {scene.renderer.file_writer.movie_file_path}")

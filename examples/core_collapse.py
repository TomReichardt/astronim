#!/usr/bin/env python
"""Core collapse: the life of a massive star, from ZAMS to neutron star.

A single 15 Msun star burns through its main sequence, swells into a red
supergiant, detonates as a core-collapse supernova, and leaves a neutron
star behind.

This is the simplest possible *one-to-one* event: one body changes into
another, in place.  Because nothing about the *tree* changes -- there is
still exactly one star before and after -- it does not need a
``Switch`` at all.  A single ``Star`` whose mass, radius and colour are
stepped quantities says the same thing in one node:

  * the radius and temperature evolve continuously through the main
    sequence, the red supergiant phase and the supernova flash,
  * at the moment of collapse the mass drops to the Chandrasekhar mass
    and the radius and colour jump to the neutron star's.

``Switch`` is reserved for events that change the *topology* -- a merger
(two bodies become one) or a disruption (one becomes none).  A 1-to-1
replacement is a property change, and property changes belong in the
properties.

Because the star sits at the origin and never orbits, the mass drop from
15 Msun to 1.4 Msun has no positional consequence at all -- there is no
barycentre to shift.  That is what makes this the clean reference case;
``core_collapse_binary.py`` is where the mass drop starts to matter.

The radii are chosen to read on screen, not to scale: a real red
supergiant is ~800 Rsun and a neutron star is ~10 km, a ratio of five
million, which no single frame can show.

Visually, the star is drawn with a soft halo (``Star`` rather than
``Body``), the supernova gets a flash and a set of expanding rings, and
a caption in the corner names the current phase and mass.

Run with:  uv run python examples/core_collapse.py --disable_caching
"""

from manim import Scene, config

from astronim import (
    ColorQuantity,
    Quantity,
    Star,
    System,
    TimeMap,
)
from astronim.render import (
    CaptionArtist,
    ClockArtist,
    ShockwaveArtist,
    StarfieldArtist,
    SystemView,
    play_progress,
)

RUN_TIME = 30.0
T_END = 12.0e6  # yr, the lifetime of a 15 Msun star

# Phase boundaries, as fractions of the star's life.
T_MS_END = 0.75 * T_END  # end of core hydrogen burning
T_RSG = 0.88 * T_END  # envelope fully swollen
T_FLASH = 0.89 * T_END  # peak of the supernova flash
T_BOOM = 0.90 * T_END  # core collapse; the Switch happens here

M_PROGENITOR = 15.0  # Msun
M_REMNANT = 1.4  # Msun, the Chandrasekhar mass


def build_system() -> System:
    """A massive star that collapses to a neutron star (no Manim dependency)."""

    # 1. Radius and temperature over the star's whole life.  Both are
    #    tabulated against simulation time and interpolated with pchip,
    #    which is monotone between knots -- so the supernova spike stays
    #    a spike instead of overshooting into a negative radius.
    #
    #    The star barely changes on the main sequence, swells by a factor
    #    of four as it becomes a red supergiant, flares white-hot for a
    #    moment, then is gone.
    knots = [0.0, T_MS_END, T_RSG, T_FLASH, T_BOOM]
    radius = Quantity.interp(
        knots,
        [0.28, 0.42, 0.95, 1.15, 0.95],
        kind="pchip",
        name="radius",
    ).then(T_BOOM, 0.08)
    teff = Quantity.interp(
        knots,
        [30000.0, 25000.0, 3500.0, 20000.0, 3500.0],
        kind="pchip",
        name="teff",
    )

    # 2. The mass.  It is essentially constant until the collapse, then
    #    drops to the Chandrasekhar mass in a single step.  The step is
    #    honest: the envelope really is ejected in an instant compared
    #    with the star's life.
    mass = Quantity.step(T_BOOM, M_PROGENITOR, M_REMNANT, name="mass")

    # 3. One star, one node.  The colour jumps with the radius, so the
    #    remnant reads as a hot blue point rather than a shrunken
    #    supergiant.
    star = Star(
        "star",
        mass,
        radius=radius,
        color=ColorQuantity.blackbody(teff).then(T_BOOM, "#cfe4ff"),
    )

    return System(star, TimeMap.linear(0, T_END))


def phase_at(t: float) -> str:
    """Human-readable name of the evolutionary phase at time ``t``."""
    if t < T_MS_END:
        return "main sequence"
    if t < T_RSG:
        return "red supergiant"
    if t < T_BOOM:
        return "core collapse"
    return "neutron star"


class CoreCollapse(Scene):
    """Render the life and death of a massive star."""

    def construct(self):
        self.camera.background_color = "#0b0d12"
        system = build_system()

        view = SystemView(system)
        view.add_artist(view, "starfield", StarfieldArtist())
        view.add_artist(view, "clock", ClockArtist(unit="Myr"))
        view.add_artist(view, "caption", CaptionArtist(system.root, phase=phase_at))
        view.add_artist(
            view,
            "shockwave",
            ShockwaveArtist(
                system.root,
                t_boom=T_BOOM,
                duration=0.10 * T_END,
                stroke_color="#ffe9bd",
                opacity=0.85,
                z_index=-1,
            ),
        )

        view.add_to(self)
        self.wait(1)
        play_progress(self, view, to=1.0, run_time=RUN_TIME)
        self.wait(2)


if __name__ == "__main__":
    sysm = build_system()
    print(sysm.tree_str(0.0), "\n")

    print("evolution:")
    for frac in [0.0, 0.4, 0.75, 0.85, 0.89, 0.90, 0.95, 1.0]:
        t = frac * T_END
        print(f"  t={t / 1e6:5.2f} Myr  {phase_at(t):16s}")

    config.pixel_width = 960
    config.pixel_height = 540
    config.frame_rate = 10
    config.output_file = "core_collapse.mp4"

    scene = CoreCollapse()
    scene.render()
    print(f"✓ Animation saved to: {scene.renderer.file_writer.movie_file_path}")

#!/usr/bin/env python
"""Core collapse in a binary: a massive star dies beside its companion.

The same 15 Msun star as ``core_collapse.py``, but now it has a 10 Msun
companion and the two orbit their common centre of mass.  The star runs
through its life, sheds its envelope, and collapses to a neutron star
while the companion orbits on, unaffected.

This is the *one-to-one event inside an orbit* case, and it is where the
placement question starts to matter:

  * the ``Switch`` sits **inside** the ``OrbitGroup``, not at the root.
    The orbit places the switch node itself, and the switch's stages
    inherit that slot -- so the remnant appears exactly where the
    progenitor was, with no extra machinery,
  * the progenitor's mass drops **fast but continuously**, over a short
    window at the collapse.  The orbit divides the separation by live
    mass, so the bodies slide inward as the star lightens -- the
    companion moves from 1.64 AU to 0.37 AU -- while the group's
    barycentre stays exactly where it was.

That last point is the design decision this example is built around.
The barycentre is the group's placement centre, and it does not move
when the masses change; the bodies absorb the whole change.  That keeps
nested systems well behaved -- a group's centre is always its own
barycentre, whatever its children are doing -- and it means the camera
never has to chase anything.

The mass drop is continuous rather than instantaneous because a true
step would teleport both bodies.  Over a window this short the slide
reads as a jump anyway, so nothing is lost visually.  The orbit's shape
is held fixed across the drop (the eccentricity and semi-major axis are
not recomputed from the new masses), which is not what a real
supernova does, but it is simple and it keeps the animation legible.

``core_collapse_table.py`` shows the alternative, where the positions
come from a table and the mass can drop however it likes.

Run with:  uv run python examples/core_collapse_binary.py --disable_caching
"""

import numpy as np
from manim import Scene, config

from astronim import (
    ColorQuantity,
    FixedOrbits,
    OrbitGroup,
    Quantity,
    Star,
    Switch,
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
T_BOOM = 0.90 * T_END  # core collapse; the Switch happens here
# The envelope is ejected over a short window ending at the collapse.
# Half a percent of the star's life is about 0.15 s of animation: fast
# enough to read as an explosion, slow enough that the bodies slide
# rather than teleport.
T_SHED = T_BOOM - 0.005 * T_END

M_PROGENITOR = 15.0  # Msun
M_COMPANION = 10.0  # Msun
M_REMNANT = 1.4  # Msun, the Chandrasekhar mass

SEP = 3.0  # AU


def build_system() -> System:
    """A massive star collapsing beside its companion (no Manim dependency)."""

    # 1. The progenitor's mass.  It loses a little to winds over its life,
    #    then sheds almost everything as the envelope is ejected.
    #
    #    The drop is fast but continuous, and it ends exactly at T_BOOM
    #    so the mass is continuous across the Switch.  A true step would
    #    be more honest about the physics, but the orbit divides the
    #    separation by live mass, so a step would teleport both bodies.
    #    Over a window this short the slide reads as a jump anyway.
    #
    #    The mass split goes as m/(m+M), so the last part of the drop
    #    moves the bodies furthest: 12 -> 1.4 Msun shifts the companion
    #    from 1.64 AU to 0.37 AU.  The group's barycentre does not move
    #    at all -- it is the placement centre, and the bodies absorb the
    #    whole change.
    mass = Quantity.interp(
        [0.0, T_MS_END, T_SHED, T_BOOM],
        [M_PROGENITOR, 14.5, 12.0, M_REMNANT],
        kind="pchip",
        name="mass",
    )

    # 2. Radius and temperature.  The star swells into a red supergiant,
    #    then shrinks as the envelope is stripped away.
    radius = Quantity.interp(
        [0.0, T_MS_END, T_RSG, T_SHED, T_BOOM],
        [0.28, 0.42, 0.60, 0.30, 0.30],
        kind="pchip",
        name="radius",
    )
    teff = Quantity.interp(
        [0.0, T_MS_END, T_RSG, T_SHED, T_BOOM],
        [30000.0, 25000.0, 3500.0, 6000.0, 6000.0],
        kind="pchip",
        name="teff",
    )

    progenitor = Star(
        "progenitor",
        mass,
        radius=radius,
        color=ColorQuantity.blackbody(teff),
    )

    # 3. The remnant: small and extremely hot.
    remnant = Star(
        "remnant",
        M_REMNANT,
        radius=0.08,
        color=ColorQuantity.blackbody(5.0e5),
    )

    # 4. The companion does not evolve: a steady 10 Msun star.
    companion = Star(
        "companion",
        M_COMPANION,
        radius=0.22,
        color=ColorQuantity.blackbody(9000),
    )

    # 5. The Switch goes *inside* the orbit.  The orbit places the switch
    #    node, and both stages inherit that slot, so the remnant appears
    #    exactly where the progenitor was.
    star = Switch([progenitor, remnant], [T_BOOM], name="collapse")

    binary = OrbitGroup(star, companion, sep=SEP, name="binary")

    return System(
        binary,
        TimeMap.linear(0, T_END),
        speed=FixedOrbits("binary", 6, gamma=0.5),
    )


def phase_at(t: float) -> str:
    """Human-readable name of the evolutionary phase at time ``t``."""
    if t < T_MS_END:
        return "main sequence"
    if t < T_RSG:
        return "red supergiant"
    if t < T_BOOM:
        return "core collapse"
    return "neutron star"


class CoreCollapseBinary(Scene):
    """Render a massive star collapsing beside its companion."""

    def construct(self):
        self.camera.background_color = "#0b0d12"
        system = build_system()

        view = SystemView(system)
        view.add_artist(view, "starfield", StarfieldArtist())
        view.add_artist(view, "clock", ClockArtist(unit="Myr"))
        view.add_artist(view, "caption", CaptionArtist(system.get_node_by_name("progenitor"), phase=phase_at))
        view.add_artist(
            view,
            "shockwave",
            ShockwaveArtist(
                system.get_node_by_name("progenitor"),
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
        m = float(np.asarray(sysm.get_node_by_name("progenitor").mass_at(t)))
        print(f"  t={t / 1e6:5.2f} Myr  {phase_at(t):16s} M={m:5.2f}")

    print("\nlayout check:")
    sysm.check_layout()

    config.pixel_width = 960
    config.pixel_height = 540
    config.frame_rate = 10
    config.output_file = "core_collapse_binary.mp4"

    scene = CoreCollapseBinary()
    scene.render()
    print(f"✓ Animation saved to: {scene.renderer.file_writer.movie_file_path}")

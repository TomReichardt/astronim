#!/usr/bin/env python
"""A Type Ia supernova: the white dwarf is destroyed, the donor drifts free.

A white dwarf accretes from a donor until it reaches the Chandrasekhar limit and
detonates.  Nothing remains of it, so the orbit ends: the donor carries on in a
straight line from wherever it was, and the white dwarf is gone.

That is a change of *motion law*, not a change of mass, so it is written the way
a quantity changes: ``orbit.then(boom.t, Free())``.  The orbit is in force until
the blast and the straight-line drift afterwards, and ``Free`` is handed the
donor's position and velocity at the handover so it does not have to know
anything about the orbit.

Run with:  uv run python examples/type_ia_supernova.py --disable_caching
"""

from manim import Scene, config

from astronim import (
    Body,
    FixedOrbits,
    Free,
    MassTransfer,
    OrbitGroup,
    OrbitPlacement,
    Supernova,
    System,
    TimeMap,
)
from astronim.render import ClockArtist, SystemView, play_progress

RUN_TIME = 20.0
T_END = 20.0
T_START = 4.0
T_BOOM = 16.0

M_DONOR = 1.6
M_WD = 1.0
M_TRANSFERRED = 0.4
SEP = 1.2


def build_system() -> System:
    """A donor feeding a white dwarf until it detonates."""
    donor = Body("donor", M_DONOR, radius=0.30, color="#ffd27f")
    wd = Body("wd", M_WD, radius=0.09, color="#cfe6ff")

    transfer = MassTransfer(donor, wd, start=T_START, stop=T_BOOM, amount=M_TRANSFERRED, name="transfer")

    # The orbit is in force until the blast; after it the donor drifts free.
    orbit = OrbitPlacement(SEP)
    binary = OrbitGroup(donor, wd, sep=SEP, name="binary")
    boom = Supernova(wd, t=T_BOOM, name="boom")
    binary.placement = orbit.then(boom.t, Free())

    return System(
        binary,
        TimeMap.linear(0.0, T_END),
        speed=FixedOrbits("binary", 1.2, gamma=0.5),
        events=[transfer, boom],
    )


class TypeIaSupernova(Scene):
    """Render a white dwarf detonating beside its donor."""

    def construct(self):
        self.camera.background_color = "#0b0d12"
        system = build_system()

        view = SystemView(system)
        view.add_artist(view, "clock", ClockArtist(unit="yr", decimals=1))

        # The blast comes from the registry, so the explosion reads as an
        # explosion rather than as a star quietly vanishing.
        view.find("boom", "shockwave").set(max_radius=4.0)

        view.add_to(self)
        self.wait(1)
        play_progress(self, view, to=1.0, run_time=RUN_TIME)
        self.wait(2)


if __name__ == "__main__":
    sysm = build_system()
    print(sysm.tree_str(0.0), "\n")

    binary = sysm.get_node_by_name("binary")
    donor = sysm.get_node_by_name("donor")
    wd = sysm.get_node_by_name("wd")
    s_boom = float(sysm.s_at(T_BOOM))

    print("release:")
    for frac in [0.0, 0.3, 0.6, 0.9, 1.0]:
        s = frac
        t = float(sysm.time_map(s))
        p = sysm.evaluate(s).pos[donor]
        print(f"  s={s:4.2f}  t={t:5.2f} yr  donor=({p[0]:6.3f}, {p[1]:6.3f})")

    print("\ncontinuity at the blast:")
    eps = 1e-6
    before = sysm.evaluate(s_boom - eps).pos[donor]
    after = sysm.evaluate(s_boom + eps).pos[donor]
    print(f"  gap = {float(((after - before) ** 2).sum() ** 0.5):.2e} AU")

    print("\nlayout check:")
    sysm.check_layout()

    config.pixel_width = 960
    config.pixel_height = 540
    config.frame_rate = 10
    config.output_file = "type_ia_supernova.mp4"

    scene = TypeIaSupernova()
    scene.render()
    print(f"✓ Animation saved to: {scene.renderer.file_writer.movie_file_path}")

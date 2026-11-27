#!/usr/bin/env python
"""Roche-lobe overflow: mass transfer between two stars.

A 2 Msun donor and a 1 Msun accretor on a 1 AU orbit.  The donor fills
its Roche lobe, so between ``T_START`` and ``T_STOP`` it sheds mass onto
its companion; the orbit widens in response and the donor shrinks and
cools as it is stripped.

This example is the reference for the *event* API:

  * ``MassTransfer`` declares the episode once -- donor, accretor,
    start, stop, amount -- and derives everything from it: the two mass
    histories, the transfer rate, and the artists that draw the stream,
    the particles riding it, and the disk it settles into.  There is no
    second place for the episode to be described, so the stream cannot
    disagree with the masses,
  * the donor's radius and colour are driven by its own mass, so the
    star visibly shrinks and reddens as it is stripped,
  * ``StreamArtist`` draws the material flowing from the donor to the
    accretor as a filled ribbon, ``StreamParticlesArtist`` overlays
    particles riding it, and ``AccretionDiskArtist`` draws the disk the
    material settles into; all of them are driven by the same rate, so
    they appear and fade together,
  * a small custom ``Artist`` annotates the live transfer rate, and
    hides itself when nothing is being transferred.

Run with:  uv run python examples/mass_transfer.py --disable_caching
"""

from manim import Scene, config

from astronim import (
    Body,
    ColorQuantity,
    FixedOrbits,
    MassTransfer,
    OrbitGroup,
    System,
    TimeMap,
)
from astronim.render import (
    ClockArtist,
    RateArtist,
    SystemView,
    play_progress,
)

RUN_TIME = 30.0
T_END = 1.0e6  # yr

# The transfer episode: starts 30% of the way in, lasts 40% of the animation.
# The transfer episode: starts 30% of the way in, lasts 40% of the animation.
T_START = 0.30 * T_END
T_STOP = 0.70 * T_END


M_DONOR_0 = 1.5
M_ACCRETOR_0 = 1.0
M_TRANSFERRED = 0.5  # Msun moved from donor to accretor
SEP_0 = 1.0  # AU
SEP_1 = 1.6  # AU (the orbit widens as mass moves to the lighter star)


def build_system() -> tuple[System, MassTransfer]:
    """A Roche-lobe-overflow binary (no Manim dependency)."""
    # 1. The two stars, at their initial masses.  The event overwrites
    #    the mass histories, so there is no need to write them here.
    donor = Body("donor", M_DONOR_0, radius=0.28, color=ColorQuantity.blackbody(5200.0))
    accretor = Body("accretor", M_ACCRETOR_0, radius=0.020, color=ColorQuantity.blackbody(9000))

    # 2. The episode, declared once.  It supplies the mass histories, the
    #    rate, and the separation history.
    transfer = MassTransfer(
        donor,
        accretor,
        start=T_START,
        stop=T_STOP,
        amount=M_TRANSFERRED,
        sep=(SEP_0, SEP_1),
    )

    # 3. The donor's radius and temperature follow its own mass: a
    #    stripped star is smaller and cooler.  (Toy relations, chosen to
    #    read clearly on screen.)
    stripped = (M_DONOR_0 - donor.props["mass"]) / M_TRANSFERRED  # 0 -> 1
    donor.set("radius", 0.28 - 0.10 * stripped)
    donor.set("color", ColorQuantity.blackbody(5200.0 - 1400.0 * stripped))

    # 4. The orbit widens as mass is transferred to the lighter star.
    binary = OrbitGroup(donor, accretor, sep=transfer.sep, name="binary")

    system = System(
        binary,
        TimeMap.linear(0, T_END),
        speed=FixedOrbits("binary", 8, gamma=1.0),
    )
    return system, transfer


class MassTransferScene(Scene):
    """Render Roche-lobe overflow between two stars."""

    def construct(self):
        self.camera.background_color = "#0b0d12"
        system, transfer = build_system()

        view = SystemView(system)
        view.add_artist(ClockArtist(unit="kyr"))

        # The event itself: a stream of material from the donor to the
        # accretor, the disk it settles into, and the particles riding
        # it.  The event builds all three from its own rate, so they
        # switch on and off together and their brightness tracks how fast
        # mass is moving.
        #
        # The stream follows a ballistic Roche-lobe trajectory integrated
        # in the corotating frame, so its shape is what the potential
        # actually gives: it leaves through L1 and either hits the
        # accretor or swings past it.  The disk is sized by the angular
        # momentum the stream arrives with, so a head-on hit makes a thin
        # ring and a near miss makes a wide disk -- no tuning needed.
        #
        # Each artist owns its own look, so they are styled one at a time.
        transfer.artist("stream").stroke_width = 0.85
        transfer.artist("stream").taper = 0.6
        transfer.artist("stream").layers = 4
        transfer.artist("stream").opacity = 0.85
        transfer.artist("particles").n_particles = 36
        transfer.artist("particles").cycles = 10.0
        transfer.artist("particles").particle_size = 0.05
        for artist in transfer.artists:
            view.add_artist(artist)
        view.add_artist(RateArtist(system.find("donor"), transfer.rate))

        view.add_to(self)
        self.wait(1)
        play_progress(self, view, to=1.0, run_time=RUN_TIME)
        self.wait(2)


if __name__ == "__main__":
    sysm, transfer = build_system()
    print(sysm.tree_str(0.0), "\n")

    mdot = transfer.rate
    print("mass transfer episode:")
    for frac in [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]:
        t = frac * T_END
        d = float(sysm.find("donor").props["mass"](t))
        a = float(sysm.find("accretor").props["mass"](t))
        print(
            f"  t={t / 1e3:6.0f} kyr  donor={d:.3f}  accretor={a:.3f}  "
            f"total={d + a:.3f}  Ṁ={float(mdot(t)) * 1e6:+7.2f}×10⁻⁶ M☉/yr"
        )

    sysm.check_motion(RUN_TIME)
    sysm.check_layout()

    config.pixel_width = 960
    config.pixel_height = 540
    config.frame_rate = 10
    config.output_file = "mass_transfer.mp4"

    scene = MassTransferScene()
    scene.render()
    print(f"✓ Animation saved to: {scene.renderer.file_writer.movie_file_path}")

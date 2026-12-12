#!/usr/bin/env python
"""Roche-lobe overflow: mass transfer between two stars.

A 1.5 Msun donor and a 1 Msun accretor on a 1 AU orbit.  Between ``T_START`` and
``T_STOP`` the donor sheds mass onto its companion; the orbit widens in response
and the donor shrinks and cools as it is stripped.

The donor's radius is a fixed fraction of its Roche lobe, so it stays well inside
it: 0.28 AU against a lobe of 0.42 AU fills 67%, falling to 33% as the orbit
widens to 1.6 AU and the donor shrinks to 0.18 AU.  The stream therefore runs
bare for a while before it reaches the star.  That is the look of a *detached*
stream, not of a star spilling over its surface.  To draw the donor filling its
lobe, pass ``fill=`` to :func:`roche_shape` and give the same shape to both the
star and the stream.

This example is the reference for the *event* API.  ``MassTransfer`` declares
the episode once -- donor, accretor, start, stop, amount -- and derives
everything from it: the two mass histories, the transfer rate, and the artists
that draw the stream, the particles riding it, and the disk it settles into.
There is no second place for the episode to be described, so the stream cannot
disagree with the masses.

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
T_START = 0.30 * T_END
T_STOP = 0.70 * T_END


M_DONOR_0 = 1.5
M_ACCRETOR_0 = 1.0
M_TRANSFERRED = 0.5  # Msun moved from donor to accretor
SEP_0 = 1.0  # AU
SEP_1 = 1.6  # AU (the orbit widens as mass moves to the lighter star)


def build_system() -> System:
    """A Roche-lobe-overflow binary (no Manim dependency)."""
    donor = Body("donor", M_DONOR_0, radius=0.28, color=ColorQuantity.blackbody(5200.0))
    accretor = Body("accretor", M_ACCRETOR_0, radius=0.020, color=ColorQuantity.blackbody(9000))

    # The episode supplies the mass histories and the rate; ``done`` is its own
    # progress, 0 -> 1, which is what the look and the orbit are driven from.
    transfer = MassTransfer(
        donor,
        accretor,
        start=T_START,
        stop=T_STOP,
        amount=M_TRANSFERRED,
        name="mt_event",
    )

    # A stripped star is smaller and cooler.  (Toy relations, chosen to read
    # clearly on screen.)
    stripped = transfer.done  # 0 -> 1
    donor.set("radius", 0.28 - 0.10 * stripped)
    donor.set("color", ColorQuantity.blackbody(5200.0 - 1400.0 * stripped))

    # The orbit widens as mass is transferred to the lighter star.
    sep = SEP_0 + (SEP_1 - SEP_0) * transfer.done
    binary = OrbitGroup(donor, accretor, sep=sep, name="binary")

    system = System(
        binary,
        TimeMap.linear(0, T_END),
        speed=FixedOrbits("binary", 8, gamma=1.0),
        events=[transfer],
    )
    return system


def build_view(system: System) -> SystemView:
    """The view for ``system``, styled.  Kept apart from the scene so a still
    frame and the animation show the same thing."""
    view = SystemView(system)
    view.add_artist(view, "clock", ClockArtist(unit="kyr"))

    # The event's artists come from the registry, so they are already in the
    # view; restyle them by name.  The stream follows a ballistic Roche-lobe
    # trajectory, and the disk is sized by the angular momentum the stream
    # arrives with -- no tuning needed.
    #
    # The stream is a cool blue against the donor's warm orange, so the two read
    # as separate things where they meet.  ``taper`` keeps the mouth wide and
    # the tip narrow.
    view.find("mt_event", "stream").set(taper=0.6, opacity=0.85, stroke_color="#8fd0ff")
    view.find("mt_event", "particles").set(n_particles=36, cycles=10.0, stroke_color="#cfe8ff")

    # A live readout of the transfer rate, which hides itself when nothing is
    # being transferred.
    transfer = system.get_event_by_name("mt_event")
    view.add_artist(
        view,
        "rate",
        RateArtist(system.get_node_by_name("donor"), transfer.rate),
    )
    return view


class MassTransferScene(Scene):
    """Render Roche-lobe overflow between two stars."""

    def construct(self):
        self.camera.background_color = "#0b0d12"
        view = build_view(build_system())
        view.add_to(self)
        self.wait(1)
        play_progress(self, view, to=1.0, run_time=RUN_TIME)
        self.wait(2)


if __name__ == "__main__":
    sysm = build_system()
    print(sysm.tree_str(0.0), "\n")

    mdot = sysm.get_event_by_name("mt_event").rate
    print("mass transfer episode:")
    for frac in [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]:
        t = frac * T_END
        d = float(sysm.get_node_by_name("donor").props["mass"](t))
        a = float(sysm.get_node_by_name("accretor").props["mass"](t))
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

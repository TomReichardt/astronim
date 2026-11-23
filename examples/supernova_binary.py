"""A supernova in a binary: the orbit responds, the bodies do not jump.

The primary loses most of its mass in an instant.  The pair's orbit is
recomputed from the closed-form element update, so the semi-major axis
widens and the eccentricity grows -- the companion is no longer held as
tightly.

The bodies stay exactly where they were at the moment of the explosion.
The barycentre does not: a mass step moves it, because the ejecta carry
momentum away.  That is the one of the three properties (continuous
positions, fixed barycentre, Keplerian orbits) that can be given up
without corrupting the orbit or teleporting the stars.

Render with::

    uv run manim -ql examples/supernova_binary.py SupernovaBinary
"""

from manim import Scene

from astronim import (
    Body,
    FixedOrbits,
    OrbitGroup,
    Supernova,
    System,
    SystemView,
    TimeMap,
    play_progress,
)

RUN_TIME = 20.0
T_END = 20.0
T_BOOM = 10.0

M_PRIMARY = 15.0
M_COMPANION = 10.0
M_REMNANT = 1.4
SEP = 3.0
ECC = 0.3


class SupernovaBinary(Scene):
    """A 15 Msun star collapses to a 1.4 Msun remnant beside a 10 Msun star."""

    def construct(self):
        primary = Body("primary", M_PRIMARY, radius=0.5, color="#ffd27f")
        companion = Body("companion", M_COMPANION, radius=0.35, color="#9fd0ff")

        binary = OrbitGroup(primary, companion, sep=SEP, ecc=ECC, name="binary")

        # The event reads the pre-event orbit, so it is attached to the
        # system rather than mutating the group directly.
        boom = Supernova(primary, binary, t=T_BOOM, mass=M_REMNANT)

        system = System(
            binary,
            TimeMap.linear(0.0, T_END),
            speed=FixedOrbits("binary", 4, gamma=0.5),
            events=[boom],
        )

        view = SystemView(system)
        self.add(view)
        play_progress(self, view, to=1.0, run_time=RUN_TIME)

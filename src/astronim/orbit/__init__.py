# Export rule: everything in ``__all__`` is also importable from ``astronim``.
"""Orbital physics: Kepler geometry and mass loss (no manim).

This subpackage is the *physics* of orbits and nothing else.  It has no tree
nodes and no placements -- those live in :mod:`astronim.nodes` and
:mod:`astronim.placements` respectively -- so it can be imported by anything
without dragging the tree along.

Modules
-------
kepler
    :func:`solve_kepler`, :func:`true_anomaly`, :func:`kepler_position`, and the
    gravitational constant :data:`G_AU_MSUN_YR`.
massloss
    :func:`lose_mass` -- the mass history of a star shedding material.
diagnostics
    :func:`check_layout`, :func:`check_motion` -- sanity checks on a built
    system.

See Also
--------
astronim.systems.speed
    :class:`~astronim.systems.speed.FixedOrbits`, :class:`~astronim.systems.speed.RawScale`
    -- how many orbits to fit into an animation.
astronim.placements.orbit
    :class:`~astronim.placements.orbit.OrbitPlacement`, which turns this
    geometry into positions.
astronim.nodes.orbit
    :func:`~astronim.nodes.orbit.OrbitGroup`, which builds a group whose
    placement holds the shape.
"""

from .diagnostics import check_layout, check_motion
from .kepler import G_AU_MSUN_YR, TWO_PI, kepler_position, solve_kepler, true_anomaly
from .massloss import lose_mass

__all__ = [
    "solve_kepler",
    "true_anomaly",
    "kepler_position",
    "TWO_PI",
    "G_AU_MSUN_YR",
    "lose_mass",
    "check_layout",
    "check_motion",
]

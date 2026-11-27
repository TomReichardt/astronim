"""Orbital model: orbit placements, Kepler geometry and speed policy.

This subpackage provides the composable building blocks for a
hierarchical orbital system:

* :class:`~astronim.orbit.group.OrbitGroup` — two bodies orbiting their
  common centre of mass (Kepler).
* :class:`~astronim.orbit.group.ConcentricGroup` — a central body with
  concentric rings around it.
* :class:`~astronim.orbit.speed.FixedOrbits` /
  :class:`~astronim.orbit.speed.FixedPeriod` /
  :class:`~astronim.orbit.speed.RawScale` — speed policies.

Log compression of orbits is geometry, not rendering: pass
``log=True`` to :class:`~astronim.systems.base.System` and the
semi-major axis is compressed before the Kepler solve.

The Kepler physics lives on :class:`~astronim.orbit.group.OrbitPlacement`
itself, so one phenomenon (orbits) is defined in one package.  The
generic framework it plugs into — ``System``, ``Placement``,
``TimeMap`` — lives in :mod:`astronim.systems` and :mod:`astronim.nodes`,
and is not re-exported here: import it from where it lives.
"""

from .diagnostics import check_layout, check_motion
from .group import (
    G_AU_MSUN_YR,
    ConcentricGroup,
    ConcentricPlacement,
    OrbitGroup,
    OrbitPlacement,
)
from .kepler import solve_kepler, true_anomaly
from .speed import FixedOrbits, FixedPeriod, RawScale

__all__ = [
    "OrbitGroup",
    "ConcentricGroup",
    "OrbitPlacement",
    "ConcentricPlacement",
    "FixedOrbits",
    "FixedPeriod",
    "RawScale",
    "G_AU_MSUN_YR",
    "solve_kepler",
    "true_anomaly",
    "check_layout",
    "check_motion",
]

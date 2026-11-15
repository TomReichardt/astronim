"""Orbital model: orbit placements, Kepler mechanics and speed policy.

This subpackage provides the composable building blocks for a
hierarchical orbital system:

* :class:`~astronim.nodes.Group` and
  :class:`~astronim.nodes.Switch` — the generic tree nodes (re-exported
  from :mod:`astronim.nodes`).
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

The Kepler mechanics that drives these placements lives here too, as
:class:`~astronim.orbit.mechanics.OrbitMechanics`, so one phenomenon
(orbits) is defined in one package.  The generic framework it plugs
into — ``System``, ``Mechanics``, ``TimeMap`` — lives in
:mod:`astronim.systems`.
"""

from ..nodes import Group, Node, Placement, Switch
from ..systems.diagnostics import tree_str
from ..systems.timemap import TimeMap
from .diagnostics import check_layout, check_motion
from .group import ConcentricGroup, ConcentricPlacement, OrbitGroup, OrbitPlacement
from .kepler import solve_kepler, true_anomaly
from .mechanics import G_AU_MSUN_YR, OrbitMechanics
from .speed import FixedOrbits, FixedPeriod, RawScale

__all__ = [
    "Group",
    "OrbitGroup",
    "ConcentricGroup",
    "Switch",
    "Node",
    "Placement",
    "OrbitPlacement",
    "ConcentricPlacement",
    "TimeMap",
    "FixedOrbits",
    "FixedPeriod",
    "RawScale",
    "OrbitMechanics",
    "G_AU_MSUN_YR",
    "solve_kepler",
    "true_anomaly",
    "check_layout",
    "check_motion",
    "tree_str",
]

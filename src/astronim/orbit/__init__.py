"""Orbital model: tree nodes, time mapping and speed policy.

This subpackage provides the composable building blocks for a
hierarchical orbital system:

* :class:`~astronim.nodes.Group` and
  :class:`~astronim.nodes.Switch` — the generic tree nodes (re-exported
  from :mod:`astronim.nodes`).
* :class:`~astronim.orbit.group.OrbitGroup` — two bodies orbiting their
  common centre of mass (Kepler).
* :class:`~astronim.orbit.group.ConcentricGroup` — a central body with
  concentric rings around it.
* :class:`~astronim.orbit.timemap.TimeMap` — how screen
  time maps to simulation time.
* :class:`~astronim.orbit.speed.FixedOrbits` /
  :class:`~astronim.orbit.speed.FixedPeriod` /
  :class:`~astronim.orbit.speed.RawScale` — speed policies.

Log compression of orbits is geometry, not rendering: pass
``log=True`` to :class:`~astronim.systems.base.System` and the
semi-major axis is compressed before the Kepler solve.

The concrete systems that compose these building blocks (e.g.
:class:`~astronim.systems.orbit.OrbitMechanics`) live in
:mod:`astronim.systems`.
"""

from ..nodes import Group, Node, Placement, Switch
from .diagnostics import check_layout, check_motion, tree_str
from .group import ConcentricGroup, ConcentricPlacement, OrbitGroup, OrbitPlacement
from .kepler import solve_kepler, true_anomaly
from .speed import FixedOrbits, FixedPeriod, RawScale
from .timemap import TimeMap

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
    "solve_kepler",
    "true_anomaly",
    "check_layout",
    "check_motion",
    "tree_str",
]

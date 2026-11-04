"""Orbital model: tree nodes, time mapping, speed policy and scaling.

This subpackage provides the composable building blocks for a
hierarchical orbital system:

* :class:`~astronim.orbit.group.Group` and
  :class:`~astronim.orbit.group.Switch` — the tree nodes.
* :class:`~astronim.orbit.group.OrbitGroup` — two bodies orbiting their
  common centre of mass (Kepler).
* :class:`~astronim.orbit.group.RingGroup` — children arranged in a ring
  around a parent body.
* :class:`~astronim.orbit.timemap.TimeMap` — how screen
  time maps to simulation time.
* :class:`~astronim.orbit.speed.FixedOrbits` /
  :class:`~astronim.orbit.speed.FixedPeriod` /
  :class:`~astronim.orbit.speed.RawScale` — speed policies.
* :class:`~astronim.orbit.scaling.auto_scale` — physical to scene
  scaling.

The concrete systems that compose these building blocks (e.g.
:class:`~astronim.systems.orbit.OrbitSystem`) live in
:mod:`astronim.systems`.
"""

from .diagnostics import check_layout, check_motion, tree_str
from .group import Group, Node, OrbitGroup, OrbitPlacement, Placement, RingGroup, RingPlacement, Switch
from .kepler import solve_kepler, true_anomaly
from .scaling import auto_scale
from .speed import FixedOrbits, FixedPeriod, RawScale
from .timemap import TimeMap

__all__ = [
    "Group",
    "OrbitGroup",
    "RingGroup",
    "Switch",
    "Node",
    "Placement",
    "OrbitPlacement",
    "RingPlacement",
    "TimeMap",
    "FixedOrbits",
    "FixedPeriod",
    "RawScale",
    "solve_kepler",
    "true_anomaly",
    "auto_scale",
    "check_layout",
    "check_motion",
    "tree_str",
]

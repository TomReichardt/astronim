"""Orbital model: tree nodes, time mapping, speed policy and evaluation.

This subpackage provides the composable building blocks for a
hierarchical orbital system:

* :class:`~astronim.orbit.group.Group` and
  :class:`~astronim.orbit.group.Switch` — the tree nodes.
* :class:`~astronim.orbit.timemap.TimeMap` — how screen
  time maps to simulation time.
* :class:`~astronim.orbit.speed.FixedOrbits` /
  :class:`~astronim.orbit.speed.FixedPeriod` /
  :class:`~astronim.orbit.speed.RawScale` — speed policies.
* :class:`~astronim.orbit.system.OrbitSystem` — evaluates
  the whole tree at any progress, returning a
  :class:`~astronim.orbit.system.Frame`.
"""

from .diagnostics import check_layout, check_motion, tree_str
from .group import Group, Node, Switch
from .kepler import solve_kepler, true_anomaly
from .scaling import auto_scale
from .speed import FixedOrbits, FixedPeriod, RawScale
from .system import G_AU_MSUN_YR, Frame, OrbitSystem
from .timemap import TimeMap

__all__ = [
    "Group",
    "Switch",
    "Node",
    "TimeMap",
    "FixedOrbits",
    "FixedPeriod",
    "RawScale",
    "OrbitSystem",
    "Frame",
    "G_AU_MSUN_YR",
    "solve_kepler",
    "true_anomaly",
    "auto_scale",
    "check_layout",
    "check_motion",
    "tree_str",
]

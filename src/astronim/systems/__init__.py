# Export rule: everything in ``__all__`` is also importable from ``astronim``.
"""Animated systems built on the shared :class:`System` base.

This subpackage turns a tree of bodies into an animation:

* :class:`~astronim.systems.base.System` — the shared base class (tree, time
  mapping, evaluation contract).  Purely physical: it returns positions and
  radii in the system's own units.
* :class:`~astronim.systems.frame.Frame` — the evaluated state at one progress
  value, and the only thing an artist reads.
* :class:`~astronim.systems.timemap.TimeMap` — progress -> simulation time.

It is the *generic* framework: it knows about trees and time mapping, but
nothing about orbits.  A concrete phenomenon lives in its own package and
supplies a :class:`~astronim.placements.Placement` — see :mod:`astronim.orbit`
for the worked example.  Mapping physical units to the screen belongs to
:class:`~astronim.render.view.SystemView`.
"""

from .base import System
from .frame import Frame, NodeState
from .speed import FixedOrbits, RawScale
from .timemap import TimeMap

__all__ = ["System", "Frame", "NodeState", "TimeMap", "FixedOrbits", "RawScale"]

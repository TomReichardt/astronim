"""Animated systems built on the shared :class:`System` base.

This subpackage holds the system class and the time mapping that turn a
tree of bodies into an animation:

* :class:`~astronim.systems.base.System` — the shared base class
  (tree, time mapping, evaluation contract).  Purely physical: it
  returns positions and radii in the system's own units.
* :class:`~astronim.systems.frame.Frame` — the evaluated state of a
  system at one progress value, and the only thing an artist reads.
* :class:`~astronim.systems.timemap.TimeMap` — progress -> simulation
  time.

This package is the *generic* framework: it knows about trees and time
mapping, but nothing about orbits.  A concrete phenomenon lives in its
own package and supplies a :class:`~astronim.placements.Placement`, which
owns whatever physics that arrangement needs — see
:mod:`astronim.orbit` for the worked example.

Mapping physical units to the screen is a rendering concern, owned by
:class:`~astronim.render.view.SystemView`.
"""

from .base import System
from .frame import EventState, Frame, NodeState
from .timemap import TimeMap

__all__ = ["System", "Frame", "NodeState", "EventState", "TimeMap"]

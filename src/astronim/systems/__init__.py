"""Animated systems built on the shared :class:`System` base.

This subpackage holds the system class and the pluggable mechanics that
turn a tree of bodies into an animation:

* :class:`~astronim.systems.base.System` — the shared base class
  (tree, time mapping, evaluation contract).  Purely physical: it
  returns positions and radii in the system's own units.
* :class:`~astronim.systems.base.Frame` — the evaluated state of a
  system at one progress value.
* :class:`~astronim.systems.mechanics.Mechanics` — pluggable physics
  attached to a ``System`` (keyed by placement type).

This package is the *generic* framework: it knows about trees, time
mapping and pluggable mechanics, but nothing about orbits.  A concrete
phenomenon (orbits, and later mass transfer, gravitational waves, ...)
lives in its own package and registers its mechanics here — see
:mod:`astronim.orbit` for the worked example.
Mapping physical units to the screen is a rendering concern, owned by
:class:`~astronim.render.view.SystemView`.
"""

from .base import Frame, System
from .mechanics import PLACEMENT_MECHANICS, Mechanics, for_placement
from .timemap import TimeMap

__all__ = ["System", "Frame", "TimeMap", "Mechanics", "PLACEMENT_MECHANICS", "for_placement"]

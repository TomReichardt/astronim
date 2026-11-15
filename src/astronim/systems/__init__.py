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
* :class:`~astronim.systems.orbit.OrbitMechanics` — the Kepler
  mechanics (the standard physics for binary stars, planets, compact
  objects).

The building blocks these compose (tree nodes, time map, speed
policies, Kepler solvers, diagnostics) live in :mod:`astronim.orbit`.
Mapping physical units to the screen is a rendering concern, owned by
:class:`~astronim.render.view.SystemView`.
"""

from .base import Frame, System
from .mechanics import PLACEMENT_MECHANICS, Mechanics, for_placement
from .orbit import G_AU_MSUN_YR, OrbitMechanics

__all__ = ["System", "Frame", "Mechanics", "OrbitMechanics", "G_AU_MSUN_YR", "PLACEMENT_MECHANICS", "for_placement"]

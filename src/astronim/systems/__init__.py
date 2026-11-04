"""Concrete animated systems built on the shared :class:`System` base.

This subpackage holds the concrete system classes that turn a tree of
bodies into an animation:

* :class:`~astronim.systems.base.System` — the shared base class
  (tree, time mapping, scaling, evaluation contract).
* :class:`~astronim.systems.base.Frame` — the evaluated state of a
  system at one progress value.
* :class:`~astronim.systems.orbit.OrbitSystem` — a Kepler orbit
  hierarchy (the standard system for binary stars, planets, compact
  objects).

The building blocks these systems compose (tree nodes, time map, speed
policies, Kepler solvers, scaling, diagnostics) live in
:mod:`astronim.orbit`.
"""

from .base import Frame, System
from .orbit import G_AU_MSUN_YR, OrbitSystem

__all__ = ["System", "OrbitSystem", "Frame", "G_AU_MSUN_YR"]

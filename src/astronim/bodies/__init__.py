"""Gravitating bodies (no manim dependency).

:class:`Body` is the leaf node of the orbital tree used by the robust
model (:class:`~astronim.placements.orbit.OrbitPlacement`).
It carries time-dependent properties (mass, radius, colour, ...) as
:class:`~astronim.quantities.Quantity` objects.

:class:`Star`, :class:`Planet` and :class:`Moon` are subclasses of
:class:`Body` that let the render layer give each a different default
look (e.g. stars get a glow, planets and moons are plain discs).
:class:`Ring` is a leaf node (not a ``Body``) representing a single
concentric ring band around a body.
"""

from .base import Body, Moon, Planet, Ring, Star

__all__ = ["Body", "Star", "Planet", "Moon", "Ring"]

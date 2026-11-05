"""Gravitating bodies (no manim dependency).

:class:`Body` is the leaf node of the orbital tree used by the robust
model (:class:`~astronim.systems.orbit.OrbitMechanics`).
It carries time-dependent properties (mass, radius, colour, ...) as
:class:`~astronim.quantities.Quantity` objects.
"""

from .base import Body

__all__ = ["Body"]

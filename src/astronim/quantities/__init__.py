# Export rule: everything in ``__all__`` is also importable from ``astronim``.
"""Time-dependent quantities (no manim dependency).

A :class:`Quantity` is a scalar function of simulation time; a
:class:`ColorQuantity` returns RGB triples in ``[0, 1]``.  Both are
vectorised and used for anything that varies over a simulation (mass,
radius, separation, colour, ...).
"""

from .color import (
    ColorQuantity,
    as_color_quantity,
    blackbody_rgb,
    parse_color,
)
from .quantity import Quantity, as_quantity

__all__ = [
    "Quantity",
    "ColorQuantity",
    "as_quantity",
    "as_color_quantity",
    "parse_color",
    "blackbody_rgb",
]

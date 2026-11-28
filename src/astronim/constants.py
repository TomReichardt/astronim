"""Physical constants shared across the library (no manim dependency).

These are the numbers that more than one layer needs.  They live at the
top level rather than inside a phenomenon package so that, for example,
:class:`~astronim.nodes.orbit.OrbitGroup` can default its gravitational
constant without importing :mod:`astronim.orbit` -- which would make the
generic tree depend on one of its phenomena.
"""

import numpy as np

#: Gravitational constant in AU^3 / (Msun yr^2).  In these units Kepler's
#: third law is ``n^2 a^3 = 4 pi^2 M``, so the constant is exactly
#: ``4 pi^2`` and a one-solar-mass binary at 1 AU has a period of 1 year.
G_AU_MSUN_YR = 4.0 * np.pi**2

__all__ = ["G_AU_MSUN_YR"]

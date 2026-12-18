"""Physical constants shared across the library (no manim dependency).

These live at the top level rather than inside a phenomenon package so that, for
example, :func:`~astronim.nodes.orbit.OrbitGroup` can default its gravitational
constant without importing :mod:`astronim.orbit`.
"""

import numpy as np

#: Gravitational constant in AU^3 / (Msun yr^2).  In these units Kepler's third
#: law is ``n^2 a^3 = 4 pi^2 M``, so the constant is exactly ``4 pi^2``.
G_AU_MSUN_YR = 4.0 * np.pi**2

#: One full turn in radians.  Here rather than in :mod:`astronim.orbit` so the
#: speed policy can count orbits without importing the orbital physics.
TWO_PI = 2.0 * np.pi

__all__ = ["G_AU_MSUN_YR", "TWO_PI"]

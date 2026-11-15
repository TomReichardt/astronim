"""Kepler orbit helpers (no manim dependency).

These solve Kepler's equation and convert between anomalies, used by
:class:`~astronim.orbit.mechanics.OrbitMechanics` to place
bodies on their orbits.
"""

import numpy as np

TWO_PI = 2.0 * np.pi

__all__ = ["solve_kepler", "true_anomaly", "TWO_PI"]


def solve_kepler(M, e):
    """Solve Kepler's equation ``E - e sin E = M`` (vectorised Newton).

    Parameters
    ----------
    M : array_like
        Mean anomaly (radians).
    e : array_like
        Eccentricity in ``[0, 1)`` (clipped to 0.999).

    Returns
    -------
    ndarray
        Eccentric anomaly ``E`` with ``M``'s winding preserved.
    """
    M = np.asarray(M, dtype=float)
    e = np.clip(np.asarray(e, dtype=float), 0.0, 0.999)
    Mw = np.mod(M, TWO_PI)
    E = np.array(np.where(e > 0.8, np.pi, Mw), dtype=float)
    for _ in range(60):
        d = (E - e * np.sin(E) - Mw) / (1.0 - e * np.cos(E))
        E = E - d
        if np.max(np.abs(d)) < 1e-13:
            break
    return E + (M - Mw)


def true_anomaly(E, e):
    """Convert eccentric anomaly to true anomaly.

    Parameters
    ----------
    E : array_like
        Eccentric anomaly (radians).
    e : array_like
        Eccentricity in ``[0, 1)`` (clipped to 0.999).

    Returns
    -------
    ndarray
        True anomaly (radians).
    """
    e = np.clip(np.asarray(e, dtype=float), 0.0, 0.999)
    return 2.0 * np.arctan2(np.sqrt(1.0 + e) * np.sin(E / 2.0), np.sqrt(1.0 - e) * np.cos(E / 2.0))

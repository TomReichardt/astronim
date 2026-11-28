"""Kepler orbit helpers (no manim dependency).

These solve Kepler's equation and convert between anomalies, used by
:class:`~astronim.placements.orbit.OrbitPlacement` to place
bodies on their orbits.
"""

import numpy as np

from ..constants import G_AU_MSUN_YR

TWO_PI = 2.0 * np.pi

__all__ = ["solve_kepler", "true_anomaly", "kepler_position", "TWO_PI", "G_AU_MSUN_YR"]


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


def kepler_position(a, e, w, M, direction: int = 1):
    """Position on an ellipse, relative to the focus, in the orbital plane.

    This is the whole of the Kepler geometry: solve for the eccentric
    anomaly, convert to the true anomaly, and put the radius at the
    angle ``w + direction * nu``.  The orbit lies in the ``z = 0`` plane.

    Parameters
    ----------
    a : array_like
        Semi-major axis.
    e : array_like
        Eccentricity in ``[0, 1)`` (clipped to 0.999).
    w : array_like
        Argument of periapsis (radians).
    M : array_like
        Mean anomaly (radians).
    direction : int, optional
        ``+1`` counter-clockwise, ``-1`` clockwise.

    Returns
    -------
    ndarray
        The position vector, shape ``(...t, 3)``.
    """
    e = np.clip(np.asarray(e, dtype=float), 0.0, 0.999)
    E = solve_kepler(M, e)
    nu = true_anomaly(E, e)
    r = np.asarray(a, dtype=float) * (1.0 - e * np.cos(E))
    th = np.asarray(w, dtype=float) + direction * nu
    return r[..., None] * np.stack([np.cos(th), np.sin(th), np.zeros_like(th)], axis=-1)

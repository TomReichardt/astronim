"""Instantaneous mass loss: the closed-form element update (no manim dependency).

When a body loses mass in an instant, the orbit of the pair changes.  The
usual recipe is to convert to state vectors, change ``mu``, and convert
back, but that needs velocities -- and in astronim the phase is timed by
``M = M0 + k * integral(n**gamma ds)``, so with ``gamma != 1`` a finite
difference of the relative vector is not the true Kepler velocity.

There is a closed form that needs only masses.  Angular momentum is
conserved across an instantaneous loss with no kick, and the eccentricity
vector changes only by a term along ``r_hat``:

    p'     = p * M / M'
    e_vec' = (M * e * [cos w, sin w] + dM * [cos theta, sin theta]) / M'
    e'     = |e_vec'|
    w'     = atan2(e_vec')
    nu'    = theta - w'          (derived, never computed independently)
    a'     = p' / (1 - e'**2)    (elliptic only)

``k`` and ``gamma`` never enter.  A kick would break this, because a kick
needs the velocity.
"""

import numpy as np

__all__ = ["lose_mass"]


def lose_mass(a, e, w, nu, m_total, dm):
    """Orbital elements after ``dm`` of mass is lost instantaneously.

    Parameters
    ----------
    a : float
        Semi-major axis before the event.
    e : float
        Eccentricity before the event, ``0 <= e < 1``.
    w : float
        Argument of periapsis before the event (radians).
    nu : float
        True anomaly before the event (radians).
    m_total : float
        Total mass of the pair before the event.
    dm : float
        Mass lost, positive.  Must be less than ``m_total``.

    Returns
    -------
    dict
        With keys ``a`` (semi-major axis, ``inf`` when unbound), ``e``
        (eccentricity, may be ``>= 1``), ``w`` (argument of periapsis),
        ``nu`` (true anomaly), ``p`` (semi-latus rectum), ``q``
        (periapsis distance) and ``bound`` (whether ``e < 1``).

    Notes
    -----
    The position is continuous: ``p' / (1 + e' cos nu')`` equals the
    pre-event radius exactly, for any ``e'``.  The only singular case is
    ``e' -> 0``, which needs ``M * e_vec = -dm * r_hat`` -- a loss at
    apoapsis of an orbit with ``e = dm / M``, which circularises it.
    ``w`` is meaningless there, but ``nu = theta - w`` keeps the position
    continuous regardless, so the singularity is harmless as long as
    ``nu`` is always derived this way.
    """
    m_new = m_total - dm
    if m_new <= 0:
        raise ValueError("cannot lose more mass than the pair has")

    p = a * (1.0 - e**2)
    theta = w + nu

    p_new = p * m_total / m_new
    e_vec = (m_total * e * np.array([np.cos(w), np.sin(w)]) + dm * np.array([np.cos(theta), np.sin(theta)])) / m_new
    e_new = float(np.hypot(*e_vec))
    w_new = float(np.arctan2(e_vec[1], e_vec[0]))
    nu_new = theta - w_new

    bound = e_new < 1.0
    return dict(
        a=p_new / (1.0 - e_new**2) if bound else np.inf,
        e=e_new,
        w=w_new,
        nu=nu_new,
        p=p_new,
        q=p_new / (1.0 + e_new),
        bound=bound,
    )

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

from types import SimpleNamespace

import numpy as np

from .kepler import solve_kepler, true_anomaly

__all__ = ["lose_mass", "drawn_orbit"]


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


def drawn_orbit(a0, e0, w0, M0, m_total, dm):
    """The elements an elliptic solver can draw after an instantaneous loss.

    :func:`lose_mass` gives the true post-event orbit, which may be
    unbound.  The animation solves Kepler's equation on an ellipse, so an
    unbound orbit cannot be represented: it is approximated by a very
    eccentric ellipse that keeps the periapsis distance exact, so the
    companion still swings in to the same place and then recedes.

    The mean anomaly is then re-solved for the *drawn* ellipse, and the
    periapsis direction shifted to compensate, so both the radius and the
    angle are preserved and the position is continuous.

    Parameters
    ----------
    a0, e0, w0 : float
        Semi-major axis, eccentricity and argument of periapsis before
        the event.
    M0 : float
        Mean anomaly before the event (radians).
    m_total : float
        Total mass of the pair before the event.
    dm : float
        Mass lost, positive.

    Returns
    -------
    SimpleNamespace
        With ``a``, ``e``, ``w`` and ``M`` -- the elements to draw and the
        mean anomaly at the event.
    """
    E0 = float(solve_kepler(M0, e0))
    nu0 = float(true_anomaly(E0, e0))
    new = lose_mass(a0, e0, w0, nu0, m_total, dm)

    if new["bound"]:
        a_draw, e_draw = new["a"], new["e"]
    else:
        e_draw = 0.99
        a_draw = new["q"] / (1.0 - e_draw)

    # The true anomaly has to be re-solved for the drawn ellipse, because
    # changing ``e`` changes the radius at a given angle.
    r_event = new["p"] / (1.0 + new["e"] * np.cos(new["nu"]))
    cos_nu = (a_draw * (1.0 - e_draw**2) / r_event - 1.0) / e_draw
    nu_draw = np.sign(new["nu"]) * np.arccos(np.clip(cos_nu, -1.0, 1.0))
    w_draw = new["w"] + new["nu"] - nu_draw
    E1 = 2.0 * np.arctan2(
        np.sqrt(1.0 - e_draw) * np.sin(nu_draw / 2.0),
        np.sqrt(1.0 + e_draw) * np.cos(nu_draw / 2.0),
    )
    M1 = E1 - e_draw * np.sin(E1)

    return SimpleNamespace(a=a_draw, e=e_draw, w=w_draw, M=M1)

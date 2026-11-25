"""Choosing the zoom and pan that put a system in the frame.

Framing is the second step of building a visualisation, after the
artists have been assembled and before anything is drawn:

1. build the ``System`` (physics),
2. assemble the artists (:mod:`astronim.render.assembly`),
3. **frame it** (this module),
4. render it (:class:`~astronim.render.view.SystemView`).

Everything here is a pure function of a ``System`` and a frame size, so
it can be used without a ``SystemView`` -- for example to work out a
zoom before deciding whether to animate at all.

Two questions are answered:

* **How big?** :func:`fit_zoom` measures the system's whole extent and
  returns the zoom that fills the frame; :func:`fit_zoom_at` does the
  same at one instant, for a system that grows or shrinks.
* **Where?** :func:`anchor_pan` returns the pan that keeps the system's
  barycentre centred, easing between moves so a mass step does not read
  as a camera glitch.

Both are *rendering* concerns: the same physical system can be framed
any number of ways without changing the physics.
"""

import numpy as np

from ..scale import system_extent, system_extent_at

__all__ = ["fit_zoom", "fit_zoom_at", "anchor_pan"]


def fit_zoom(system, frame, margin=0.9, body_scale=1.0, *, anchor=False):
    """Zoom that makes the system's largest extent fill ``frame``.

    The system's extent is measured in its own units (log-compressed when
    it was built with ``log=True``), so this is a plain linear zoom on top
    of whatever geometry the system already has.

    Parameters
    ----------
    system : System
        The system to fit.
    frame : tuple of float
        ``(width, height)`` of the frame in scene units.
    margin : float, optional
        Fraction of the frame half-height the largest extent may occupy.
    body_scale : float, optional
        Factor applied to body radii before measuring.
    anchor : bool, optional
        If True, measure each body's distance from the *barycentre*
        rather than from the origin.  An anchored camera centres the
        barycentre, so that is the point the frame has to fit around.

    Returns
    -------
    float
        Scene units per system unit.
    """
    width, height = frame
    half = min(width, height) / 2.0 * margin
    if anchor:
        hi = _anchored_extent(system, body_scale)
    else:
        _, hi = system_extent(system, body_scale)
    return half / hi if hi > 0 else 1.0


def fit_zoom_at(system, s, frame, margin=0.9, body_scale=1.0):
    """Zoom that makes the system's extent *at progress* ``s`` fill ``frame``.

    The time-varying counterpart of :func:`fit_zoom`: it measures the
    system at one instant instead of over its whole life, so a system
    that shrinks or grows keeps a constant size on screen.

    Parameters
    ----------
    system : System
        The system to fit.
    s : float or array_like
        Animation progress to measure at.
    frame : tuple of float
        ``(width, height)`` of the frame in scene units.
    margin : float, optional
        Fraction of the frame half-height the largest extent may occupy.
    body_scale : float, optional
        Factor applied to body radii before measuring.

    Returns
    -------
    float or ndarray
        Scene units per system unit; an array when ``s`` is an array.
    """
    width, height = frame
    half = min(width, height) / 2.0 * margin
    s = np.asarray(s, dtype=float)
    hi = system_extent_at(system, system.time_map(s), body_scale)
    zoom = np.where(hi > 0, half / np.where(hi > 0, hi, 1.0), 1.0)
    return float(zoom) if s.ndim == 0 else zoom


def anchor_pan(system, zoom, *, ease=0.05, n=2001):
    """Pan that keeps the system's barycentre centred, easing between moves.

    The barycentre of a system is a *derived* quantity: when a mass
    changes, it moves.  Pinning it to the centre of the screen is the
    right way to look at such a system, but snapping the camera to the
    new position makes the jump read as a glitch.

    The easing is applied to the *masses*, not to the camera: the
    barycentre is a mass-weighted mean, so easing the mass history makes
    the barycentre itself move smoothly, and the camera can then track it
    exactly.  Easing the camera instead would leave it permanently
    lagging a barycentre that keeps moving.  The bodies keep their true
    positions throughout -- only the camera moves.

    Parameters
    ----------
    system : System
        The system to follow.
    zoom : float or callable
        The zoom in effect, needed because the pan is in scene units.
    ease : float, optional
        Fraction of the animation over which the camera settles on a new
        barycentre.  ``0`` snaps immediately.
    n : int, optional
        Number of samples on the pan curve.

    Returns
    -------
    callable
        ``s -> (2,)`` pan in scene units.
    """
    from ..bodies import Body

    s_grid = np.linspace(0.0, 1.0, n)
    frame = system.evaluate(s_grid, with_props=False)
    acc = np.zeros((n, 3), dtype=float)
    total = np.zeros(n, dtype=float)
    for b in system.nodes_of(Body):
        st = frame[b]
        m = np.asarray(b.mass_at(frame.t), dtype=float)
        m = np.where(np.asarray(st.active, dtype=bool), m, 0.0)
        m = _ease(m, ease, n)
        acc += m[:, None] * np.asarray(st.pos, dtype=float)
        total += m
    target = (acc / np.maximum(total, 1e-30)[:, None])[:, :2]
    z = np.asarray(zoom(s_grid) if callable(zoom) else zoom, dtype=float).reshape(-1, 1)
    # The pan is added after the zoom, so to put the barycentre at the
    # origin of the screen it must be the *negative* of its screen position.
    pan = -target * z
    return lambda s: np.stack(
        [np.interp(s, s_grid, pan[:, 0]), np.interp(s, s_grid, pan[:, 1])],
        axis=-1,
    )


def _anchored_extent(system, body_scale):
    """Largest distance of any body from the system's barycentre.

    The anchored counterpart of :func:`~astronim.scale.system_extent`:
    when the camera keeps the barycentre centred, the frame has to fit
    the bodies *around* that point, not around the origin.

    Parameters
    ----------
    system : System
        The system to measure.
    body_scale : float
        Factor applied to body radii before measuring.

    Returns
    -------
    float
        The largest barycentric distance, in the system's own units.
    """
    from ..bodies import Body

    frame = system.evaluate(system.s_grid, with_props=False)
    com = frame.centre_of_mass()
    hi = 0.0
    for b in system.nodes_of(Body):
        d = np.linalg.norm(np.asarray(frame[b].pos, dtype=float) - com, axis=-1)
        r = np.asarray(b.props["radius"](frame.t), dtype=float) * body_scale
        hi = max(hi, float(np.max(d + r)))
    return hi if hi > 0 else 1.0


def _ease(values, ease, n):
    """One-pole low-pass over a sampled signal.

    Used to ease a *mass* history, not a position: the barycentre is a
    mass-weighted mean, so smoothing the masses smooths the barycentre
    while leaving the bodies' true positions untouched.  Smoothing the
    position directly would lag a moving barycentre and never settle on
    it.

    Parameters
    ----------
    values : ndarray
        The signal, sampled on a uniform grid.
    ease : float
        Fraction of the grid over which to settle.  ``0`` returns the
        signal unchanged.
    n : int
        Number of samples (``len(values)``).

    Returns
    -------
    ndarray
        The eased signal.
    """
    values = np.asarray(values, dtype=float)
    if ease <= 0.0:
        return values
    alpha = 1.0 - np.exp(-3.0 / max(ease * (n - 1), 1.0))
    out = np.empty_like(values)
    out[0] = values[0]
    for i in range(1, n):
        out[i] = out[i - 1] + alpha * (values[i] - out[i - 1])
    return out

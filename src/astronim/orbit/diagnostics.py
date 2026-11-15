"""Diagnostics for a System (no manim dependency).

These helpers inspect a ``System`` and report on layout, motion
and the hierarchy, so a user can check that their system will render
sensibly before spending time rendering it.
"""

import numpy as np

from ..bodies import Body
from ..nodes import Switch
from .group import OrbitGroup, OrbitPlacement
from .kepler import TWO_PI

__all__ = ["check_layout", "check_motion", "tree_str"]


def _extent(system, node, s, t, act):
    """Extent of a subtree about its own barycentre (conservative).

    Uses the system's log map when it has one, so the result is in the
    same compressed units as the positions.

    Parameters
    ----------
    system : System
        The system.
    node : Node
        The subtree root.
    s : array_like
        Progress values.
    t : array_like
        Simulation times.
    act : array_like or None
        Active mask (unused, kept for signature compatibility).

    Returns
    -------
    ndarray
        The conservative extent.
    """
    if isinstance(node, Body):
        r = np.asarray(node.props["radius"](t), dtype=float)
        return np.asarray(system.log_map(r), dtype=float) if system.log_map is not None else r
    if isinstance(node, Switch):
        ext = [
            np.where(node.stage_active(i, t), _extent(system, st, s, t, act), 0.0) for i, st in enumerate(node.stages)
        ]
        return np.maximum.reduce(ext)
    if isinstance(node, OrbitGroup):
        el = system.mechanics_for(OrbitPlacement).elements(node, s, t)
        apo = el["a"] * (1.0 + el["e"])
        return np.maximum(
            el["wa"] * apo + _extent(system, node.a, s, t, act),
            el["wb"] * apo + _extent(system, node.b, s, t, act),
        )
    # Generic group: extent is the max over children of (child extent).
    ext = [_extent(system, c, s, t, act) for c in node.children()]
    return np.maximum.reduce(ext) if ext else np.zeros_like(s, dtype=float)


def check_layout(system, n: int = 2000, tol: float = 0.0, verbose: bool = True):
    """Warn where a group's orbit is too small for its children to clear each other.

    Parameters
    ----------
    system : System
        The system to check.
    n : int, optional
        Number of progress samples.
    tol : float, optional
        Minimum allowed clearance (in the units the system's positions use).
    verbose : bool, optional
        If True, print the issues.

    Returns
    -------
    list of str
        Human-readable issue descriptions.
    """
    s = np.linspace(0.0, 1.0, n)
    t = system.time_map(s)
    frame = system.evaluate(s)
    issues = []
    mech = system.mechanics_for(OrbitPlacement)
    for g in system.nodes_of(OrbitGroup):
        el = mech.elements(g, s, t)
        clear = el["a"] * (1.0 - el["e"]) - _extent(system, g.a, s, t, None) - _extent(system, g.b, s, t, None)
        m = frame.active[g]
        if not m.any():
            continue
        clear = np.where(m, clear, np.inf)
        i = int(np.argmin(clear))
        if clear[i] < tol:
            issues.append(f"{g.name}: children overlap by {-clear[i]:.3f} (worst at progress {s[i]:.3f}, t={t[i]:.4g})")
    if verbose:
        print("layout OK" if not issues else "\n".join(issues))
    return issues


def check_motion(system, run_time: float, fps: int = 30, max_rad_per_frame: float = 1.0, verbose: bool = True):
    """Report orbits per group and the fastest rotation per frame.

    The rotation measured is the true on-screen angular step of the relative
    orbit, so for an eccentric orbit it includes the speed-up at periapsis.
    Rotation above ~1 rad/frame looks like strobing/aliasing.

    Parameters
    ----------
    system : System
        The system to check.
    run_time : float
        Animation run time in seconds.
    fps : int, optional
        Frames per second.
    max_rad_per_frame : float, optional
        Threshold above which a group is flagged as too fast.
    verbose : bool, optional
        If True, print the report.

    Returns
    -------
    list of dict
        One row per group with keys ``group``, ``orbits``,
        ``max_rad_per_frame``, ``ok``.

    Notes
    -----
    Reduce ``gamma`` or the orbit count, or pick a faster-moving reference.
    """
    n = int(run_time * fps) + 1
    sub = 8  # sub-samples per frame, so large per-frame steps unwrap correctly
    s = np.linspace(0.0, 1.0, (n - 1) * sub + 1)
    rows = []
    mech = system.mechanics_for(OrbitPlacement)
    for g in system.nodes_of(OrbitGroup):
        phi = mech.k * np.interp(s[::sub], system.s_grid, mech._phase[g])
        theta = np.unwrap(mech.orbit_state(g, s)["theta"])[::sub]
        d = np.abs(np.diff(theta))
        worst = float(d.max()) if len(d) else 0.0
        rows.append(
            dict(group=g.name, orbits=float(phi[-1] / TWO_PI), max_rad_per_frame=worst, ok=worst <= max_rad_per_frame)
        )
    if verbose:
        for r in rows:
            flag = "" if r["ok"] else "   <-- too fast, will strobe"
            print(f"{r['group']:<28} {r['orbits']:9.1f} orbits   max {r['max_rad_per_frame']:.2f} rad/frame{flag}")
    return rows


def tree_str(system, s: float = 0.0) -> str:
    """Indented outline of the hierarchy with masses at progress ``s``.

    Parameters
    ----------
    system : System
        The system.
    s : float, optional
        Animation progress at which to evaluate masses.

    Returns
    -------
    str
        The indented tree outline.
    """
    t = float(system.time_map(s))
    lines = []

    def rec(node, depth):
        m = float(node.mass_at(t))
        extra = ""
        if isinstance(node, OrbitGroup):
            extra = f"  a={float(node.sep(t)):.4g} e={float(node.ecc(t)):.2f}"
        lines.append("  " * depth + f"{type(node).__name__} {node.name}  M={m:.4g}{extra}")
        for c in node.children():
            rec(c, depth + 1)

    rec(system.root, 0)
    return "\n".join(lines)

"""Generic diagnostics for a System (no manim dependency).

These helpers inspect a ``System`` and report on its hierarchy.  They
work for any phenomenon, because they only use the generic tree
protocol (``children()``, ``mass_at()``) — a phenomenon can add its own
extra detail by overriding :meth:`Node.describe`.

The orbit-specific checks (``check_layout``, ``check_motion``) live in
:mod:`astronim.orbit.diagnostics`, since they need to know about
semi-major axes and eccentricities.
"""

__all__ = ["tree_str"]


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
        extra = node.describe(t)
        lines.append("  " * depth + f"{type(node).__name__} {node.name}  M={m:.4g}{extra}")
        for c in node.children():
            rec(c, depth + 1)

    rec(system.root, 0)
    return "\n".join(lines)

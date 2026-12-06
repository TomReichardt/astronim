"""Generic diagnostics for a System (no manim dependency).

These helpers inspect a ``System`` and report on its hierarchy.  They work for
any phenomenon, because they only use the generic tree protocol
(``children()``, ``mass_at()``); a phenomenon can add detail by overriding
:meth:`Node.describe`.

The orbit-specific checks live in :mod:`astronim.orbit.diagnostics`, since they
need semi-major axes and eccentricities.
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

    def label(node):
        # A group is a plain ``Group``, so its type says nothing about what it
        # does; the placement's type does.  A composite placement shows its
        # leaves, so a released orbit reads as ``OrbitPlacement>Free``.
        placement = getattr(node, "placement", None)
        if placement is None:
            return type(node).__name__
        return f"{type(node).__name__}[{'>'.join(type(leaf).__name__ for leaf in placement.leaves())}]"

    def rec(node, depth):
        m = float(node.mass_at(t))
        extra = node.describe(t)
        lines.append("  " * depth + f"{label(node)} {node.name}  M={m:.4g}{extra}")
        for c in node.children():
            rec(c, depth + 1)

    rec(system.root, 0)
    return "\n".join(lines)

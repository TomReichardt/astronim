"""Different sub-trees in different eras (no manim dependency).

A :class:`Switch` is how the tree changes *topology*: a merger, a
disruption, a stage that appears.  It is deliberately separate from the
property machinery, because a 1-to-1 replacement is a property change and
belongs on the quantities, not on the tree.
"""

import numpy as np

from .base import Node
from .group import Group

__all__ = ["Switch"]


class Switch(Node):
    """Different sub-trees in different eras.

    ``stages[i]`` is shown for ``times[i-1] <= t < times[i]`` (simulation
    time).  All stages are placed at the same centre, so give them
    continuous total mass.

    Use this for events that change the *topology* of the tree -- a
    merger (two bodies become one) or a disruption (one becomes none).
    A 1-to-1 replacement is a property change, and belongs in the
    properties: give one body stepped quantities instead (see
    :meth:`Quantity.step` and :meth:`Quantity.then`).

    Parameters
    ----------
    stages : list of Node or None
        The sub-trees to show in each era.  ``None`` means "nothing is
        here in this era" and is replaced by an empty placeholder group,
        so a disruption is ``Switch([star, None], [t])``.
    times : list of float
        ``len(stages) - 1`` increasing switch times.
    name : str, optional
        Name for the switch.
    """

    def __init__(self, stages, times, name: str | None = None):
        super().__init__()
        self.stages = [Group((), name=f"{name or 'switch'}[{i}]") if s is None else s for i, s in enumerate(stages)]
        self.times = [float(x) for x in times]
        if len(self.times) != len(self.stages) - 1 or self.times != sorted(self.times):
            raise ValueError("need len(stages)-1 increasing switch times")
        self.name = name or "switch(" + "|".join(s.name for s in self.stages) + ")"

    def children(self):
        """Direct child nodes of this switch.

        Returns
        -------
        tuple of Node
            The stages.
        """
        return tuple(self.stages)

    def stage_active(self, i, t):
        """Whether stage ``i`` is active at time(s) ``t``.

        Parameters
        ----------
        i : int
            Stage index.
        t : array_like
            Simulation time(s).

        Returns
        -------
        ndarray of bool
            True where stage ``i`` is active.
        """
        lo = -np.inf if i == 0 else self.times[i - 1]
        hi = np.inf if i == len(self.stages) - 1 else self.times[i]
        return (t >= lo) & (t < hi)

    def mass_at(self, t):
        """Total mass of the active stage at time(s) ``t``.

        Parameters
        ----------
        t : array_like
            Simulation time(s).

        Returns
        -------
        ndarray
            Mass of whichever stage is active at each time.
        """
        t = np.asarray(t, dtype=float)
        conds = [self.stage_active(i, t) for i in range(len(self.stages))]
        return np.select(conds, [s.mass_at(t) for s in self.stages], default=0.0)

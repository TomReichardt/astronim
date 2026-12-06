"""Straight-line drift from a handed-over state (no manim dependency).

:class:`Free` is what a group does after its motion law ends: the survivors keep
the velocity they had at the handover and carry on in a straight line.  It knows
nothing about the placement before it -- a
:class:`~astronim.placements.then.Then` measures the state and passes it in.
"""

import numpy as np

from .base import Placement

__all__ = ["Free"]


class Free(Placement):
    """Straight-line motion from the state a ``Then`` hands over.

    The drift is relative to the group's centre, so a nested binary's survivor
    keeps the parent's motion and only its own centre drifts.  The group's own
    ``offset`` keeps applying after the release.

    Parameters
    ----------
    velocity : dict, optional
        Node -> ``(3,)`` velocity, overriding the handed-over one for those
        children only.  The unit is scene units per unit of screen progress
        ``s`` (the whole animation is ``s`` from 0 to 1), which is not a physical
        unit: it depends on the animation length and the time map.

    Raises
    ------
    RuntimeError
        At the first frame, if no ``Then`` handed it a starting state.
    """

    def __init__(self, velocity=None):
        self.velocity = dict(velocity or {})
        self._s0 = None
        self._state = None

    def begin(self, s0, state):
        """Accept the state the ``Then`` measured at the switch.

        Parameters
        ----------
        s0 : float
            Progress at which the handover happens.
        state : dict
            Node -> ``(position, velocity)``.
        """
        self._s0, self._state = s0, state

    def prepare(self, system, group):
        """Record the system and group, and forget any earlier handover.

        Parameters
        ----------
        system : System
            The system this placement belongs to.
        group : Group
            The group this placement positions.
        """
        super().prepare(system, group)
        self._s0 = self._state = None

    def layout(self, group, ctx):
        """Drift each child from its handed-over position.

        Parameters
        ----------
        group : Group
            The group whose children to place.
        ctx : PlacementContext
            The evaluation state, centred on this group's barycentre.

        Returns
        -------
        dict
            Node -> centre array, one entry per child.

        Raises
        ------
        RuntimeError
            If no ``Then`` handed over a starting state.
        """
        if self._state is None:
            raise RuntimeError("Free needs a then to hand it a starting state: use first.then(t, Free())")
        out = {}
        for child, (p0, v0) in self._state.items():
            v = np.asarray(self.velocity.get(child, v0), dtype=float)
            out[child] = ctx.c + p0 + v * (ctx.s - self._s0)[..., None]
        return out

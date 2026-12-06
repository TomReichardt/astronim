"""One placement until a time, another afterwards (no manim dependency).

A group's motion law can change part-way through an animation: an orbit ends and
the survivor drifts off in a straight line, say.  :class:`Then` is that change,
written the way a quantity changes::

    orbit = OrbitPlacement(1.2)
    binary = Group((donor, wd), placement=orbit.then(boom.t, Free()))

The second placement is told where the first left off, through its optional
:meth:`~astronim.placements.base.Placement.begin` hook, so it does not have to
know anything about the first.
"""

from dataclasses import replace

import numpy as np

from .base import Placement

__all__ = ["Then"]


class Then(Placement):
    """``first`` until simulation time ``t``, then ``second``.

    Both layouts are computed for every frame and blended with ``np.where``, so
    the placement that is not in force must stay finite outside its window.  At
    exactly ``t`` the second is in force, matching
    :meth:`~astronim.quantities.Quantity.then`.

    Parameters
    ----------
    first : Placement
        The placement in force before ``t``.
    t : float
        Simulation time of the handover.
    second : Placement
        The placement in force from ``t`` onwards.

    Raises
    ------
    ValueError
        If either placement has already been used in another ``Then``.
    """

    def __init__(self, first, t, second):
        for p in (first, second):
            if p._used:
                raise ValueError("a placement can only be used in one then")
            p._used = True
        self.first, self.second, self.t = first, second, float(t)
        self._begun = False
        self.set_window(-np.inf, np.inf)

    def set_window(self, lo, hi):
        """Narrow the window, splitting it between the two parts.

        Parameters
        ----------
        lo, hi : float
            Simulation-time bounds for the composite.
        """
        self.window = (lo, hi)
        self.first.set_window(lo, min(hi, self.t))
        self.second.set_window(max(lo, self.t), hi)

    def leaves(self):
        """The leaves of both parts, in order.

        Returns
        -------
        list of Placement
            The leaves.
        """
        return self.first.leaves() + self.second.leaves()

    def prepare(self, system, group):
        """Prepare both parts and reset the handover.

        Parameters
        ----------
        system : System
            The system this placement belongs to.
        group : Group
            The group this placement positions.

        Raises
        ------
        ValueError
            If the switch would happen at or before the first sample, where the
            handover has no room to measure a velocity.
        """
        super().prepare(system, group)
        self._begun = False
        self.first.prepare(system, group)
        self.second.prepare(system, group)
        if float(system.s_at(self.t)) < 1.0 / (len(system.s_grid) - 1):
            raise ValueError("then would switch at or before the first sample of the animation")

    def extent(self, system, t):
        """Both parts' lengths, so the auto-fit sees the orbit before the switch.

        Parameters
        ----------
        system : System
            The system being measured.
        t : ndarray
            Simulation-time values.

        Returns
        -------
        list of ndarray
            The first's lengths followed by the second's.
        """
        return self.first.extent(system, t) + self.second.extent(system, t)

    def describe(self, t) -> str:
        """Describe the first part that has anything to say.

        Parameters
        ----------
        t : float
            Simulation time to describe.

        Returns
        -------
        str
            The first part's description, or ``""``.
        """
        for leaf in self.leaves():
            describe = getattr(leaf, "describe", None)
            if describe is not None:
                text = describe(t)
                if text:
                    return text
        return ""

    def _begin(self, group, ctx):
        """Measure the state at the switch and hand it to the second placement.

        The probe points sit strictly before ``t``, so a mass or shape that
        changes at exactly ``t`` is read at its old value.
        """
        system = ctx.system
        s0 = float(system.s_at(self.t))
        h = 1e-3 / (len(system.s_grid) - 1)
        s = np.array([s0 - 2.0 * h, s0 - h])
        probe = replace(
            ctx,
            s=s,
            t=system.time_map(s),
            c=np.zeros((2, 3)),
            active=np.ones(2, dtype=bool),
        )
        lay = self.first.layout(group, probe)
        state = {c: (v[1] + (v[1] - v[0]), (v[1] - v[0]) / h) for c, v in lay.items()}
        self.second.begin(s0, state)

    def layout(self, group, ctx):
        """Blend the two layouts at the switch.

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
        ValueError
            If the two placements do not place the same children.
        """
        if not self._begun:
            self._begin(group, ctx)
            self._begun = True
        a, b = self.first.layout(group, ctx), self.second.layout(group, ctx)
        if a.keys() != b.keys():
            raise ValueError("both placements in a then must place the same children")
        after = (ctx.t >= self.t)[..., None]
        return {c: np.where(after, b[c], a[c]) for c in a}

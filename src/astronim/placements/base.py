"""The placement protocol: how a group arranges its children (no manim).

A :class:`Placement` is a strategy object.  A group owns one, and the group's
children are positioned by calling it once per evaluation.  That is the whole
contract: the tree stays generic, and a phenomenon supplies whatever
arrangement it needs.

Concrete placements live next to this module, one file each:

* :mod:`astronim.placements.table` -- :class:`TablePlacement`, offsets read
  from tabulated columns.
* :mod:`astronim.placements.concentric` -- :class:`ConcentricPlacement`, every
  child at the same centre.
* :mod:`astronim.placements.orbit` -- :class:`OrbitPlacement`, Kepler motion for
  two sub-trees.

Nothing here imports :mod:`astronim.nodes`.  A placement only ever calls
``group.children()``, so the two packages stay independent and a group can own a
placement without a cycle.
"""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ..systems.base import System

__all__ = ["Placement", "PlacementContext", "Then"]


class Placement:
    """Strategy that positions a group's children relative to the group.

    A placement is the *only* thing that knows how a group's children move, so
    it is also where any physics specific to that arrangement lives.  It may
    precompute global state in :meth:`prepare`, which
    :class:`~astronim.systems.base.System` calls once at build time.

    Three optional hooks let a placement take part in the animation-wide speed
    policy, and in the events that reshape what it positions, without
    :class:`~astronim.systems.base.System` having to know which placements care:

    * :meth:`set_speed` -- adopt the system's speed policy.
    * :meth:`set_rate` -- adopt the system's final rate constant.
    * :meth:`apply_responses` -- run the events registered on its nodes.

    All three default to doing nothing, so a placement that has no notion of
    rate (a table, a concentric stack) simply ignores them.

    A placement also has a *window*: the simulation-time interval in which it is
    in force.  It is ``(-inf, inf)`` unless a :class:`Then` narrows it, and only
    two things read it -- the orbit's phase accumulation and the orbit artists'
    visibility.
    """

    #: Simulation-time interval in which this placement is in force.
    window = (-np.inf, np.inf)
    #: Set when a ``Then`` adopts this placement, so it cannot be shared.
    _used = False

    def set_window(self, lo, hi):
        """Narrow the interval in which this placement is in force.

        Called by :class:`Then` when it is built, so
        the window is known before :meth:`prepare` and the rate is frozen.

        Parameters
        ----------
        lo, hi : float
            Simulation-time bounds, inclusive at ``lo`` and exclusive at ``hi``.
        """
        self.window = (lo, hi)

    def leaves(self):
        """The placements this one is made of.

        A plain placement is its own only leaf; a composite returns its parts.
        ``System`` prepares and rates the leaves, so a composite never has to
        forward those calls itself.

        Returns
        -------
        list of Placement
            The leaves, in order.
        """
        return [self]

    def then(self, t, other):
        """This placement until simulation time ``t``, then ``other``.

        Parameters
        ----------
        t : float
            Simulation time of the handover.
        other : Placement
            The placement in force from ``t`` onwards.

        Returns
        -------
        Then
            The composite placement.
        """
        return Then(self, t, other)

    def begin(self, s0, state):
        """Accept the state a ``Then`` hands over at the switch.

        Optional: a placement that needs to know where the previous one left off
        (a straight-line drift, say) overrides this.  The default ignores it.

        Parameters
        ----------
        s0 : float
            Progress at which the handover happens.
        state : dict
            Node -> ``(position, velocity)``, the position at ``s0`` and the
            velocity per unit progress.
        """

    def prepare(self, system, group):
        """Precompute anything that needs the whole system.

        Called once, after the tree is built and before the first evaluation.
        The base implementation just records the system and group; override it
        to add precomputation for motion that depends on an integral over the
        whole animation (an orbit's accumulated phase, say).

        Parameters
        ----------
        system : System
            The system this placement belongs to.
        group : Group
            The group this placement positions.
        """
        self.system = system
        self.group = group

    def set_speed(self, speed):
        """Adopt the system's speed policy.

        Called before :meth:`prepare`, so a placement that integrates a rate can
        use the policy while building its tables.  The default ignores it.

        Parameters
        ----------
        speed : speed policy
            The system-wide policy (see :mod:`astronim.systems.speed`).
        """

    def set_rate(self, k):
        """Adopt the system's final rate constant.

        Called after every placement has been prepared, because the constant may
        depend on all of their tables.  The default ignores it.

        Parameters
        ----------
        k : float
            The multiplier applied to the accumulated phase.
        """

    def default_rate(self, system):
        """This placement's own rate constant, when the system has no policy.

        Returns
        -------
        float or None
            The constant to use, or ``None`` if this placement has no notion of
            rate (the default).  ``System`` skips the placement entirely when
            this is ``None``.
        """
        return None

    def apply_responses(self):
        """Run the event responses registered on the nodes this prepares.

        Called once, after :meth:`set_rate`, because a response measures the
        phase it has to preserve against the final rate constant.  The default
        does nothing.
        """

    def layout(self, group, ctx):
        """Return where each of ``group``'s children sits.

        Parameters
        ----------
        group : Group
            The group whose children to place.
        ctx : PlacementContext
            The evaluation state, centred on this group's barycentre.

        Returns
        -------
        dict
            Node -> centre array, one entry per child, in
            ``group.children()`` order.  A centre excludes the child's own
            ``offset``, which :meth:`System._place` adds.
        """
        raise NotImplementedError

    def extent(self, system, t):
        """Lengths this placement spans, for the auto-fit.

        The camera has to know how big a system is before it can fit it to the
        frame, and a placement is the only thing that knows the scale of the
        motion it produces.  Returning the lengths here keeps
        :func:`~astronim.scale.system_extent` generic: it asks every placement in
        the tree rather than knowing about orbits.

        Parameters
        ----------
        system : System
            The system being measured (for its log map, if any).
        t : ndarray
            Simulation-time values.

        Returns
        -------
        list of ndarray
            One array per length, each broadcastable to ``t``'s shape.  Empty by
            default: a placement that does not move its children contributes no
            length of its own.
        """
        return []


@dataclass(frozen=True)
class PlacementContext:
    """Everything a placement needs to position one group's children.

    A placement is called once per group per evaluation, and it needs four
    things: the system (for its log map and speed), the progress and time arrays
    being evaluated, and the output dicts it fills in.  It also needs to know
    *where* the group sits and whether it is active.

    Passing those as eight positional arguments made every call site unreadable,
    so they travel together in this object instead.  A placement reads
    ``ctx.s``, ``ctx.t`` and ``ctx.c`` and returns a centre per child::

        def layout(self, group, ctx):
            a, b = group.children()
            return {a: ctx.c + offset_a, b: ctx.c - offset_b}

    ``pos`` and ``act`` are the system's output dicts, written by
    :meth:`System._place`.  A placement must not read or mutate them.

    Attributes
    ----------
    system : System
        The system being evaluated.
    s, t : ndarray
        Progress and simulation-time values.
    pos, act : dict
        Output dicts, filled in place by :meth:`System._place`.
    c : ndarray
        Position of the group's barycentre.
    active : ndarray
        Active mask for the group.
    """

    system: "System"
    s: np.ndarray
    t: np.ndarray
    pos: dict
    act: dict
    c: np.ndarray
    active: np.ndarray

    def at(self, centre, active=None):
        """A copy of this context centred on ``centre``.

        Parameters
        ----------
        centre : ndarray
            The new barycentre.
        active : ndarray, optional
            The new active mask (default: unchanged).

        Returns
        -------
        PlacementContext
            The shifted context.
        """
        return replace(self, c=centre, active=self.active if active is None else active)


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

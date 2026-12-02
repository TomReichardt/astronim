"""The placement protocol: how a group arranges its children (no manim).

A :class:`Placement` is a strategy object.  A group owns one, and the
group's children are positioned by calling it once per evaluation.  That
is the whole contract: the tree stays generic, and a phenomenon supplies
whatever arrangement it needs.

Concrete placements live next to this module, one file each:

* :mod:`astronim.placements.table` -- :class:`TablePlacement`, offsets
  read from tabulated columns.
* :mod:`astronim.placements.concentric` -- :class:`ConcentricPlacement`,
  every child at the same centre.
* :mod:`astronim.placements.orbit` -- :class:`OrbitPlacement`, Kepler
  motion for two sub-trees.

Nothing here imports :mod:`astronim.nodes`.  A placement only ever calls
``group.children()`` and ``ctx.place(...)``, so the two packages stay
independent and a group can own a placement without a cycle.
"""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ..systems.base import System

__all__ = ["Placement", "PlacementContext"]


class Placement:
    """Strategy that positions a group's children relative to the group.

    A :class:`Placement` encapsulates *how* a group's children are
    arranged and moved.  Concrete placements (e.g.
    :class:`~astronim.placements.orbit.OrbitPlacement`,
    :class:`~astronim.placements.concentric.ConcentricPlacement`)
    implement :meth:`place`.

    A placement is the *only* thing that knows how a group's children
    move, so it is also where any physics specific to that arrangement
    lives.  It may precompute global state in :meth:`prepare`, which
    :class:`~astronim.systems.base.System` calls once at build time.

    Three optional hooks let a placement take part in the animation-wide
    speed policy, and in the events that reshape what it positions,
    without :class:`~astronim.systems.base.System` having to know which
    placements care:

    * :meth:`set_speed` -- adopt the system's speed policy.
    * :meth:`set_rate` -- adopt the system's final rate constant.
    * :meth:`apply_responses` -- run the events registered on its nodes.

    All three default to doing nothing, so a placement that has no notion
    of rate (a table, a concentric stack) simply ignores them.
    """

    def prepare(self, system, group):
        """Precompute anything that needs the whole system.

        Called once, after the tree is built and before the first
        evaluation.  The base implementation just records the system and
        group, which is what most placements need; override it to add
        precomputation for motion that depends on an integral over the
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

        Called before :meth:`prepare`, so a placement that integrates a
        rate can use the policy while building its tables.  The default
        ignores it.

        Parameters
        ----------
        speed : speed policy
            The system-wide policy (see :mod:`astronim.orbit.speed`).
        """

    def set_rate(self, k):
        """Adopt the system's final rate constant.

        Called after every placement has been prepared, because the
        constant may depend on all of their tables.  The default ignores
        it.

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
            The constant to use, or ``None`` if this placement has no
            notion of rate (the default).  ``System`` skips the
            placement entirely when this is ``None``.
        """
        return None

    def apply_responses(self):
        """Run the event responses registered on the nodes this prepares.

        Called once, after :meth:`set_rate`, because a response measures
        the phase it has to preserve against the final rate constant.
        The default does nothing.
        """

    def place(self, group, ctx):
        """Place ``group``'s children.

        Parameters
        ----------
        group : Group
            The group whose children to place.
        ctx : PlacementContext
            The evaluation state, centred on this group's barycentre.
            Call ``ctx.place(child, centre)`` to recurse.
        """
        raise NotImplementedError

    def extent(self, system, t):
        """Lengths this placement spans, for the auto-fit.

        The camera has to know how big a system is before it can fit it
        to the frame, and a placement is the only thing that knows the
        scale of the motion it produces.  Returning the lengths here
        keeps :func:`~astronim.scale.system_extent` generic: it asks every
        placement in the tree rather than knowing about orbits.

        Parameters
        ----------
        system : System
            The system being measured (for its log map, if any).
        t : ndarray
            Simulation-time values.

        Returns
        -------
        list of ndarray
            One array per length, each broadcastable to ``t``'s shape.
            Empty by default: a placement that does not move its children
            contributes no length of its own.
        """
        return []


@dataclass(frozen=True)
class PlacementContext:
    """Everything a placement needs to position one group's children.

    A placement is called once per group per evaluation, and it needs
    four things: the system (for its log map and speed), the progress and
    time arrays being evaluated, and the output dicts it fills in.  It
    also needs to know *where* the group sits and whether it is active.

    Passing those as eight positional arguments made every call site
    unreadable, so they travel together in this object instead.  A
    placement reads ``ctx.s``, ``ctx.t``, ``ctx.c`` and calls
    :meth:`place` to recurse into a child::

        def place(self, group, ctx):
            a, b = group.children()
            ctx.place(a, ctx.c + offset_a)
            ctx.place(b, ctx.c - offset_b)

    ``pos`` and ``act`` are the system's output dicts.  A placement does
    not normally touch them -- :meth:`place` writes into them -- but they
    are here so a placement that needs to read a sibling's already-placed
    position can do so.

    Attributes
    ----------
    system : System
        The system being evaluated.
    s, t : ndarray
        Progress and simulation-time values.
    pos, act : dict
        Output dicts, filled in place by :meth:`place`.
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

    def place(self, node, centre, active=None):
        """Place ``node`` and its subtree at ``centre``.

        This is the recursion callback a placement uses for its children;
        it is the only way a placement should reach back into the system.

        Parameters
        ----------
        node : Node
            The child to place.
        centre : ndarray
            Position of the child's barycentre.
        active : ndarray, optional
            Active mask for the child (default: the parent's).
        """
        self.system._place(node, self.at(centre, active))

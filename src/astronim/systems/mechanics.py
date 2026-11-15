"""Mechanics: pluggable physics attached to a System (no manim dependency).

A :class:`Mechanics` provides the *global* physics that the tree needs
but that no single node can know on its own — for example, how fast the
whole scene runs (the orbital phase accumulation depends on the TimeMap,
the speed policy and G, which are properties of the whole animation,
not of one orbit).

``System`` holds a dict of ``Mechanics`` keyed by the placement type
they serve (e.g. ``{OrbitPlacement: OrbitMechanics}``).  Placements and
the render layer pull what they need from ``system.mechanics``.  This
keeps ``System`` generic: you can mix orbiting and non-orbiting
objects, and add a new physics (an asteroid belt, a mass-transfer
stream, ...) by writing a new ``Mechanics`` and registering it — no new
``System`` subclass needed.

``System`` auto-detects the mechanics it needs from the placement types
present in the tree, using the :data:`PLACEMENT_MECHANICS` registry.
Users can also supply mechanics explicitly.
"""

__all__ = ["Mechanics", "PLACEMENT_MECHANICS", "for_placement"]


class Mechanics:
    """Base class for pluggable physics attached to a ``System``.

    Subclasses implement the specific physics (e.g.
    :class:`~astronim.orbit.mechanics.OrbitMechanics` for Kepler
    motion).  ``System`` holds a dict of these keyed by placement type;
    placements and the render layer query them through
    ``system.mechanics``.
    """

    #: The placement type this mechanics serves (subclasses set this).
    placement_type = None

    def attach(self, system):
        """Called once when this mechanics is attached to ``system``.

        Subclasses can use this to precompute global state (e.g. the
        orbital phase grid) that depends on the system's time map, speed
        policy and sample grid.

        Parameters
        ----------
        system : System
            The system this mechanics is attached to.
        """
        return


#: Registry mapping a Placement type to the Mechanics that serves it.
#: ``System`` uses this to auto-detect which mechanics it needs from the
#: placement types present in the tree.  Users can add their own
#: entries to support new placements.
PLACEMENT_MECHANICS = {}


def for_placement(placement):
    """Return the default ``Mechanics`` class for a placement type.

    Parameters
    ----------
    placement : type
        A ``Placement`` subclass.

    Returns
    -------
    type or None
        The ``Mechanics`` subclass registered for ``placement``, or None
        if none is registered.
    """
    return PLACEMENT_MECHANICS.get(placement)

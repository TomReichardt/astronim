# Export rule: everything in ``__all__`` is also importable from ``astronim``.
"""Process events: things that happen *to* a system over an interval.

An event owns one physical process and supplies everything that process
implies:

* the **quantities** it changes (a donor's mass, a star's remnant mass),
* the **rate** at which it happens, recovered from those quantities.

Declared once, the process cannot disagree with itself.

Constructing an event changes nothing.  :class:`~astronim.systems.base.System`
applies it once, before anything reads a quantity, and the edit is recorded on
the node it touched.  An event edits *nodes*; it does not know about orbits.
What an orbit does about it is a separate choice, registered with
``node.respond_to(event, fn)`` -- see
:func:`~astronim.placements.orbit.mass_loss`.

How an event *looks* is not its business either: ``DEFAULT_KINDS`` in
``astronim.render`` maps each event class to the artists that draw it.

Events are deliberately *not* a serialisation format: they are ordinary objects
with ordinary constructors, so they compose without a schema in the way.

Modules
-------
base
    :class:`Event` -- the shared shape: a name, an interval, a progress curve,
    a rate, and one edit.
transfer
    :class:`MassTransfer` -- Roche-lobe overflow between two stars.
supernova
    :class:`Supernova` -- an instantaneous mass loss.

See Also
--------
astronim.quantities.Quantity.ramp
    The cumulative shape most events are built from.
astronim.quantities.Quantity.rate
    How an event recovers its rate from the quantities it changed.
astronim.placements.orbit.mass_loss
    The orbit's response to a supernova.
"""

from .base import Event
from .supernova import Supernova
from .transfer import MassTransfer

__all__ = ["Event", "MassTransfer", "Supernova"]

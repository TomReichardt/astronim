"""Process events: things that happen *to* a system over an interval.

An event is a plain Python object that owns one physical process and
supplies everything that process implies:

* the **quantities** it changes (a donor's mass, an orbit's separation),
* the **rate** at which it happens, recovered from those quantities.

That way the process is declared once and cannot disagree with itself.
Before this package, ``examples/mass_transfer.py`` had to build the ramp,
derive the rate, and then pass the same three arguments to three
different artists -- five places that all had to agree about the same
episode.

How an event *looks* is not its business: ``DEFAULT_KINDS`` in
``astronim.render`` maps each event class to the artists that draw it,
so this package stays free of manim.

Events are deliberately *not* a serialisation format.  They are ordinary
objects with ordinary constructors, so they compose with the rest of the
library (and with each other) without a schema in the way.

Modules
-------
base
    :class:`Event` -- the shared shape: a name, an interval, a progress
    curve, and a rate.
transfer
    :class:`MassTransfer` -- Roche-lobe overflow between two stars.
supernova
    :class:`Supernova` -- an instantaneous mass loss and the orbit's
    response to it.

See Also
--------
astronim.quantities.Quantity.ramp
    The cumulative shape most events are built from.
astronim.quantities.Quantity.rate
    How an event recovers its rate from the quantities it changed.
"""

from .base import Event
from .supernova import Supernova
from .transfer import MassTransfer

__all__ = ["Event", "MassTransfer", "Supernova"]

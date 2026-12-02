"""Roche-lobe overflow from a donor onto an accretor (no manim).

The episode is declared once and everything else is derived from it: the
two mass histories and the transfer rate.  The stream, the particles
riding it and the disk it settles into are built from those by
``DEFAULT_KINDS``, so they cannot disagree with the masses.
"""

from ..quantities import Quantity
from .base import Event

__all__ = ["MassTransfer"]


class MassTransfer(Event):
    """Roche-lobe overflow from a donor onto an accretor.

    Declares the episode once and derives everything from it: the two
    mass histories and the transfer rate.  The render layer builds the
    stream, the particles riding it and the disk it settles into from
    those, so they cannot disagree with the masses.

    The mass histories are **composed** with whatever the stars already
    had, not written over them, so several episodes can follow one
    another (or overlap) and each picks up where the last left off.

    Parameters
    ----------
    donor : Body
        The star losing mass.
    accretor : Body
        The star gaining it.
    start, stop : float
        Simulation times the episode begins and ends.
    amount : float or Quantity
        Mass transferred, in the system's mass unit.  A float is spread
        evenly over the episode.  A :class:`~astronim.quantities.Quantity`
        is the *cumulative* mass transferred as a function of time, which
        is how you get a rate that varies -- build it with
        :meth:`Quantity.ramp`, :meth:`Quantity.interp` or any other
        shape, and the rate is recovered from it.
    ease : str, optional
        Interpolation kind for the progress curve (float ``amount`` only).
    name : str, optional
        Name for the event.  Defaults to
        ``"MassTransfer(<donor> -> <accretor>)"``.

    Attributes
    ----------
    donor, accretor : Body
        The two stars.
    amount : Quantity
        Cumulative mass transferred, 0 -> ``amount``.
    done : Quantity
        Cumulative fraction transferred, 0 -> 1.
    rate : Quantity
        Transfer rate (mass per unit simulation time), negative because
        the donor is losing mass.  It comes from this episode alone, so
        two episodes do not contaminate each other.
    """

    def __init__(self, donor, accretor, *, start, stop, amount, ease: str = "smooth", name=None):
        super().__init__(
            start,
            stop,
            ease=ease,
            name=name or f"MassTransfer({donor.name} -> {accretor.name})",
        )
        self.donor, self.accretor = donor, accretor

        # ``amount`` is either a total (spread over the episode) or a
        # cumulative history.  Either way it becomes a Quantity, so the
        # rest of the class only deals with one kind of thing.
        if isinstance(amount, Quantity):
            self.amount = amount
        else:
            total = float(amount)
            if total <= 0:
                raise ValueError("amount must be positive")
            self.amount = total * self.done

        #: Transfer rate, recovered from this episode's own history rather
        #: than from the donor's whole mass, so a second episode does not
        #: inherit the first one's rate.
        self.rate = -1.0 * self.amount.rate(name="mdot")

    def __repr__(self):
        return f"MassTransfer({self.donor.name} -> {self.accretor.name}, start={self.start:g}, stop={self.stop:g})"

    def _apply(self):
        # Compose with the existing histories rather than replacing them,
        # so a second episode starts from wherever the first left off.
        self.donor.update("mass", lambda q: q - self.amount, source=self)
        self.accretor.update("mass", lambda q: q + self.amount, source=self)

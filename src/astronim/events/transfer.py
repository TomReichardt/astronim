"""Roche-lobe overflow from a donor onto an accretor (no manim).

The episode is declared once; the two mass histories, the transfer rate and the
artists that draw them are all derived from it.
"""

from ..quantities import Quantity
from .base import Event

__all__ = ["MassTransfer"]


class MassTransfer(Event):
    """Roche-lobe overflow from a donor onto an accretor.

    Declares the episode once and derives the mass histories and transfer rate
    from it, so the artists cannot disagree with the masses.

    Mass histories are **composed**, not overwritten, so episodes can follow one
    another or overlap.

    Parameters
    ----------
    donor : Body
        The star losing mass.
    accretor : Body
        The star gaining it.
    start, stop : float
        Simulation times the episode begins and ends.
    amount : float or Quantity
        Mass transferred, in the system's mass unit.  A float is spread evenly
        over the episode; a :class:`~astronim.quantities.Quantity` is the
        *cumulative* mass over time, and the rate is recovered from it.
    ease : str, optional
        Interpolation kind for the progress curve (float ``amount`` only).
    name : str, optional
        Defaults to ``"MassTransfer(<donor> -> <accretor>)"``.

    Attributes
    ----------
    donor, accretor : Body
        The two stars.
    amount : Quantity
        Cumulative mass transferred, 0 -> ``amount``.
    done : Quantity
        Cumulative fraction transferred, 0 -> 1.
    rate : Quantity
        Transfer rate (mass per unit simulation time), negative because the
        donor loses mass.  Derived from this episode alone.
    """

    def __init__(self, donor, accretor, *, start, stop, amount, ease: str = "smooth", name=None):
        super().__init__(
            start,
            stop,
            ease=ease,
            name=name or f"MassTransfer({donor.name} -> {accretor.name})",
        )
        self.donor, self.accretor = donor, accretor

        # A total or a history; either way it becomes a Quantity.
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
        # Compose, so a second episode starts where the first left off.
        self.donor.update("mass", lambda q: q - self.amount, source=self)
        self.accretor.update("mass", lambda q: q + self.amount, source=self)

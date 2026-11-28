"""Roche-lobe overflow from a donor onto an accretor (no manim).

The episode is declared once and everything else is derived from it: the
two mass histories, the transfer rate, and the artists that draw the
stream, the particles riding it, and the disk it settles into.
"""

from ..quantities import Quantity, as_quantity
from .base import Event

__all__ = ["MassTransfer"]


class MassTransfer(Event):
    """Roche-lobe overflow from a donor onto an accretor.

    Declares the episode once and derives everything from it: the two
    mass histories, the transfer rate, and the artists that draw the
    stream, the particles riding it, and the disk it settles into.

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
    sep : tuple of float, optional
        ``(initial, final)`` orbital separation.  When given, the
        separation is widened linearly in the transferred fraction, which
        is the qualitative behaviour of conservative transfer onto the
        lighter star.  When omitted, the orbit is left alone.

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
        the donor is losing mass.
    sep : Quantity or None
        The separation history, if one was requested.

    Examples
    --------
    >>> from astronim import Body, MassTransfer
    >>> donor, accretor = Body("donor", 1.5), Body("accretor", 1.0)
    >>> transfer = MassTransfer(donor, accretor, start=3.0, stop=7.0, amount=0.5)
    >>> float(donor.mass_at(0.0)), float(donor.mass_at(10.0))
    (1.5, 1.0)

    Two episodes in sequence, the second faster than the first:

    >>> from astronim import Quantity
    >>> first = MassTransfer(donor, accretor, start=0.0, stop=4.0, amount=0.2)
    >>> second = MassTransfer(donor, accretor, start=6.0, stop=7.0, amount=0.3)
    >>> float(donor.mass_at(10.0))
    1.0
    """

    def __init__(self, donor, accretor, *, start, stop, amount, ease: str = "smooth", sep=None):
        super().__init__(start, stop, ease=ease)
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

        # Compose with the existing histories rather than replacing them,
        # so a second episode starts from wherever the first left off.
        donor.set("mass", as_quantity(donor.props["mass"]) - self.amount)
        accretor.set("mass", as_quantity(accretor.props["mass"]) + self.amount)

        #: Transfer rate, recovered from the donor's history rather than
        #: written out by hand -- so it is always consistent with it.
        self.rate = donor.props["mass"].rate(name="mdot")

        #: Separation history, if the caller asked for one.
        self.sep = None if sep is None else float(sep[0]) + (float(sep[1]) - float(sep[0])) * self.done

    def __repr__(self):
        return f"MassTransfer({self.donor.name} -> {self.accretor.name}, start={self.start:g}, stop={self.stop:g})"

    def build_artists(self):
        """The artists that draw the transfer.

        Returns
        -------
        list of Artist
            A :class:`~astronim.render.StreamArtist`, a
            :class:`~astronim.render.StreamParticlesArtist` and an
            :class:`~astronim.render.AccretionDiskArtist`, in draw order.
        """
        from ..render.artists import AccretionDiskArtist, StreamArtist, StreamParticlesArtist

        return [
            StreamArtist(self.donor, self.accretor, self.rate),
            StreamParticlesArtist(self.donor, self.accretor, self.rate),
            AccretionDiskArtist(self.donor, self.accretor, self.rate, color="#ffb347"),
        ]

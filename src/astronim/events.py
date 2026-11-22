"""Process events: things that happen *to* a system over an interval.

An event is a plain Python object that owns one physical process and
supplies everything that process implies:

* the **quantities** it changes (a donor's mass, an orbit's separation),
* the **rate** at which it happens, recovered from those quantities,
* the **artists** that draw it (a stream, particles, a disk).

That way the process is declared once and cannot disagree with itself.
Before this module, ``examples/mass_transfer.py`` had to build the ramp,
derive the rate, and then pass the same three arguments to three
different artists -- five places that all had to agree about the same
episode.

Events are deliberately *not* a serialisation format.  They are ordinary
objects with ordinary constructors, so they compose with the rest of the
library (and with each other) without a schema in the way.

See Also
--------
astronim.quantities.Quantity.ramp
    The cumulative shape most events are built from.
astronim.quantities.Quantity.rate
    How an event recovers its rate from the quantities it changed.
"""

import numpy as np

from .quantities import Quantity, as_quantity

__all__ = ["Event", "MassTransfer"]


class Event:
    """Base class for a process that happens over an interval.

    Subclasses supply :attr:`start`, :attr:`stop`, :attr:`done` and
    :meth:`artists`.  The base class provides the shared shape: a
    cumulative progress curve, a rate recovered from it, and a
    :meth:`window` that says whether the event is happening at a given
    time.

    Parameters
    ----------
    start : float
        Simulation time the event begins.
    stop : float
        Simulation time the event ends.
    ease : str, optional
        Interpolation kind for the progress curve (see
        :meth:`Quantity.ramp`).  Defaults to ``"smooth"``.
    """

    def __init__(self, start, stop, *, ease: str = "smooth"):
        start, stop = float(start), float(stop)
        if not stop > start:
            raise ValueError("stop must be greater than start")
        self.start, self.stop = start, stop
        self.ease = ease
        #: Cumulative progress: 0 before :attr:`start`, 1 from
        #: :attr:`stop` onwards.
        self.done = Quantity.ramp(start, stop, 0.0, 1.0, ease=ease, name="done")

    def __repr__(self):
        return f"{type(self).__name__}(start={self.start:g}, stop={self.stop:g})"

    @property
    def duration(self) -> float:
        """Length of the event in simulation time."""
        return self.stop - self.start

    def active_at(self, t):
        """Whether the event is happening at time(s) ``t``.

        Parameters
        ----------
        t : array_like
            Simulation time(s).

        Returns
        -------
        ndarray of bool
            True inside ``[start, stop)``.
        """
        t = np.asarray(t, dtype=float)
        return (t >= self.start) & (t < self.stop)

    def window(self, *, fade: float = 0.0, ease: str = "smooth") -> Quantity:
        """A gate that is 1 during the event and 0 outside it.

        Multiply it into any quantity to switch that quantity on for the
        episode.  Unlike :attr:`done` it returns to 0 afterwards, so it
        is the right shape for a *rate* or a *visibility*, not for a
        cumulative change.

        Parameters
        ----------
        fade : float, optional
            Fraction of the event spent easing in and out.
        ease : str, optional
            Easing kind for the fade.

        Returns
        -------
        Quantity
            The gate.
        """
        return Quantity.window(self.start, self.stop, fade=fade, ease=ease, name="window")

    def artists(self, *args, **kwargs):
        """Artists that draw this event.

        Parameters
        ----------
        *args, **kwargs
            Event-specific.

        Returns
        -------
        list of Artist
            The artists, in draw order.
        """
        return []


class MassTransfer(Event):
    """Roche-lobe overflow from a donor onto an accretor.

    Declares the episode once and derives everything from it: the two
    mass histories, the transfer rate, and the artists that draw the
    stream, the particles riding it, and the disk it settles into.

    Parameters
    ----------
    donor : Body
        The star losing mass.
    accretor : Body
        The star gaining it.
    start, stop : float
        Simulation times the episode begins and ends.
    amount : float
        Mass transferred, in the system's mass unit (positive).
    ease : str, optional
        Interpolation kind for the progress curve.
    sep : tuple of float, optional
        ``(initial, final)`` orbital separation.  When given, the
        separation is widened linearly in the transferred fraction, which
        is the qualitative behaviour of conservative transfer onto the
        lighter star.  When omitted, the orbit is left alone.

    Attributes
    ----------
    donor, accretor : Body
        The two stars.
    amount : float
        Mass transferred.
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
    """

    def __init__(self, donor, accretor, *, start, stop, amount, ease: str = "smooth", sep=None):
        super().__init__(start, stop, ease=ease)
        amount = float(amount)
        if amount <= 0:
            raise ValueError("amount must be positive")
        self.donor, self.accretor = donor, accretor
        self.amount = amount

        # The two mass histories are defined together, so they cannot
        # disagree about how much mass moved.
        m_donor = as_quantity(donor.props["mass"])(start)
        m_accretor = as_quantity(accretor.props["mass"])(start)
        donor.set("mass", m_donor - amount * self.done)
        accretor.set("mass", m_accretor + amount * self.done)

        #: Transfer rate, recovered from the donor's history rather than
        #: written out by hand -- so it is always consistent with it.
        self.rate = donor.props["mass"].rate(name="mdot")

        #: Separation history, if the caller asked for one.
        self.sep = None if sep is None else float(sep[0]) + (float(sep[1]) - float(sep[0])) * self.done

    def __repr__(self):
        return (
            f"MassTransfer({self.donor.name} -> {self.accretor.name}, "
            f"start={self.start:g}, stop={self.stop:g}, amount={self.amount:g})"
        )

    def artists(
        self,
        *,
        stream=True,
        particles=True,
        disk=True,
        color="#ffcf7a",
        disk_color="#ffb347",
        z_index=-1,
        stream_kwargs=None,
        particle_kwargs=None,
        disk_kwargs=None,
    ):
        """The artists that draw the transfer.

        The three artists take different options, so each gets its own
        keyword dict rather than sharing one -- a shared dict would break
        as soon as one artist gained an option the others did not have.

        Parameters
        ----------
        stream, particles, disk : bool, optional
            Which pieces to include.  All default to True.
        color : str or tuple, optional
            Colour of the stream and its particles.
        disk_color : str or tuple, optional
            Colour of the accretion disk.
        z_index : int, optional
            Draw order for the event artists (they sit behind the stars).
        stream_kwargs, particle_kwargs, disk_kwargs : dict, optional
            Extra keyword arguments for each artist.

        Returns
        -------
        list of Artist
            The artists, in draw order.
        """
        from .render.artists import AccretionDiskArtist, StreamArtist, StreamParticlesArtist

        out = []
        if stream:
            out.append(
                StreamArtist(
                    self.donor,
                    self.accretor,
                    self.rate,
                    color=color,
                    z_index=z_index,
                    **(stream_kwargs or {}),
                )
            )
        if particles:
            out.append(
                StreamParticlesArtist(
                    self.donor,
                    self.accretor,
                    self.rate,
                    color=color,
                    z_index=z_index,
                    **(particle_kwargs or {}),
                )
            )
        if disk:
            out.append(
                AccretionDiskArtist(
                    self.donor,
                    self.accretor,
                    self.rate,
                    color=disk_color,
                    z_index=z_index,
                    **(disk_kwargs or {}),
                )
            )
        return out

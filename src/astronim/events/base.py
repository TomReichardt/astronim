"""The event protocol: an interval, a progress curve, and artists (no manim).

An :class:`Event` is the shared shape every process has: it starts, it
stops, it has a cumulative progress curve, and it draws itself.  The
subclasses in the sibling modules supply the physics.
"""

import numpy as np

from ..nodes.base import ArtistOwner
from ..quantities import Quantity

__all__ = ["Event"]


class Event(ArtistOwner):
    """Base class for a process that happens over an interval.

    Subclasses supply :attr:`start`, :attr:`stop`, :attr:`done` and
    :meth:`build_artists`.  The base class provides the shared shape: a
    cumulative progress curve, a rate recovered from it, a
    :meth:`window` that says whether the event is happening at a given
    time, and the artist protocol it shares with :class:`~astronim.nodes.Node`.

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
        super().__init__()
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

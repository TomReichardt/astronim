"""The event protocol: an interval and a progress curve (no manim).

An :class:`Event` is the shared shape every process has: it starts, it
stops, and it has a cumulative progress curve.  The subclasses in the
sibling modules supply the physics.

An event does not know how it looks.  That lives in the render layer's
registry (:data:`~astronim.render.defaults.DEFAULT_KINDS`), keyed by
type, so an event stays free of manim and a new look is a table entry
rather than a method.
"""

import numpy as np

from ..quantities import Quantity

__all__ = ["Event"]


class Event:
    """Base class for a process that happens over an interval.

    Subclasses supply :attr:`start`, :attr:`stop`, :attr:`done` and
    :attr:`name`.  The base class provides the shared shape: a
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

    name: str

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

    def attach(self, system):
        """Hook for events that need the assembled system.

        Called once by :class:`~astronim.systems.base.System` after every
        placement is prepared, so an event can read the pre-event orbit
        and rewrite the quantities it needs to.  The default does
        nothing.

        Parameters
        ----------
        system : System
            The system the event belongs to.
        """

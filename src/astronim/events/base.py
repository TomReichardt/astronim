"""The event protocol: an interval, a progress curve, and one edit (no manim).

An :class:`Event` starts, stops, has a cumulative progress curve, and edits the
tree exactly once.  Subclasses supply the physics.

An event does not know how it looks: that lives in the render layer's registry
(:data:`~astronim.render.defaults.DEFAULT_KINDS`), keyed by type.
"""

import numpy as np

from ..quantities import Quantity

__all__ = ["Event"]


class Event:
    """Base class for a process that happens over an interval.

    Subclasses supply :meth:`_apply`, the edit they make to the tree.  The base
    class provides the progress curve, the rate recovered from it, and
    :meth:`window`.

    Constructing an event changes nothing: :meth:`apply` makes the edit once,
    before anything reads a quantity.

    Parameters
    ----------
    start : float
        Simulation time the event begins.
    stop : float, optional
        Simulation time the event ends.  ``None`` (default) means an instant,
        modelled as a short interval so the progress curve still has a shape.
    name : str, optional
        Defaults to the class name.
    ease : str, optional
        Interpolation kind for the progress curve (see :meth:`Quantity.ramp`).
        Defaults to ``"smooth"``.
    """

    name: str

    def __init__(self, start, stop=None, *, name=None, ease: str = "smooth"):
        super().__init__()
        start = float(start)
        if stop is None:
            # An instant still needs a non-zero width for ``ramp``.
            stop = start + 1e-6 * max(abs(start), 1.0)
        stop = float(stop)
        if not stop > start:
            raise ValueError("stop must be greater than start")
        self.start, self.stop = start, stop
        self.ease = ease
        self.name = name or type(self).__name__
        self._applied = False
        #: Cumulative progress: 0 before :attr:`start`, 1 from
        #: :attr:`stop` onwards.
        self.done = Quantity.ramp(start, stop, 0.0, 1.0, ease=ease, name="done")

    @property
    def t(self):
        """Simulation time of the event (its start)."""
        return self.start

    def __repr__(self):
        return f"{type(self).__name__}(start={self.start:g}, stop={self.stop:g})"

    def apply(self):
        """Apply this event's effect to the tree, once.

        Raises
        ------
        ValueError
            If the event has already been applied.  Applying it twice would
            double its effect.
        """
        if self._applied:
            raise ValueError(f"{self!r} was already applied")
        self._applied = True
        self._apply()

    def _apply(self):
        """Edit the tree.  The subclass hook; the default does nothing."""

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
        episode.  Unlike :attr:`done` it returns to 0 afterwards, so it suits a
        *rate* or a *visibility*, not a cumulative change.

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

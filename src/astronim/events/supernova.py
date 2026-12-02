"""An instantaneous mass loss (no manim).

A supernova is a mass step and nothing else.  What the *orbit* does about
it is a separate decision, made in the user's script with
``group.respond_to(boom, mass_loss)`` -- see
:func:`~astronim.placements.orbit.mass_loss`.  Keeping the two apart is
what lets a lone star explode without an orbit, and lets a binary choose
a different response without subclassing the event.
"""

from ..quantities import as_quantity
from .base import Event

__all__ = ["Supernova"]


class Supernova(Event):
    """A star loses mass in an instant.

    The event only edits the star's quantities.  It does not know about
    orbits: to keep a binary's bodies in place when the mass drops, also
    register the orbit's response::

        boom = Supernova(star, t=10.0, mass=1.4)
        binary = OrbitGroup(star, companion, sep=3.0).respond_to(boom, mass_loss)

    A lone star needs no response; the mass simply steps.

    Parameters
    ----------
    star : Body
        The star that explodes.
    t : float
        Simulation time of the explosion.
    mass : float
        Mass remaining afterwards, in the system's mass unit.
    remnant : dict, optional
        Other properties to set at the same instant, e.g.
        ``{"radius": 1e-5}``.  Each is stepped with
        :meth:`Quantity.then`, like the mass.
    name : str, optional
        Name for the event.  Defaults to ``"Supernova(<star> at t=<t>)"``.

    Attributes
    ----------
    star : Body
        The star that explodes.
    mass : float
        Remaining mass.
    remnant : dict
        The other properties set at the explosion.
    mass_before : float or None
        The star's mass just before the step.  Filled in by
        :meth:`_apply`, so an orbit response can read it.
    """

    def __init__(self, star, *, t, mass, remnant=None, name=None):
        super().__init__(t, name=name or f"Supernova({star.name} at t={float(t):g})", ease="linear")
        self.star = star
        self.mass = float(mass)
        self.remnant = dict(remnant or {})
        self.mass_before = None

    def __repr__(self):
        return f"Supernova({self.star.name} at t={self.t:g}, mass={self.mass:g})"

    def _apply(self):
        # Read the mass before this event's own step, so a second event
        # at the same time sees the value this one started from.
        self.mass_before = float(as_quantity(self.star.props["mass"])(self.t))
        if not self.mass < self.mass_before:
            raise ValueError("mass must be less than the star's mass at t")
        for key, value in {"mass": self.mass, **self.remnant}.items():
            self.star.update(key, lambda q, v=value: q.then(self.t, v), source=self)

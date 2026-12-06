"""An instantaneous mass loss (no manim).

A supernova is a mass step and nothing else.  What the *orbit* does about it is
a separate decision, made in the user's script with
``group.respond_to(boom, mass_loss)`` -- see
:func:`~astronim.placements.orbit.mass_loss`.  Keeping the two apart lets a
lone star explode without an orbit, and lets a binary choose a different
response without subclassing the event.
"""

from ..quantities import as_quantity
from .base import Event

__all__ = ["Supernova"]

#: Properties stepped to zero when nothing remains.  ``opacity`` is what makes a
#: body visible, so it has to go with the mass and the radius.
_GONE = ("mass", "radius", "opacity")


class Supernova(Event):
    """A star loses mass in an instant, or is destroyed outright.

    The event only edits the star's quantities.  It does not know about orbits:
    to keep a binary's bodies in place when the mass drops, also register the
    orbit's response::

        boom = Supernova(star, t=10.0, mass=1.4)
        binary = OrbitGroup(star, companion, sep=3.0).respond_to(boom, mass_loss)

    A lone star needs no response; the mass simply steps.

    Pass ``mass=None`` when nothing remains: the star's mass, radius and opacity
    all step to zero, so it stops being drawn.  A total disruption ends the
    orbit, so ``mass_loss`` refuses it -- use ``placement.then(t, Free())``
    instead.

    Parameters
    ----------
    star : Body
        The star that explodes.
    t : float
        Simulation time of the explosion.
    mass : float or None
        Mass remaining afterwards, in the system's mass unit.  ``None`` means
        nothing remains.
    remnant : dict, optional
        Other properties to set at the same instant, e.g. ``{"radius": 1e-5}``.
        Each is stepped with :meth:`Quantity.then`, like the mass.  Not allowed
        together with ``mass=None``.
    name : str, optional
        Defaults to ``"Supernova(<star> at t=<t>)"``.

    Attributes
    ----------
    star : Body
        The star that explodes.
    mass : float or None
        Remaining mass, or ``None`` when nothing remains.
    remnant : dict
        The other properties set at the explosion.
    mass_before : float or None
        The star's mass just before the step, filled in by :meth:`_apply` so an
        orbit response can read it.
    """

    def __init__(self, star, *, t, mass=None, remnant=None, name=None):
        super().__init__(t, name=name or f"Supernova({star.name} at t={float(t):g})", ease="linear")
        if mass is None and remnant:
            raise ValueError("a supernova with no remnant cannot also set remnant properties")
        self.star = star
        self.mass = None if mass is None else float(mass)
        self.remnant = dict(remnant or {})
        self.mass_before = None

    def __repr__(self):
        left = "nothing" if self.mass is None else f"mass={self.mass:g}"
        return f"Supernova({self.star.name} at t={self.t:g}, {left})"

    def _apply(self):
        # Before this event's own step, so a simultaneous event sees the old value.
        self.mass_before = float(as_quantity(self.star.props["mass"])(self.t))
        if self.mass is None:
            for key in _GONE:
                self.star.update(key, lambda q: q.then(self.t, 0.0), source=self)
            return
        if not self.mass < self.mass_before:
            raise ValueError("mass must be less than the star's mass at t")
        for key, value in {"mass": self.mass, **self.remnant}.items():
            self.star.update(key, lambda q, v=value: q.then(self.t, v), source=self)

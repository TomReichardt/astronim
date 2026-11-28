"""An instantaneous mass loss and the orbit's response to it (no manim).

A supernova is the one event that has to reach into the orbit: dropping
mass changes the orbital elements, and the bodies must not teleport when
it happens.  That makes this the only event that knows about
:class:`~astronim.placements.orbit.OrbitPlacement`, which is why it lives
in its own module rather than beside the generic transfer.
"""

import numpy as np

from ..quantities import Quantity, as_quantity
from .base import Event

__all__ = ["Supernova"]


class Supernova(Event):
    """A star loses mass in an instant, and the orbit responds.

    The pair's orbit is recomputed from the closed-form element update in
    :func:`~astronim.orbit.massloss.lose_mass`, and the mean anomaly jumps
    with it, so the bodies stay exactly where they were at the instant of
    the explosion: the orbit changes shape around them rather than
    teleporting them onto a new ellipse.

    The barycentre does **not** stay put.  A mass step moves it by
    ``(f' - f) * rel``, where ``f`` is the changed child's mass fraction
    and ``rel`` is that child minus its sibling.  That is what the
    physics does -- the ejecta carry momentum away -- and it is the only
    one of the three properties (continuous positions, fixed barycentre,
    Keplerian orbits) that can be dropped without corrupting the orbit or
    teleporting the bodies.

    Parameters
    ----------
    star : Body
        The star that explodes.
    group : OrbitGroup
        The orbit it belongs to.  The other child is the companion.
    t : float
        Simulation time of the explosion.
    mass : float
        Mass remaining afterwards, in the system's mass unit.

    Attributes
    ----------
    star, group : Body, OrbitGroup
        The two nodes involved.
    companion : Node
        The group's other child.
    t : float
        Time of the explosion.
    mass : float
        Remaining mass.
    elements : dict or None
        The post-event elements, filled in by :meth:`attach`.

    Examples
    --------
    >>> from astronim import Body, OrbitGroup, Supernova
    >>> star, companion = Body("star", 15.0), Body("companion", 10.0)
    >>> binary = OrbitGroup(star, companion, sep=3.0)
    >>> boom = Supernova(star, binary, t=10.0, mass=1.4)
    """

    def __init__(self, star, group, *, t, mass):
        t = float(t)
        super().__init__(t, t + 1e-6 * max(abs(t), 1.0), ease="linear")
        self.star, self.group = star, group
        self.t = t
        self.mass = float(mass)
        self.companion = group.b if group.a is star else group.a
        self.elements = None

        # Capture the pre-event mass now: by the time ``attach`` runs the
        # quantity below has already been replaced.
        self.mass_before = float(as_quantity(star.props["mass"])(t))
        if not self.mass < self.mass_before:
            raise ValueError("mass must be less than the star's mass at t")

        # A true step.  The bodies would teleport, but the offset below
        # compensates exactly, so the pair stays put and the barycentre
        # moves instead.
        star.set("mass", as_quantity(star.props["mass"]).then(t, self.mass))

    def __repr__(self):
        return f"Supernova({self.star.name} at t={self.t:g}, mass={self.mass:g})"

    def attach(self, system):
        """Compute the post-event elements and the mean-anomaly jump.

        Must run after the system's placements are attached, because it
        needs the pre-event orbit at the moment of the explosion.

        Parameters
        ----------
        system : System
            The system the event belongs to.
        """
        from ..orbit.kepler import kepler_position, solve_kepler, true_anomaly
        from ..orbit.massloss import lose_mass
        from ..placements import OrbitPlacement

        mech = system.placement_for(OrbitPlacement)
        if mech is None:
            raise ValueError("Supernova needs a system with orbital placements")
        g = self.group
        s = float(system.s_at(self.t))
        t = np.asarray(self.t, dtype=float)

        # Pre-event state, from the same code path the animation uses.
        el = mech.elements(g, t)
        a0 = float(np.asarray(el["a"]))
        e0 = float(np.asarray(el["e"]))
        w0 = float(np.asarray(el["w"]))
        M0 = float(np.asarray(mech.mean_anomaly(s, t)))
        E0 = float(solve_kepler(M0, e0))
        nu0 = float(true_anomaly(E0, e0))

        m_comp = float(np.asarray(self.companion.mass_at(t)))
        m_total = self.mass_before + m_comp
        dm = self.mass_before - self.mass

        new = lose_mass(a0, e0, w0, nu0, m_total, dm)
        self.elements = new

        # What the elliptic solver can actually draw.  An unbound orbit
        # cannot be represented, so it is approximated by a very
        # eccentric ellipse that keeps the periapsis distance exact --
        # the companion still swings in to the same place and then
        # recedes, which reads correctly even though it never escapes.
        if new["bound"]:
            a_draw, e_draw = new["a"], new["e"]
        else:
            e_draw = 0.99
            a_draw = new["q"] / (1.0 - e_draw)

        # Post-event mean anomaly at the event.  The true anomaly has to
        # be re-solved for the drawn ellipse, because changing ``e``
        # changes the radius at a given angle.  The periapsis direction
        # is then shifted to compensate, so both ``r`` and ``theta`` are
        # preserved and the position is continuous.
        r_event = new["p"] / (1.0 + new["e"] * np.cos(new["nu"]))
        cos_nu = (a_draw * (1.0 - e_draw**2) / r_event - 1.0) / e_draw
        nu_draw = np.sign(new["nu"]) * np.arccos(np.clip(cos_nu, -1.0, 1.0))
        w_draw = new["w"] + new["nu"] - nu_draw
        E1 = 2.0 * np.arctan2(
            np.sqrt(1.0 - e_draw) * np.sin(nu_draw / 2.0), np.sqrt(1.0 + e_draw) * np.cos(nu_draw / 2.0)
        )
        M1 = E1 - e_draw * np.sin(E1)

        # The orbit's shape changes at the same instant.  ``then`` keeps
        # whatever history the group already had before the event.
        g.sep = g.sep.then(self.t, a_draw)
        g.ecc = g.ecc.then(self.t, e_draw)
        g.periapsis = g.periapsis.then(self.t, w_draw)

        # The mean motion after the event depends on the new separation,
        # so the phase grid has to be rebuilt before the jump is measured
        # against it.  ``k`` is deliberately left alone: it was fixed when
        # the animation was built, and rescaling it here would move every
        # frame before the event.
        before = mech.phase.copy()
        mech.rebuild()
        # The jump below only keeps the bodies in place if the table is
        # unchanged up to the event.  That holds because ``then`` is a
        # step, but nothing else enforces it, and a retroactive change
        # would silently move every frame already drawn.
        i = int(np.searchsorted(system.s_grid, s))
        if not np.allclose(mech.phase[:i], before[:i]):
            raise ValueError("rebuilding the phase changed the orbit before the event")

        # The jump keeps the mean anomaly continuous in position: the
        # accumulated phase carries on from M1, not from whatever the new
        # grid happens to give at the event.
        accumulated = g.phase0 + mech.k * float(np.interp(s, system.s_grid, mech.phase))
        g.phase_jump = Quantity.step(self.t, 0.0, float(M1) - accumulated)

        # The barycentre moves.  A mass step translates the pair by
        # (f' - f) * rel, so the group's centre has to move by the same
        # amount or the bodies teleport.  Ramp it with the mass so the
        # translation is continuous too.
        rel0 = np.asarray(kepler_position(el["a"], el["e"], el["w"], M0, g.direction), dtype=float)
        f0 = m_comp / m_total
        f1 = m_comp / (self.mass + m_comp)
        shift = (f0 - f1) * rel0
        g.offset = lambda tt: np.where((np.asarray(tt, dtype=float) < self.t)[..., None], 0.0, shift)

    def build_artists(self):
        """The artists that draw the explosion.

        Returns
        -------
        list of Artist
            A :class:`~astronim.render.ShockwaveArtist`.
        """
        from ..render.artists import ShockwaveArtist

        return [
            ShockwaveArtist(
                self.star,
                t_boom=self.t,
                duration=0.1 * max(self.t, 1.0),
                z_index=-1,
            )
        ]

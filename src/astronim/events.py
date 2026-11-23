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

__all__ = ["Event", "MassTransfer", "Supernova"]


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

    def artists(self, *, stream=True, particles=True, disk=True, style=None):
        """The artists that draw the transfer.

        All three artists share one ``style`` dict.  Each takes the keys
        it understands and ignores the rest, so you can write the look
        once instead of maintaining three parallel keyword dicts::

            transfer.artists(style=dict(width=0.85, taper=0.6, opacity=0.85))

        Parameters
        ----------
        stream, particles, disk : bool, optional
            Which pieces to include.  All default to True.
        style : dict, optional
            Shared options for the artists.  Recognised keys include
            ``color``, ``disk_color``, ``opacity``, ``width``, ``taper``,
            ``layers``, ``n_particles``, ``cycles``, ``particle_size``,
            ``threshold`` and ``z_index``.  Keys an artist does not
            understand are ignored.

        Returns
        -------
        list of Artist
            The artists, in draw order.
        """
        from .render.artists import AccretionDiskArtist, StreamArtist, StreamParticlesArtist

        style = dict(style or {})
        color = style.pop("color", "#ffcf7a")
        disk_color = style.pop("disk_color", "#ffb347")

        out = []
        if stream:
            out.append(StreamArtist(self.donor, self.accretor, self.rate, color=color, **_accepts(StreamArtist, style)))
        if particles:
            out.append(
                StreamParticlesArtist(
                    self.donor, self.accretor, self.rate, color=color, **_accepts(StreamParticlesArtist, style)
                )
            )
        if disk:
            out.append(
                AccretionDiskArtist(
                    self.donor, self.accretor, self.rate, color=disk_color, **_accepts(AccretionDiskArtist, style)
                )
            )
        return out


def _accepts(cls, kwargs):
    """The subset of ``kwargs`` that ``cls.__init__`` actually takes.

    Lets one shared style dict be handed to several artists with
    different options, without each caller having to split it up.
    """
    import inspect

    params = inspect.signature(cls.__init__).parameters
    return {k: v for k, v in kwargs.items() if k in params}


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

        Must run after the system's mechanics are attached, because it
        needs the pre-event orbit at the moment of the explosion.

        Parameters
        ----------
        system : System
            The system the event belongs to.
        """
        from .orbit.group import OrbitPlacement
        from .orbit.kepler import solve_kepler, true_anomaly
        from .orbit.massloss import lose_mass

        mech = system.mechanics_for(OrbitPlacement)
        if mech is None:
            raise ValueError("Supernova needs a system with orbital mechanics")
        g = self.group
        s = float(system.s_at(self.t))
        t = np.asarray(self.t, dtype=float)

        # Pre-event state, from the same code path the animation uses.
        el = mech.elements(g, s, t)
        a0 = float(np.asarray(el["a"]))
        e0 = float(np.asarray(el["e"]))
        w0 = float(np.asarray(el["w"]))
        M0 = float(np.asarray(el["M"]))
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
        # against it.
        mech.recompute_phase(g)

        # The jump keeps the mean anomaly continuous in position: the
        # accumulated phase carries on from M1, not from whatever the new
        # grid happens to give at the event.
        accumulated = g.phase0 + mech.k * float(np.interp(s, system.s_grid, mech.phase_grid(g)))
        g.phase_jump = Quantity.step(self.t, 0.0, float(M1) - accumulated)

        # The barycentre moves.  A mass step translates the pair by
        # (f' - f) * rel, so the group's centre has to move by the same
        # amount or the bodies teleport.  Ramp it with the mass so the
        # translation is continuous too.
        rel0 = np.asarray(mech.rel_vector(g, el), dtype=float)
        f0 = m_comp / m_total
        f1 = m_comp / (self.mass + m_comp)
        shift = (f0 - f1) * rel0
        g.offset = lambda tt: np.where((np.asarray(tt, dtype=float) < self.t)[..., None], 0.0, shift)

    def artists(
        self,
        *,
        shockwave=True,
        color="#ffe9bd",
        opacity=0.85,
        duration=None,
        max_radius=3.4,
        z_index=-1,
    ):
        """The artists that draw the explosion.

        Parameters
        ----------
        shockwave : bool, optional
            Whether to include the flash and expanding rings.
        color : str or tuple, optional
            Colour of the blast.
        opacity : float, optional
            Peak opacity.
        duration : float, optional
            How long the effect lasts, in simulation time.  Defaults to
            a tenth of the time from the explosion to the end of the
            animation.
        max_radius : float, optional
            Radius the outermost ring reaches, in scene units.
        z_index : int or None, optional
            Draw order (default ``-1``, behind the stars).

        Returns
        -------
        list of Artist
            The artists, in draw order.
        """
        from .render.artists import ShockwaveArtist

        if not shockwave:
            return []
        if duration is None:
            duration = 0.1 * max(self.t, 1.0)
        return [
            ShockwaveArtist(
                self.star,
                t_boom=self.t,
                duration=duration,
                color=color,
                opacity=opacity,
                max_radius=max_radius,
                z_index=z_index,
            )
        ]

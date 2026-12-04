"""Policies that fix the overall orbital speed of an animation (no manim dependency).

Real orbital periods in a hierarchy span many orders of magnitude and change as
the stars evolve, so the visual speed has to be chosen.  A policy sets

* ``gamma``: compression of the *ratios* between orbital rates.  The visual
  angular rate of a group is  k * n**gamma  where n = sqrt(G M / a^3) is its
  Keplerian mean motion (per unit animation progress with the default
  ``System(clock="screen")``).  gamma = 1 keeps true relative speeds;
  smaller values squeeze the ratios (but keep the ordering: tighter orbits are
  still faster, and a shrinking or widening orbit still speeds up or slows
  down).  gamma = 0 makes every group turn at the same rate.
* ``factor(system)``: the single constant k, chosen so that one reference
  group meets a target.
"""

import numpy as np

TWO_PI = 2.0 * np.pi

__all__ = ["FixedOrbits", "FixedPeriod", "RawScale"]


class RawScale:
    """Use ``k`` directly (mainly for tests).

    Parameters
    ----------
    k : float, optional
        The constant speed factor.
    gamma : float, optional
        Compression of the ratios between orbital rates.
    """

    def __init__(self, k: float = 1.0, gamma: float = 1.0):
        self.k, self.gamma = float(k), float(gamma)

    def factor(self, system):
        """Return the constant speed factor ``k``.

        Parameters
        ----------
        system : System
            The system (unused).

        Returns
        -------
        float
            ``self.k``.
        """
        return self.k


class FixedOrbits:
    """The reference group completes exactly ``n`` orbits over the whole animation.

    Parameters
    ----------
    ref : str or Group
        The reference group.
    n : float
        Number of orbits to complete.
    gamma : float, optional
        Compression of the ratios between orbital rates.
    """

    def __init__(self, ref, n: float, gamma: float = 1.0):
        self.ref, self.n, self.gamma = ref, float(n), float(gamma)

    def factor(self, system):
        """Compute the speed factor so the reference group completes ``n`` orbits.

        Parameters
        ----------
        system : System
            The system.

        Returns
        -------
        float
            The speed factor ``k``.

        Raises
        ------
        ValueError
            If the reference group has no orbital motion.
        """
        from ..placements import orbit_of

        mech = orbit_of(system.resolve(self.ref))
        if mech is None:
            raise ValueError("reference group has no orbital motion")
        total = mech.phase[-1]
        if total <= 0:
            raise ValueError("reference group has no orbital motion")
        return TWO_PI * self.n / total


class FixedPeriod:
    """The reference group's visual orbital period is ``seconds`` of animation time.

    Assumes progress runs uniformly over ``run_time`` seconds.  ``at`` is the
    progress at which the period is measured (default: the start).

    Parameters
    ----------
    ref : str or Group
        The reference group.
    seconds : float
        Desired visual orbital period in seconds.
    run_time : float
        Total animation run time in seconds.
    at : float, optional
        Progress at which the period is measured.
    gamma : float, optional
        Compression of the ratios between orbital rates.
    """

    def __init__(self, ref, seconds: float, run_time: float, at: float = 0.0, gamma: float = 1.0):
        self.ref, self.seconds, self.run_time, self.at = ref, float(seconds), float(run_time), float(at)
        self.gamma = float(gamma)

    def factor(self, system):
        """Compute the speed factor so the reference group has the given period.

        Parameters
        ----------
        system : System
            The system.

        Returns
        -------
        float
            The speed factor ``k``.

        Raises
        ------
        ValueError
            If the reference group has no orbital motion at ``at``.
        """
        from ..placements import orbit_of

        mech = orbit_of(system.resolve(self.ref))
        if mech is None:
            raise ValueError("reference group has no orbital motion at that point")
        phi, s = mech.phase, system.s_grid
        i = int(np.clip(np.searchsorted(s, self.at), 1, len(s) - 1))
        dphi_ds = (phi[i] - phi[i - 1]) / (s[i] - s[i - 1])
        if dphi_ds <= 0:
            raise ValueError("reference group has no orbital motion at that point")
        return TWO_PI * self.run_time / (self.seconds * dphi_ds)

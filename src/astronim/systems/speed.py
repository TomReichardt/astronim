"""Policies that fix the overall orbital speed of an animation (no manim dependency).

Real orbital periods in a hierarchy span many orders of magnitude and change as
the stars evolve, so the visual speed has to be chosen.  A policy sets

* ``gamma``: compression of the *ratios* between orbital rates.  The visual
  angular rate of a group is  k * n**gamma  where n = sqrt(G M / a^3) is its
  Keplerian mean motion.  gamma = 1 keeps true relative speeds; smaller values
  squeeze the ratios but keep the ordering; gamma = 0 makes every group turn at
  the same rate.
* ``factor(system)``: the single constant k, chosen so that one reference group
  meets a target.
"""

from ..constants import TWO_PI

__all__ = ["FixedOrbits", "RawScale"]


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

    Raises
    ------
    ValueError
        If ``n`` is not positive.
    """

    def __init__(self, ref, n: float, gamma: float = 1.0):
        if float(n) <= 0:
            raise ValueError(f"n must be positive, got {n:g}; it counts orbits over the whole animation")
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
        # Asked of the placement rather than of ``placements.orbit``: a policy
        # must not import the package that imports it.  ``phase`` is the orbit's
        # accumulated phase table, and only an orbit has one.
        group = system.resolve(self.ref)
        placement = getattr(group, "placement", None)
        leaves = placement.leaves() if placement is not None else ()
        total = next((float(leaf.phase[-1]) for leaf in leaves if getattr(leaf, "phase", None) is not None), None)
        if not total or total <= 0:
            raise ValueError("reference group has no orbital motion")
        return TWO_PI * self.n / total

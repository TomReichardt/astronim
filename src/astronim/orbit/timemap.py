"""Mapping from animation progress to simulation time (no manim dependency).

Animation progress ``s`` runs 0 -> 1.  A :class:`TimeMap` turns it into
simulation time ``t``.  Choosing the map is how you decide how much
screen time each part of the evolution gets, independently of how fast
things orbit.
"""

import numpy as np

from ..quantities import as_quantity

__all__ = ["TimeMap"]


class TimeMap:
    """Monotonic, vectorised map from progress ``s`` in ``[0, 1]`` to simulation time.

    Parameters
    ----------
    fn : callable
        Function mapping progress to simulation time.
    t0, t1 : float
        Simulation time at progress 0 and 1.
    """

    def __init__(self, fn, t0: float, t1: float):
        self._fn = fn
        self.t0 = float(t0)
        self.t1 = float(t1)
        t = self(np.linspace(0.0, 1.0, 2001))
        if np.any(np.diff(t) < -1e-9 * (abs(self.t1 - self.t0) + 1e-300)):
            raise ValueError("TimeMap must be non-decreasing in progress")

    def __call__(self, s):
        s = np.clip(np.asarray(s, dtype=float), 0.0, 1.0)
        return np.asarray(self._fn(s), dtype=float)

    def inverse(self, t, n: int = 20001):
        """Progress at which simulation time ``t`` is reached.

        Parameters
        ----------
        t : array_like
            Simulation time(s).
        n : int, optional
            Number of grid points for the inverse lookup.

        Returns
        -------
        ndarray
            The corresponding animation progress.
        """
        sg = np.linspace(0.0, 1.0, n)
        return np.interp(np.asarray(t, dtype=float), self(sg), sg)

    # -- constructors -----------------------------------------------------
    @classmethod
    def linear(cls, t0, t1):
        """Linear map from ``t0`` to ``t1`` over the animation.

        Parameters
        ----------
        t0, t1 : float
            Simulation time at progress 0 and 1.

        Returns
        -------
        TimeMap
            The linear map.
        """
        return cls(lambda s: t0 + s * (t1 - t0), t0, t1)

    @classmethod
    def log_to_end(cls, t0, t1, floor):
        """Equal screen time per factor-of-e in ``(t1 - t + floor)``: zooms in on the end.

        Parameters
        ----------
        t0, t1 : float
            Simulation time at progress 0 and 1.
        floor : float
            Smallest time-to-end resolved (same units as ``t``); must be > 0.

        Returns
        -------
        TimeMap
            The log-to-end map.
        """
        if floor <= 0:
            raise ValueError("floor must be > 0")
        span = (t1 - t0) + floor
        return cls(lambda s: t1 + floor - span ** (1.0 - s) * floor**s, t0, t1)

    @classmethod
    def keyframes(cls, s_knots, t_knots):
        """Piecewise-linear map through ``(s, t)`` knots.

        Parameters
        ----------
        s_knots : array_like
            Progress knots; must start at 0 and end at 1, strictly increasing.
        t_knots : array_like
            Simulation-time knots.

        Returns
        -------
        TimeMap
            The piecewise-linear map.
        """
        s_knots = np.asarray(s_knots, dtype=float)
        t_knots = np.asarray(t_knots, dtype=float)
        if s_knots[0] != 0.0 or s_knots[-1] != 1.0 or np.any(np.diff(s_knots) <= 0):
            raise ValueError("s_knots must increase strictly from 0 to 1")
        return cls(lambda s: np.interp(s, s_knots, t_knots), t_knots[0], t_knots[-1])

    @classmethod
    def phases(cls, breaks, weights=None):
        """Give each evolutionary phase a share of the animation.

        Parameters
        ----------
        breaks : array_like
            Phase boundaries in simulation time ``[t0, t1, ..., tn]``.
        weights : array_like, optional
            Relative screen time of each of the ``n`` phases (default equal).
            Within a phase time runs linearly.

        Returns
        -------
        TimeMap
            The phase-weighted map.
        """
        breaks = np.asarray(breaks, dtype=float)
        n = len(breaks) - 1
        w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
        if len(w) != n or np.any(w <= 0):
            raise ValueError("need one positive weight per phase")
        s_knots = np.concatenate([[0.0], np.cumsum(w) / w.sum()])
        return cls.keyframes(s_knots, breaks)

    @classmethod
    def from_density(cls, t0, t1, density, n: int = 20001):
        """Screen time proportional to a density.

        Parameters
        ----------
        t0, t1 : float
            Simulation time range.
        density : Quantity or coercible
            A positive density (Quantity-like).
        n : int, optional
            Number of grid points.

        Returns
        -------
        TimeMap
            The density-weighted map.
        """
        tg = np.linspace(t0, t1, n)
        return cls._from_grid(tg, as_quantity(density)(tg))

    @classmethod
    def adaptive(cls, t0, t1, quantities, floor: float = 0.25, n: int = 20001, smooth: float = 0.005):
        """Spend screen time where the given quantities change fastest.

        Density = ``floor + (1 - floor) * (normalised sum of |d ln q / dt|)``.

        Parameters
        ----------
        t0, t1 : float
            Simulation time range.
        quantities : iterable
            Quantities to track.
        floor : float, optional
            In ``(0, 1]``; keeps quiet phases from vanishing entirely.
        n : int, optional
            Number of grid points.
        smooth : float, optional
            Smoothing width as a fraction of ``n``.

        Returns
        -------
        TimeMap
            The adaptive map.
        """
        tg = np.linspace(t0, t1, n)
        total = np.zeros(n)
        for q in quantities:
            v = as_quantity(q)(tg)
            scale = np.max(np.abs(v))
            if scale == 0:
                continue
            lv = np.log(np.abs(v) / scale + 1e-6)
            d = np.abs(np.gradient(lv, tg))
            m = d.mean()
            if m > 0:
                total += d / m
        if total.max() == 0:
            return cls.linear(t0, t1)
        w = max(3, int(smooth * n)) | 1
        padded = np.pad(total, w // 2, mode="edge")
        total = np.convolve(padded, np.ones(w) / w, mode="valid")
        total /= total.mean()
        return cls._from_grid(tg, floor + (1.0 - floor) * total)

    @classmethod
    def _from_grid(cls, tg, rho):
        rho = np.maximum(np.asarray(rho, dtype=float), 1e-12)
        c = np.concatenate([[0.0], np.cumsum(0.5 * (rho[1:] + rho[:-1]) * np.diff(tg))])
        sg = c / c[-1]
        return cls(lambda s: np.interp(s, sg, tg), tg[0], tg[-1])

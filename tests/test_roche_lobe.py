"""Tests for the tabulated Roche lobe.

The mass ratio is ``q = m_accretor / m_donor`` throughout, so a *small* ``q`` is
a heavy donor.  Every direction claim below is stated from the physics and then
checked against the L1 point, because it is easy to flip.
"""

import time

import numpy as np
import pytest
from scipy.optimize import brentq

from astronim.roche import RocheLobe, _fibonacci_directions, _l1_point, roche_lobe


class _ExactLobe:
    """A fresh, fine ray-trace at an arbitrary level, for comparison.

    This is the prototype's method done exactly: the level whose ``r_eq`` equals
    the target is found by bisection, then the surface is ray-traced there.
    """

    def __init__(self, q, n_dirs=1200, n_radii=4000):
        m1, m2 = 1.0 / (1.0 + q), q / (1.0 + q)
        self.m1, self.m2 = m1, m2
        self.x1, self.x2 = -m2, m1
        self.l1 = _l1_point(m1, m2, self.x1, self.x2)
        self.l1_distance = self.l1 - self.x1
        self.dirs = _fibonacci_directions(n_dirs)
        self.rg = np.linspace(1e-3, 1.5 * self.l1_distance, n_radii)
        self.ph = self.phi(np.array([self.x1, 0.0, 0.0]) + self.rg[None, :, None] * self.dirs[:, None, :])
        self.phi_l1 = float(self.phi(np.array([self.l1, 0.0, 0.0])))
        self.phi_small = float(self.phi(np.array([self.x1 - 0.03, 0.0, 0.0])))

    def phi(self, p):
        r1 = np.linalg.norm(p - np.array([self.x1, 0.0, 0.0]), axis=-1)
        r2 = np.linalg.norm(p - np.array([self.x2, 0.0, 0.0]), axis=-1)
        return -self.m1 / r1 - self.m2 / r2 - 0.5 * (p[..., 0] ** 2 + p[..., 1] ** 2)

    def radii_at(self, level):
        k = np.arange(self.dirs.shape[0])
        idx = np.maximum(np.argmax(self.ph >= level, axis=1), 1)
        r0, r1 = self.rg[idx - 1], self.rg[idx]
        f0, f1 = self.ph[k, idx - 1], self.ph[k, idx]
        r = r0 + (level - f0) / (f1 - f0) * (r1 - r0)
        if level >= self.phi_l1:
            r[0] = self.l1_distance
        return r

    def r_eq_at(self, level):
        return float((np.mean(self.radii_at(level) ** 3)) ** (1.0 / 3.0))

    def surface(self, target):
        lv = brentq(lambda lv: self.r_eq_at(lv) - target, self.phi_small, self.phi_l1, xtol=1e-14)
        return self.radii_at(lv)


class TestTheMassRatioPointsTheRightWay:
    """``q = m_accretor / m_donor``, and the lobe follows from that."""

    def test_a_small_q_is_a_heavy_donor(self):
        # The donor is m1 = 1/(1+q), so q = 0.2 gives a donor four times the
        # accretor and q = 5 gives the reverse.
        heavy = RocheLobe(0.2)
        light = RocheLobe(5.0)
        assert heavy.m1 > heavy.m2
        assert light.m1 < light.m2

    def test_a_heavier_donor_has_the_bigger_lobe(self):
        # A heavy donor holds its material loosely, so its lobe is large.
        heavy = RocheLobe(0.2)
        light = RocheLobe(5.0)
        assert heavy.r_full > light.r_full

    def test_a_heavier_donor_puts_l1_farther_from_itself(self):
        # The same statement in the other currency: the lobe reaches further.
        heavy = RocheLobe(0.2)
        light = RocheLobe(5.0)
        assert heavy.l1_distance > light.l1_distance

    def test_a_heavier_accretor_pushes_l1_away_from_itself(self):
        # b1 is the L1-to-accretor distance, which sets the disk radius.  A
        # heavier accretor pushes L1 away, so b1 grows even though the lobe
        # shrinks.
        heavy_donor = RocheLobe(0.2)
        heavy_accretor = RocheLobe(5.0)
        b1_heavy_donor = abs(heavy_donor.l1 - heavy_donor.x2)
        b1_heavy_accretor = abs(heavy_accretor.l1 - heavy_accretor.x2)
        assert b1_heavy_accretor > b1_heavy_donor

    def test_the_two_distances_add_up_to_the_separation(self):
        # L1 sits between the stars, so its distance from the donor plus its
        # distance from the accretor is the separation, which is 1.
        for q in (0.2, 0.5, 1.0, 2.0, 5.0):
            lobe = RocheLobe(q)
            assert np.isclose(lobe.l1_distance + abs(lobe.l1 - lobe.x2), 1.0)


class TestTheTable:
    """The tabulated levels are monotone and the lookups interpolate them."""

    @pytest.mark.parametrize("q", [0.2, 1.0, 5.0])
    def test_r_eq_is_monotone_in_the_level(self, q):
        lobe = RocheLobe(q)
        assert np.all(np.diff(lobe.r_eq) > 0.0)

    @pytest.mark.parametrize("q", [0.2, 1.0, 5.0])
    def test_a_small_star_comes_out_round(self, q):
        # The smallest level is a small star on the donor's far side, where the
        # donor's own gravity dominates and the surface must be a sphere.
        lobe = RocheLobe(q)
        r = lobe.radii[0]
        assert np.max(np.abs(r / lobe.r_eq[0] - 1.0)) < 0.02

    @pytest.mark.parametrize("q", [0.2, 1.0, 5.0])
    def test_the_full_lobe_reaches_l1(self, q):
        # The tip of the lobe is the L1 point, so the longest ray points at the
        # accretor and its length is the L1 distance.
        lobe = RocheLobe(q)
        r = lobe.radii[-1]
        j = int(np.argmax(r))
        assert np.allclose(lobe.dirs[j], [1.0, 0.0, 0.0])
        assert np.isclose(r[j], lobe.l1_distance)

    @pytest.mark.parametrize("q", [0.2, 1.0, 5.0])
    def test_the_surface_has_the_radius_it_was_asked_for(self, q):
        # Linear interpolation between 64 levels leaves a relative error of a
        # few times 1e-5, which is far below anything visible.
        lobe = RocheLobe(q)
        for frac in (0.25, 0.5, 0.75, 1.0):
            target = frac * lobe.r_full
            pts = lobe.surface(target)
            r_eq = (np.mean(np.linalg.norm(pts, axis=1) ** 3)) ** (1.0 / 3.0)
            assert np.isclose(r_eq, target, rtol=1e-4)

    def test_the_surface_is_clamped_above_the_table(self):
        # An oversized star is drawn at the full lobe rather than outside it.
        lobe = RocheLobe(1.0)
        assert np.allclose(lobe.surface(10.0), lobe.surface(lobe.r_full))

    def test_the_surface_scales_below_the_table(self):
        # A star smaller than the smallest level is that level scaled down, not
        # clamped to it -- otherwise every small star would be drawn the same
        # size.  The smallest level is a sphere to 9 parts in 1e4, so the result
        # is round and its size is continuous across the boundary.
        lobe = RocheLobe(1.0)
        for frac in (0.1, 0.5, 0.9):
            pts = lobe.surface(frac * lobe.r_eq[0])
            r = np.linalg.norm(pts, axis=1)
            assert np.isclose(r.mean(), frac * lobe.r_eq[0], rtol=1e-9)
            assert np.allclose(r, r.mean(), rtol=1e-3)

    def test_the_surface_is_continuous_across_the_smallest_level(self):
        # The two branches must meet: a star growing through the boundary must
        # not jump in size.
        lobe = RocheLobe(1.0)
        below = np.linalg.norm(lobe.surface(0.9999 * lobe.r_eq[0]), axis=1).mean()
        above = np.linalg.norm(lobe.surface(1.0001 * lobe.r_eq[0]), axis=1).mean()
        assert np.isclose(below, above, rtol=1e-3)

    def test_the_surface_is_centred_on_the_donor(self):
        # Coordinates have the donor at the origin, matching roche_curve.  The
        # Fibonacci directions are only roughly uniform, so the centroid sits a
        # few parts in 1e5 of the radius off, not exactly on it.
        lobe = RocheLobe(1.0)
        pts = lobe.surface(0.5 * lobe.r_full)
        offset = np.linalg.norm(pts.mean(axis=0))
        assert offset < 1e-4 * lobe.r_full

    def test_the_surface_points_towards_the_accretor(self):
        # The lobe is stretched along +x, so its extent there exceeds its extent
        # in the perpendicular directions.
        lobe = RocheLobe(1.0)
        pts = lobe.surface(lobe.r_full)
        along = pts[:, 0].max()
        across = np.abs(pts[:, 1]).max()
        assert along > across


class TestTheCache:
    """The table is built once per mass ratio, not once per frame."""

    def test_the_same_q_twice_hits_the_cache(self):
        assert roche_lobe(0.7) is roche_lobe(0.7)

    def test_q_is_rounded_to_three_decimals(self):
        # Masses drift during a transfer, so q changes every frame.  Rounding
        # keeps the cache useful without visibly moving the surface.
        assert roche_lobe(0.7001) is roche_lobe(0.7004)

    def test_a_different_q_builds_a_different_table(self):
        assert roche_lobe(0.7) is not roche_lobe(0.8)

    def test_a_level_at_the_saddle_does_not_break_the_tip_solve(self):
        # At q = 0.359 the top level's potential is within 4e-16 of phi_l1, so
        # the +x bracket has no sign change and brentq raises.  The tip is the
        # saddle itself, so the solve must return l1_distance instead.
        lobe = roche_lobe(0.359)
        assert np.isclose(lobe.radii[-1, 0], lobe.l1_distance)
        assert np.all(np.isfinite(lobe.surface(lobe.r_full)))

    def test_a_vanished_companion_still_has_a_lobe(self):
        # After a supernova the accretor's mass is zero, so q is zero and the
        # potential divides by zero.  Rounding to three decimals turns any tiny
        # q into exactly that, so the table needs a floor.
        for q in (0.0, 1e-9, 1e-4):
            lobe = roche_lobe(q)
            assert np.all(np.isfinite(lobe.surface(lobe.r_full)))


class TestTheShapeNearTheTop:
    """The levels are spaced by r_eq, not by potential, so the tip stays accurate.

    Spacing by potential put the widest r_eq gap exactly where the shape changes
    fastest, because the potential flattens at the saddle while the tip radius
    steepens.  That showed up as a 2-8% shape error near the top.
    """

    @pytest.mark.parametrize("q", [0.2, 1.0, 5.0])
    def test_the_tip_radius_is_solved_exactly(self, q):
        # The +x ray is tangent to the lobe at L1, so a grid crossing is poorly
        # determined there.  It is solved by bisection instead.
        lobe = RocheLobe(q)
        assert np.isclose(lobe.radii[-1, 0], lobe.l1_distance, rtol=1e-12)

    @pytest.mark.parametrize("q", [0.2, 1.0, 5.0])
    def test_the_tip_grows_smoothly_with_fill(self, q):
        # No jump between neighbouring levels: the tip radius is monotone, and
        # each step is a modest fraction of the previous one.  The last step is
        # the largest because the cusp itself steepens, which is real physics.
        lobe = RocheLobe(q)
        tips = np.array([np.linalg.norm(lobe.surface(f * lobe.r_full)[0]) for f in np.linspace(0.5, 1.0, 26)])
        assert np.all(np.diff(tips) > 0.0)
        steps = np.diff(tips) / tips[:-1]
        assert steps.max() < 0.15

    @pytest.mark.parametrize("q", [0.2, 1.0, 5.0])
    def test_the_neighbours_of_the_tip_grow_smoothly_too(self, q):
        # The directions a few degrees off +x are the ones a blunt tip would
        # show up in, so they get the same check.
        lobe = RocheLobe(q)
        ang = np.degrees(np.arccos(np.clip(lobe.dirs @ np.array([1.0, 0.0, 0.0]), -1.0, 1.0)))
        near = np.argsort(ang)[:4]
        prev = None
        for f in np.linspace(0.5, 1.0, 26):
            r = np.linalg.norm(lobe.surface(f * lobe.r_full), axis=1)[near]
            if prev is not None:
                assert np.all(r > prev)
                assert np.max((r - prev) / prev) < 0.15
            prev = r

    @pytest.mark.parametrize("q", [0.2, 1.0, 5.0])
    def test_the_levels_are_clustered_towards_the_top(self, q):
        # Spacing by r_eq alone still left a 1.3% error at the tip, so the
        # levels are clustered there as well.  The gaps must therefore shrink
        # towards the top, not stay even.
        lobe = RocheLobe(q)
        gaps = np.diff(lobe.r_eq)
        assert gaps[-1] < gaps[0] / 10.0
        assert np.all(gaps > 0.0)

    @pytest.mark.parametrize("q", [0.2, 1.0, 5.0])
    def test_the_interpolated_shape_matches_an_exact_ray_trace(self, q):
        # The table is only useful if interpolating between levels reproduces
        # the surface a fresh ray-trace would give.  Spacing by potential left
        # 2-8% error near the top; this must stay well under 1%.
        lobe = RocheLobe(q)
        exact = _ExactLobe(q)
        for fill in (0.5, 0.9, 0.97, 0.99):
            target = fill * lobe.r_full
            got = np.linalg.norm(lobe.surface(target), axis=1)
            ref = exact.surface(target)
            assert np.max(np.abs(got - ref) / ref) < 0.01


class TestTheCost:
    """The whole point of the table is to keep this off the per-frame path."""

    def test_building_one_table_takes_under_a_second(self):
        t0 = time.perf_counter()
        RocheLobe(0.37)
        assert time.perf_counter() - t0 < 1.0

    def test_a_lookup_takes_a_few_milliseconds(self):
        lobe = RocheLobe(0.37)
        t0 = time.perf_counter()
        for _ in range(100):
            lobe.surface(0.5 * lobe.r_full)
        assert (time.perf_counter() - t0) / 100 < 0.005

"""Tests for the Roche physics: the ballistic stream and (later) the lobe.

The physics lives outside the render layer, so these tests need no manim.
"""

import numpy as np
import pytest

from astronim.roche import RochePath, roche_curve


class TestRocheCurve:
    """The ballistic trajectory is unchanged by the move out of the artist."""

    def test_it_returns_a_path_and_a_circularisation_radius(self):
        p = roche_curve(0.5, 0.28, 0.02)
        assert isinstance(p, RochePath)
        assert p.pts.ndim == 2 and p.pts.shape[1] == 2
        assert p.r_circ > 0.0

    def test_the_path_starts_at_the_donor_and_ends_near_the_accretor(self):
        # The donor is at the origin and the accretor along +x, so the path runs
        # from x=0 towards x=1.
        p = roche_curve(0.5, 0.28, 0.02)
        assert np.allclose(p.pts[0], [0.0, 0.0], atol=1e-9)
        assert p.pts[-1, 0] > 0.5

    def test_the_path_is_finite(self):
        for q in (0.2, 0.5, 1.0, 5.0):
            p = roche_curve(q, 0.2, 0.02)
            assert np.all(np.isfinite(p.pts)), q

    def test_a_heavier_accretor_gets_the_bigger_disk(self):
        # q = m_acc / m_don. A heavier accretor pushes L1 further from itself,
        # so the material arrives with more angular momentum and r_circ grows.
        light = roche_curve(0.2, 0.2, 0.02)
        heavy = roche_curve(5.0, 0.2, 0.02)
        assert heavy.r_circ > light.r_circ

    def test_the_same_arguments_hit_the_cache(self):
        a = roche_curve(0.7, 0.2, 0.02)
        b = roche_curve(0.7, 0.2, 0.02)
        assert a is b

    def test_the_circularisation_radius_does_not_depend_on_the_accretor_radius(self):
        # A bigger accretor swallows the material; it does not make a bigger disk.
        small = roche_curve(0.5, 0.28, 0.01)
        big = roche_curve(0.5, 0.28, 0.20)
        assert np.isclose(small.r_circ, big.r_circ)

    def test_a_large_accretor_is_reported_as_hit(self):
        # ``hit`` says the circularisation radius is inside the accretor.
        p = roche_curve(0.5, 0.28, 0.5)
        assert p.hit is True

    @pytest.mark.parametrize("q", [0.2, 1.0, 5.0])
    def test_the_path_never_goes_backwards_along_x(self, q):
        # The stream leaves through L1 and falls towards the accretor.
        p = roche_curve(q, 0.2, 0.02)
        assert p.pts[-1, 0] > p.pts[0, 0]

"""Tests for the scalar time-dependent Quantity."""

import numpy as np
import pytest

from astronim import Quantity


class TestQuantity:
    """Test the scalar time-dependent Quantity."""

    def test_constant(self):
        q = Quantity.constant(3.0)
        assert np.allclose(q(np.array([0.0, 1.0, 5.0])), 3.0)

    def test_interp_linear(self):
        q = Quantity.interp([0.0, 1.0, 2.0], [0.0, 10.0, 20.0])
        assert np.isclose(q(0.5), 5.0)
        # Held outside the table
        assert np.isclose(q(-1.0), 0.0)
        assert np.isclose(q(3.0), 20.0)

    def test_interp_log(self):
        q = Quantity.interp([0.0, 1.0], [1.0, 100.0], kind="log")
        assert np.isclose(q(0.5), 10.0)

    def test_interp_step(self):
        q = Quantity.interp([0.0, 1.0], [1.0, 2.0], kind="step")
        assert np.isclose(q(0.5), 1.0)
        assert np.isclose(q(1.5), 2.0)

    def test_arithmetic(self):
        a = Quantity.constant(2.0)
        b = Quantity.constant(3.0)
        assert np.isclose((a + b)(0.0), 5.0)
        assert np.isclose((a * b)(0.0), 6.0)
        assert np.isclose((b - a)(0.0), 1.0)
        assert np.isclose((b / a)(0.0), 1.5)
        assert np.isclose((a**2)(0.0), 4.0)

    def test_ramp(self):
        q = Quantity.ramp(0.0, 1.0, 0.0, 10.0, ease="linear")
        assert np.isclose(q(0.5), 5.0)

    def test_bad_interp_kind(self):
        with pytest.raises(ValueError):
            Quantity.interp([0.0, 1.0], [1.0, 2.0], kind="bogus")

    def test_log_needs_positive(self):
        with pytest.raises(ValueError):
            Quantity.interp([0.0, 1.0], [1.0, -1.0], kind="log")

    def test_array_input(self):
        q = Quantity.constant(2.0)
        out = q(np.array([0.0, 1.0, 2.0]))
        assert out.shape == (3,)
        assert np.allclose(out, 2.0)

    def test_scalar_input(self):
        q = Quantity.constant(2.0)
        assert np.isclose(q(0.0), 2.0)


class TestEvents:
    """Test the event primitives: step, window and rate."""

    def test_step_jumps_at_t0(self):
        q = Quantity.step(2.5, 1.0, 5.0)
        assert np.allclose(q(np.array([0.0, 2.0, 2.49])), 1.0)
        assert np.allclose(q(np.array([2.5, 3.0, 99.0])), 5.0)

    def test_step_is_scalar_safe(self):
        q = Quantity.step(1.0, 0.0, 1.0)
        assert np.isclose(q(0.5), 0.0)
        assert np.isclose(q(1.5), 1.0)

    def test_then_follows_the_history_then_jumps(self):
        q = Quantity.ramp(0.0, 2.0, 0.0, 4.0, ease="linear").then(2.0, 9.0)
        assert np.isclose(q(1.0), 2.0)
        assert np.isclose(q(2.0), 9.0)
        assert np.isclose(q(50.0), 9.0)

    def test_then_is_scalar_safe(self):
        q = Quantity.constant(1.0).then(5.0, 3.0)
        assert np.isclose(q(4.0), 1.0)
        assert np.isclose(q(6.0), 3.0)

    def test_then_keeps_the_name(self):
        q = Quantity.constant(1.0, name="radius").then(5.0, 3.0)
        assert q.name == "radius"

    def test_then_matches_step_for_a_constant(self):
        a = Quantity.constant(2.0).then(3.0, 7.0)
        b = Quantity.step(3.0, 2.0, 7.0)
        t = np.linspace(0.0, 6.0, 25)
        assert np.allclose(a(t), b(t))

    def test_window_hard_edges(self):
        w = Quantity.window(1.0, 3.0)
        assert np.allclose(w(np.array([0.0, 0.99])), 0.0)
        assert np.allclose(w(np.array([1.0, 2.0, 2.99])), 1.0)
        assert np.allclose(w(np.array([3.0, 4.0])), 0.0)

    def test_window_custom_levels(self):
        w = Quantity.window(1.0, 3.0, lo=0.2, hi=0.8)
        assert np.isclose(w(0.0), 0.2)
        assert np.isclose(w(2.0), 0.8)

    def test_window_ramp_is_continuous(self):
        w = Quantity.window(1.0, 3.0, fade=0.5)
        # Mid-window is fully on; the edges ease in and out.
        assert np.isclose(w(2.0), 1.0)
        assert np.isclose(w(1.0), 0.0)
        assert np.isclose(w(3.0), 0.0)
        # Monotone rise across the leading edge.
        edge = w(np.linspace(1.0, 1.5, 11))
        assert np.all(np.diff(edge) >= -1e-12)
        assert 0.0 < float(w(1.25)) < 1.0

    def test_window_ramp_linear(self):
        w = Quantity.window(0.0, 2.0, fade=0.5, ease="linear")
        assert np.isclose(w(0.25), 0.5)

    def test_window_rejects_bad_arguments(self):
        with pytest.raises(ValueError):
            Quantity.window(3.0, 1.0)
        with pytest.raises(ValueError):
            Quantity.window(0.0, 1.0, fade=-1.0)
        with pytest.raises(ValueError):
            Quantity.window(0.0, 1.0, fade=0.6)
        with pytest.raises(ValueError):
            Quantity.window(0.0, 1.0, ease="cubic")

    def test_rate_of_linear_ramp_is_constant(self):
        q = Quantity.ramp(0.0, 4.0, 0.0, 8.0, ease="linear")
        mid = np.array([1.0, 2.0, 3.0])
        assert np.allclose(q.rate()(mid), 2.0, atol=1e-6)

    def test_rate_of_constant_is_zero(self):
        assert np.allclose(Quantity.constant(3.0).rate()(np.array([0.0, 5.0])), 0.0, atol=1e-9)

    def test_rate_of_smooth_ramp_peaks_in_the_middle(self):
        q = Quantity.ramp(0.0, 4.0, 0.0, 8.0, ease="smooth")
        r = q.rate()
        assert float(r(2.0)) > float(r(0.5))
        assert float(r(2.0)) > float(r(3.5))

    def test_rate_recovers_a_transfer_rate(self):
        # A donor that loses 0.5 over a smooth episode: the rate should be
        # negative in the middle and zero outside.
        donor = Quantity.interp([0.0, 2.0, 6.0, 10.0], [2.0, 2.0, 1.5, 1.5], kind="smooth")
        r = donor.rate()
        assert float(r(4.0)) < -0.1
        assert abs(float(r(0.0))) < 1e-6
        assert abs(float(r(10.0))) < 1e-6

    def test_rate_accepts_explicit_step(self):
        q = Quantity.ramp(0.0, 4.0, 0.0, 8.0, ease="linear")
        assert np.isclose(float(q.rate(h=1e-4)(2.0)), 2.0, atol=1e-3)

    def test_window_gates_a_mass_history(self):
        # The documented idiom: multiply a window into a quantity to make
        # an episode.
        base = Quantity.constant(1.0)
        gated = base * Quantity.window(2.0, 4.0)
        assert np.isclose(gated(1.0), 0.0)
        assert np.isclose(gated(3.0), 1.0)
        assert np.isclose(gated(5.0), 0.0)

    def test_window_returns_to_lo_but_ramp_holds(self):
        # The distinction that matters for cumulative changes: a window
        # is a gate (back to lo afterwards), a ramp is cumulative (holds
        # its end value).  Using a window for a mass history would give
        # the mass back at the end of the episode.
        w = Quantity.window(2.0, 4.0)
        r = Quantity.ramp(2.0, 4.0, 0.0, 1.0)
        assert np.isclose(w(5.0), 0.0)
        assert np.isclose(r(5.0), 1.0)

    def test_ramp_gives_a_cumulative_transfer(self):
        # The mass-transfer idiom: a ramp drives a one-way change.
        done = Quantity.ramp(2.0, 4.0, 0.0, 1.0)
        donor = 2.0 - 0.5 * done
        assert np.isclose(donor(0.0), 2.0)
        assert np.isclose(donor(3.0), 1.75)
        assert np.isclose(donor(9.0), 1.5)  # stays stripped

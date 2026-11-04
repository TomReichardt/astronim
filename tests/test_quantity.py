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

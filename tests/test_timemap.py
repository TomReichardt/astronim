"""Tests for the progress -> simulation-time map."""

import numpy as np
import pytest

from astronim import TimeMap


class TestTimeMap:
    """Test the progress -> simulation-time map."""

    def test_linear(self):
        tm = TimeMap.linear(0.0, 100.0)
        assert np.isclose(tm(0.0), 0.0)
        assert np.isclose(tm(0.5), 50.0)
        assert np.isclose(tm(1.0), 100.0)

    def test_inverse(self):
        tm = TimeMap.linear(0.0, 100.0)
        assert np.isclose(tm.inverse(50.0), 0.5, atol=1e-3)

    def test_keyframes(self):
        tm = TimeMap.keyframes([0.0, 0.5, 1.0], [0.0, 10.0, 20.0])
        assert np.isclose(tm(0.25), 5.0)

    def test_non_monotonic_raises(self):
        with pytest.raises(ValueError):
            TimeMap(lambda s: -s, 0.0, 1.0)

    def test_inverse_roundtrip(self):
        tm = TimeMap.linear(0.0, 100.0)
        s = np.linspace(0.0, 1.0, 11)
        assert np.allclose(tm.inverse(tm(s)), s, atol=1e-3)

    def test_array_input(self):
        tm = TimeMap.linear(0.0, 100.0)
        out = tm(np.array([0.0, 0.5, 1.0]))
        assert out.shape == (3,)
        assert np.allclose(out, [0.0, 50.0, 100.0])

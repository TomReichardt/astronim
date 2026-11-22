"""Tests for the ColorQuantity class."""

import numpy as np
import pytest

from astronim import ColorQuantity, Quantity
from astronim.quantities import parse_color


class TestColorQuantity:
    """Test the colour-as-a-function-of-time type."""

    def test_constant(self):
        c = ColorQuantity.constant("#ff0000")
        assert np.allclose(c(0.0), [1.0, 0.0, 0.0])
        assert np.allclose(c(99.0), [1.0, 0.0, 0.0])

    def test_constant_broadcasts(self):
        c = ColorQuantity.constant("#00ff00")
        out = c(np.array([0.0, 1.0, 2.0]))
        assert out.shape == (3, 3)
        assert np.allclose(out, [0.0, 1.0, 0.0])

    def test_output_is_clipped(self):
        c = ColorQuantity(lambda t: np.full(t.shape + (3,), 5.0))
        assert np.allclose(c(np.array([0.0, 1.0])), 1.0)

    def test_keyframes_interpolate(self):
        c = ColorQuantity.keyframes([(0.0, "#000000"), (1.0, "#ffffff")])
        assert np.allclose(c(0.0), [0.0, 0.0, 0.0])
        assert np.allclose(c(1.0), [1.0, 1.0, 1.0])
        assert np.allclose(c(0.5), [0.5, 0.5, 0.5], atol=1e-6)

    def test_from_scalar(self):
        c = ColorQuantity.from_scalar(Quantity.constant(0.5), lambda v: np.stack([v, v, v], axis=-1))
        assert np.allclose(c(0.0), [0.5, 0.5, 0.5])


class TestColorStep:
    """Test the instantaneous colour change."""

    def test_step_jumps_at_t0(self):
        c = ColorQuantity.step(2.0, "#ff0000", "#0000ff")
        assert np.allclose(c(1.9), [1.0, 0.0, 0.0])
        assert np.allclose(c(2.0), [0.0, 0.0, 1.0])
        assert np.allclose(c(99.0), [0.0, 0.0, 1.0])

    def test_step_is_scalar_safe(self):
        c = ColorQuantity.step(1.0, "#ffffff", "#000000")
        assert np.allclose(c(0.5), [1.0, 1.0, 1.0])
        assert np.allclose(c(1.5), [0.0, 0.0, 0.0])

    def test_step_broadcasts_over_an_array(self):
        c = ColorQuantity.step(1.0, "#ffffff", "#000000")
        out = c(np.array([0.0, 1.0, 2.0]))
        assert out.shape == (3, 3)
        assert np.allclose(out[0], [1.0, 1.0, 1.0])
        assert np.allclose(out[1:], [0.0, 0.0, 0.0])

    def test_step_accepts_rgb_tuples(self):
        c = ColorQuantity.step(1.0, (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
        assert np.allclose(c(0.0), [1.0, 0.0, 0.0])
        assert np.allclose(c(2.0), [0.0, 1.0, 0.0])

    def test_step_rejects_a_bad_colour(self):
        with pytest.raises((ValueError, KeyError, TypeError)):
            ColorQuantity.step(1.0, "#ff0000", "not-a-colour")


class TestColorThen:
    """Test composing a colour history with an instantaneous change."""

    def test_then_follows_the_history_then_jumps(self):
        c = ColorQuantity.keyframes([(0.0, "#000000"), (2.0, "#ffffff")]).then(2.0, "#ff0000")
        assert np.allclose(c(1.0), [0.5, 0.5, 0.5], atol=1e-6)
        assert np.allclose(c(2.0), [1.0, 0.0, 0.0])
        assert np.allclose(c(50.0), [1.0, 0.0, 0.0])

    def test_then_is_scalar_safe(self):
        c = ColorQuantity.constant("#00ff00").then(5.0, "#0000ff")
        assert np.allclose(c(4.0), [0.0, 1.0, 0.0])
        assert np.allclose(c(6.0), [0.0, 0.0, 1.0])

    def test_then_matches_step_for_a_constant(self):
        a = ColorQuantity.constant("#123456").then(3.0, "#abcdef")
        b = ColorQuantity.step(3.0, "#123456", "#abcdef")
        t = np.linspace(0.0, 6.0, 25)
        assert np.allclose(a(t), b(t))

    def test_then_preserves_the_earlier_colours(self):
        base = ColorQuantity.blackbody(Quantity.constant(3000.0))
        c = base.then(1.0, "#ffffff")
        assert np.allclose(c(0.5), base(0.5))
        assert np.allclose(c(1.5), parse_color("#ffffff"))

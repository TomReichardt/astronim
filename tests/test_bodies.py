"""Tests for the Body leaf node."""

import numpy as np

from astronim import Body, ColorQuantity, Quantity


class TestBody:
    """Test the Body leaf node."""

    def test_defaults(self):
        b = Body("x")
        assert b.name == "x"
        assert np.isclose(b.mass_at(0.0), 1.0)
        assert b.children() == ()

    def test_mass_quantity(self):
        b = Body("x", mass=Quantity.ramp(0.0, 1.0, 1.0, 2.0))
        assert np.isclose(b.mass_at(0.5), 1.5)

    def test_set_props(self):
        b = Body("x")
        b.set("teff", 5000.0)
        assert np.isclose(b.props["teff"](0.0), 5000.0)

    def test_color_prop(self):
        b = Body("x", color="#ff0000")
        assert isinstance(b.props["color"], ColorQuantity)

    def test_mass_constant(self):
        b = Body("x", mass=5.0)
        assert np.isclose(b.mass_at(0.0), 5.0)
        assert np.isclose(b.mass_at(10.0), 5.0)

    def test_walk_leaf(self):
        b = Body("x")
        assert list(b.walk()) == [b]

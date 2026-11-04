"""Tests for the robust function-based model (Quantity, Body, Group, OrbitSystem)."""

import numpy as np
import pytest

from astronim import (
    Body,
    ColorQuantity,
    FixedOrbits,
    Group,
    OrbitSystem,
    Quantity,
    Switch,
    TimeMap,
)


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
        assert np.isclose((a ** 2)(0.0), 4.0)

    def test_ramp(self):
        q = Quantity.ramp(0.0, 1.0, 0.0, 10.0, ease="linear")
        assert np.isclose(q(0.5), 5.0)

    def test_bad_interp_kind(self):
        with pytest.raises(ValueError):
            Quantity.interp([0.0, 1.0], [1.0, 2.0], kind="bogus")

    def test_log_needs_positive(self):
        with pytest.raises(ValueError):
            Quantity.interp([0.0, 1.0], [1.0, -1.0], kind="log")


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


class TestGroup:
    """Test the Kepler Group node."""

    def test_mass_at(self):
        a = Body("a", mass=2.0)
        b = Body("b", mass=1.0)
        g = Group(a, b, sep=10.0)
        assert np.isclose(g.mass_at(0.0), 3.0)

    def test_children(self):
        a = Body("a")
        b = Body("b")
        g = Group(a, b, sep=10.0)
        assert g.children() == (a, b)

    def test_from_peri_apo(self):
        a = Body("a")
        b = Body("b")
        g = Group.from_peri_apo(a, b, peri=5.0, apo=15.0)
        assert np.isclose(g.sep(0.0), 10.0)
        assert np.isclose(g.ecc(0.0), 0.5)

    def test_bad_direction(self):
        with pytest.raises(ValueError):
            Group(Body("a"), Body("b"), sep=10.0, direction=0)


class TestSwitch:
    """Test the Switch node."""

    def test_stage_active(self):
        a = Body("a")
        b = Body("b")
        sw = Switch([a, b], times=[5.0])
        assert sw.stage_active(0, 0.0)
        assert not sw.stage_active(0, 10.0)
        assert not sw.stage_active(1, 0.0)
        assert sw.stage_active(1, 10.0)

    def test_mass_at(self):
        a = Body("a", mass=2.0)
        b = Body("b", mass=3.0)
        sw = Switch([a, b], times=[5.0])
        assert np.isclose(sw.mass_at(0.0), 2.0)
        assert np.isclose(sw.mass_at(10.0), 3.0)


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


class TestOrbitSystem:
    """Test the top-level OrbitSystem."""

    def _binary(self):
        a = Body("a", mass=2.0)
        b = Body("b", mass=1.0)
        g = Group(a, b, sep=10.0, name="bin")
        return OrbitSystem(g, TimeMap.linear(0.0, 100.0), speed=FixedOrbits("bin", 2))

    def test_build(self):
        sys = self._binary()
        assert len(sys.bodies) == 2
        assert len(sys.groups) == 1

    def test_evaluate(self):
        sys = self._binary()
        frame = sys.evaluate(0.5)
        assert set(frame.pos.keys()) == set(sys.nodes)
        assert set(frame.radius.keys()) == set(sys.bodies)
        assert set(frame.props.keys()) == set(sys.bodies)

    def test_check_layout_clean(self):
        sys = self._binary()
        assert sys.check_layout() == []

    def test_duplicate_names_raise(self):
        a = Body("x")
        b = Body("x")
        g = Group(a, b, sep=10.0)
        with pytest.raises(ValueError):
            OrbitSystem(g, TimeMap.linear(0.0, 1.0))

    def test_bad_clock(self):
        a = Body("a")
        b = Body("b")
        g = Group(a, b, sep=10.0)
        with pytest.raises(ValueError):
            OrbitSystem(g, TimeMap.linear(0.0, 1.0), clock="bogus")

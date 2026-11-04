"""Tests for the Group, OrbitGroup, RingGroup and Switch tree nodes."""

import numpy as np
import pytest

from astronim import Body, OrbitGroup, RingGroup, Switch


class TestOrbitGroup:
    """Test the Kepler OrbitGroup node."""

    def test_mass_at(self):
        a = Body("a", mass=2.0)
        b = Body("b", mass=1.0)
        g = OrbitGroup(a, b, sep=10.0)
        assert np.isclose(g.mass_at(0.0), 3.0)

    def test_children(self):
        a = Body("a")
        b = Body("b")
        g = OrbitGroup(a, b, sep=10.0)
        assert g.children() == (a, b)

    def test_from_peri_apo(self):
        a = Body("a")
        b = Body("b")
        g = OrbitGroup.from_peri_apo(a, b, peri=5.0, apo=15.0)
        assert np.isclose(g.sep(0.0), 10.0)
        assert np.isclose(g.ecc(0.0), 0.5)

    def test_bad_direction(self):
        with pytest.raises(ValueError):
            OrbitGroup(Body("a"), Body("b"), sep=10.0, direction=0)

    def test_default_name(self):
        a = Body("a")
        b = Body("b")
        g = OrbitGroup(a, b, sep=10.0)
        assert g.name == "(a+b)"

    def test_custom_name(self):
        a = Body("a")
        b = Body("b")
        g = OrbitGroup(a, b, sep=10.0, name="bin")
        assert g.name == "bin"

    def test_walk_includes_children(self):
        a = Body("a")
        b = Body("b")
        g = OrbitGroup(a, b, sep=10.0)
        assert set(g.walk()) == {g, a, b}

    def test_from_peri_apo_rejects_sep(self):
        a = Body("a")
        b = Body("b")
        with pytest.raises(TypeError):
            OrbitGroup.from_peri_apo(a, b, peri=5.0, apo=15.0, sep=10.0)

    def test_from_peri_apo_bad_values(self):
        a = Body("a")
        b = Body("b")
        with pytest.raises(ValueError):
            OrbitGroup.from_peri_apo(a, b, peri=15.0, apo=5.0)


class TestRingGroup:
    """Test the RingGroup node."""

    def test_children(self):
        parent = Body("planet")
        g = RingGroup(parent, [{"inner": 2.0, "outer": 3.0}])
        assert g.children() == (parent,)

    def test_mass_at(self):
        parent = Body("planet", mass=10.0)
        g = RingGroup(parent, [{"inner": 2.0, "outer": 3.0}])
        assert np.isclose(g.mass_at(0.0), 10.0)

    def test_bands(self):
        parent = Body("planet")
        bands = [
            {"inner": 2.0, "outer": 3.0, "color": "#c8a86a"},
            {"inner": 4.0, "outer": 5.0, "color": "#a8c8a8"},
        ]
        g = RingGroup(parent, bands)
        assert g.bands == bands

    def test_default_name(self):
        parent = Body("planet")
        g = RingGroup(parent, [{"inner": 2.0, "outer": 3.0}])
        assert g.name == "ring(planet)"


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

    def test_children(self):
        a = Body("a")
        b = Body("b")
        sw = Switch([a, b], times=[5.0])
        assert sw.children() == (a, b)

    def test_walk_includes_stages(self):
        a = Body("a")
        b = Body("b")
        sw = Switch([a, b], times=[5.0])
        assert set(sw.walk()) == {sw, a, b}

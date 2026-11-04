"""Tests for the Group and Switch tree nodes."""

import numpy as np
import pytest

from astronim import Body, Group, Switch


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

    def test_default_name(self):
        a = Body("a")
        b = Body("b")
        g = Group(a, b, sep=10.0)
        assert g.name == "(a+b)"

    def test_custom_name(self):
        a = Body("a")
        b = Body("b")
        g = Group(a, b, sep=10.0, name="bin")
        assert g.name == "bin"

    def test_walk_includes_children(self):
        a = Body("a")
        b = Body("b")
        g = Group(a, b, sep=10.0)
        assert set(g.walk()) == {g, a, b}

    def test_from_peri_apo_rejects_sep(self):
        a = Body("a")
        b = Body("b")
        with pytest.raises(TypeError):
            Group.from_peri_apo(a, b, peri=5.0, apo=15.0, sep=10.0)

    def test_from_peri_apo_bad_values(self):
        a = Body("a")
        b = Body("b")
        with pytest.raises(ValueError):
            Group.from_peri_apo(a, b, peri=15.0, apo=5.0)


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

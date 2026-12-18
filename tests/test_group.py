"""Tests for the Group, OrbitGroup, ConcentricGroup and Switch tree nodes."""

import numpy as np
import pytest

from astronim import Body, ConcentricGroup, Group, OrbitGroup, Ring, Switch
from astronim.nodes import orbit_group_from_peri_apo
from astronim.placements import ConcentricPlacement, OrbitPlacement, orbit_of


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
        g = orbit_group_from_peri_apo(a, b, peri=5.0, apo=15.0)
        assert np.isclose(g.placement.sep(0.0), 10.0)
        assert np.isclose(g.placement.ecc(0.0), 0.5)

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
            orbit_group_from_peri_apo(a, b, peri=5.0, apo=15.0, sep=10.0)

    def test_from_peri_apo_bad_values(self):
        a = Body("a")
        b = Body("b")
        with pytest.raises(ValueError):
            orbit_group_from_peri_apo(a, b, peri=15.0, apo=5.0)

    def test_the_factory_returns_a_plain_group(self):
        # There is no orbit-specific group class; the placement makes it an orbit.
        g = OrbitGroup(Body("a"), Body("b"), sep=10.0)
        assert type(g) is Group
        assert isinstance(g.placement, OrbitPlacement)

    def test_the_shape_lives_on_the_placement(self):
        g = OrbitGroup(Body("a"), Body("b"), sep=10.0, ecc=0.4, periapsis=0.7, direction=-1, phase=0.3)
        assert np.isclose(g.placement.sep(0.0), 10.0)
        assert np.isclose(g.placement.ecc(0.0), 0.4)
        assert np.isclose(g.placement.periapsis(0.0), 0.7)
        assert g.placement.direction == -1
        assert g.placement.phase0 == 0.3

    def test_each_call_builds_its_own_placement(self):
        # A placement holds one group's shape, so it must not be shared.
        a, b = Body("a"), Body("b")
        g1 = OrbitGroup(a, b, sep=10.0)
        g2 = OrbitGroup(a, b, sep=20.0)
        assert g1.placement is not g2.placement


class TestOrbitOf:
    """Test the generic "does this group have an orbit?" query."""

    def test_an_orbit_group_has_one(self):
        g = OrbitGroup(Body("a"), Body("b"), sep=10.0)
        assert orbit_of(g) is g.placement

    def test_a_concentric_group_has_none(self):
        g = ConcentricGroup([Body("p"), Ring("r", inner=2.0, outer=3.0)])
        assert orbit_of(g) is None

    def test_a_plain_group_has_none(self):
        assert orbit_of(Group([Body("x")])) is None

    def test_a_leaf_has_none(self):
        assert orbit_of(Body("x")) is None


class TestRing:
    """Test the Ring node."""

    def test_children(self):
        r = Ring("r", inner=2.0, outer=3.0)
        assert r.children() == ()

    def test_mass_at(self):
        r = Ring("r", inner=2.0, outer=3.0)
        assert np.allclose(r.mass_at(np.array([0.0, 1.0])), 0.0)

    def test_radii(self):
        r = Ring("r", inner=2.0, outer=3.0, color="#c8a86a", opacity=0.7)
        assert np.isclose(r.inner(0.0), 2.0)
        assert np.isclose(r.outer(0.0), 3.0)
        assert r.color == "#c8a86a"
        assert r.opacity == 0.7


class TestConcentricGroup:
    """Test the ConcentricGroup node."""

    def test_children(self):
        parent = Body("planet")
        ring = Ring("ring", inner=2.0, outer=3.0)
        g = ConcentricGroup([parent, ring])
        assert g.children() == (parent, ring)

    def test_mass_at(self):
        parent = Body("planet", mass=10.0)
        ring = Ring("ring", inner=2.0, outer=3.0)
        g = ConcentricGroup([parent, ring])
        assert np.isclose(g.mass_at(0.0), 10.0)

    def test_default_name(self):
        parent = Body("planet")
        ring = Ring("ring", inner=2.0, outer=3.0)
        g = ConcentricGroup([parent, ring])
        assert g.name == "concentric(planet+ring)"

    def test_the_factory_returns_a_plain_group(self):
        g = ConcentricGroup([Body("planet"), Ring("ring", inner=2.0, outer=3.0)])
        assert type(g) is Group
        assert isinstance(g.placement, ConcentricPlacement)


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

    def test_none_stage_becomes_an_empty_group(self):
        # A disruption: the body is there, then it is not.
        a = Body("a", mass=2.0)
        sw = Switch([a, None], times=[5.0], name="gone")
        assert len(sw.stages) == 2
        assert sw.stages[1].children() == ()
        assert np.isclose(sw.mass_at(0.0), 2.0)
        assert np.isclose(sw.mass_at(10.0), 0.0)

    def test_none_stage_is_inactive_after_the_switch(self):
        a = Body("a")
        sw = Switch([a, None], times=[5.0])
        assert sw.stage_active(0, 0.0)
        assert not sw.stage_active(0, 10.0)
        assert sw.stage_active(1, 10.0)

    def test_none_first_stage(self):
        # A body that appears partway through.
        a = Body("a", mass=3.0)
        sw = Switch([None, a], times=[5.0])
        assert np.isclose(sw.mass_at(0.0), 0.0)
        assert np.isclose(sw.mass_at(10.0), 3.0)

    def test_none_stage_gets_a_unique_name(self):
        a = Body("a")
        sw = Switch([a, None], times=[5.0], name="gone")
        assert sw.stages[1].name == "gone[1]"

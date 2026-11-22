"""Tests for the Group, OrbitGroup, ConcentricGroup and Switch tree nodes."""

import numpy as np
import pytest

from astronim import Body, ConcentricGroup, OrbitGroup, Ring, Switch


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


class TestOrbitSplit:
    """The ``split`` parameter: who moves when the masses change."""

    def _system(self, split):
        from astronim import Quantity, System, TimeMap

        mass = Quantity.step(50.0, 15.0, 1.4)
        a = Body("a", mass, radius=0.1)
        b = Body("b", 10.0, radius=0.1)
        g = OrbitGroup(a, b, sep=3.0, split=split, name="bin")
        return System(g, TimeMap.linear(0.0, 100.0)), a, b

    def test_default_split_follows_the_masses(self):
        # Without a split the barycentre is pinned at the origin, so a
        # mass change moves the bodies.
        sys, a, b = self._system(None)
        before = sys.evaluate(sys.time_map.inverse(49.0))
        after = sys.evaluate(sys.time_map.inverse(51.0))
        assert np.linalg.norm(after.pos[b] - before.pos[b]) > 0.1

    def test_fixed_split_pins_the_bodies(self):
        # With a split the bodies keep their distances from the centre,
        # so a mass change moves the barycentre instead.  (They still
        # orbit, so compare the radii, not the absolute positions.)
        sys, a, b = self._system(0.4)
        before = sys.evaluate(sys.time_map.inverse(49.0))
        after = sys.evaluate(sys.time_map.inverse(51.0))
        g = sys.find("bin")
        ra0 = np.linalg.norm(before.pos[a] - before.pos[g])
        ra1 = np.linalg.norm(after.pos[a] - after.pos[g])
        rb0 = np.linalg.norm(before.pos[b] - before.pos[g])
        rb1 = np.linalg.norm(after.pos[b] - after.pos[g])
        assert np.isclose(ra0, ra1, atol=1e-6)
        assert np.isclose(rb0, rb1, atol=1e-6)

    def test_fixed_split_moves_the_barycentre(self):
        sys, a, b = self._system(0.4)
        before = sys.evaluate(sys.time_map.inverse(49.0))
        after = sys.evaluate(sys.time_map.inverse(51.0))

        def com(frame, t):
            ma = float(a.mass_at(t))
            mb = float(b.mass_at(t))
            return (ma * frame.pos[a] + mb * frame.pos[b]) / (ma + mb)

        assert np.linalg.norm(com(after, 51.0) - com(before, 49.0)) > 1.0

    def test_split_sets_the_distance_ratio(self):
        # split=0.4 means child a sits 0.4 of the separation from the
        # group's centre, and child b the remaining 0.6.
        sys, a, b = self._system(0.4)
        frame = sys.evaluate(0.0)
        centre = frame.pos[sys.find("bin")]
        ra = np.linalg.norm(frame.pos[a] - centre)
        rb = np.linalg.norm(frame.pos[b] - centre)
        assert np.isclose(ra / (ra + rb), 0.4, atol=1e-6)

    def test_split_accepts_a_quantity(self):
        from astronim import Quantity, System, TimeMap

        a = Body("a", 1.0, radius=0.1)
        b = Body("b", 1.0, radius=0.1)
        split = Quantity.interp([0.0, 100.0], [0.2, 0.8], kind="linear")
        g = OrbitGroup(a, b, sep=3.0, split=split, name="bin")
        sys = System(g, TimeMap.linear(0.0, 100.0))
        f0, f1 = sys.evaluate(0.0), sys.evaluate(1.0)
        c0, c1 = f0.pos[g], f1.pos[g]
        r0 = np.linalg.norm(f0.pos[a] - c0) / np.linalg.norm(f0.pos[a] - f0.pos[b])
        r1 = np.linalg.norm(f1.pos[a] - c1) / np.linalg.norm(f1.pos[a] - f1.pos[b])
        assert np.isclose(r0, 0.2, atol=1e-6)
        assert np.isclose(r1, 0.8, atol=1e-6)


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

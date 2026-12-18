"""Tests for the System base class and the orbit placement."""

import numpy as np
import pytest

from astronim import (
    Body,
    FixedOrbits,
    Group,
    OrbitGroup,
    OrbitPlacement,
    Switch,
    System,
    TimeMap,
)


def _binary():
    a = Body("a", mass=2.0)
    b = Body("b", mass=1.0)
    g = OrbitGroup(a, b, sep=10.0, name="bin")
    return System(
        g,
        TimeMap.linear(0.0, 100.0),
        speed=FixedOrbits("bin", 2),
    )


class TestSystemBase:
    """Test the shared System base class."""

    def test_plain_body_evaluates(self):
        sys = System(Body("x"), TimeMap.linear(0.0, 1.0))
        frame = sys.evaluate(0.5)
        assert set(frame.pos.keys()) == set(sys.nodes)
        assert set(frame.radius.keys()) == set(sys.nodes_of(Body))

    def test_get_node_by_name(self):
        sys = _binary()
        assert sys.get_node_by_name("a").name == "a"
        assert sys.get_node_by_name("b").name == "b"
        assert sys.get_node_by_name("bin").name == "bin"

    def test_resolve_name(self):
        sys = _binary()
        node = sys.resolve("bin")
        assert node.name == "bin"

    def test_resolve(self):
        sys = _binary()
        node = sys.nodes_of(Body)[0]
        assert sys.resolve(node) is node

    def test_host_group(self):
        sys = _binary()
        a = sys.get_node_by_name("a")
        assert sys.host_group(a).name == "bin"

    def test_s_at(self):
        sys = _binary()
        assert np.isclose(sys.s_at(50.0), 0.5, atol=1e-3)

    def test_tree_str(self):
        sys = _binary()
        out = sys.tree_str()
        assert "bin" in out
        assert "a" in out
        assert "b" in out

    def test_duplicate_names_raise(self):
        a = Body("x")
        b = Body("x")
        g = OrbitGroup(a, b, sep=10.0)
        with pytest.raises(ValueError):
            System(g, TimeMap.linear(0.0, 1.0))

    def test_shared_node_raises(self):
        shared = Body("shared")
        g = OrbitGroup(shared, Body("b"), sep=10.0)
        g2 = OrbitGroup(shared, Body("c"), sep=10.0)
        with pytest.raises(ValueError):
            System(OrbitGroup(g, g2, sep=20.0), TimeMap.linear(0.0, 1.0))


class TestOrbitPlacement:
    """Test the OrbitPlacement attached to a System."""

    def test_build(self):
        sys = _binary()
        assert len(sys.nodes_of(Body)) == 2
        assert len(sys.nodes_of(Group)) == 1

    def test_an_unbound_eccentricity_is_rejected(self):
        # ``ecc=1.5`` used to build, print ``e=1.50`` and draw the ``ecc=0.99``
        # ellipse: a wrong picture with no error.  The 0.99 cap stays for
        # values in range, so only the unbound ones raise.
        for bad in (-0.1, 1.0, 1.5):
            with pytest.raises(ValueError, match="unbound orbits are not supported"):
                OrbitGroup(Body("a"), Body("b"), sep=10.0, ecc=bad)
        g = OrbitGroup(Body("a"), Body("b"), sep=10.0, ecc=0.995)
        assert np.isclose(float(g.placement.ecc(0.0)), 0.995)

    def test_evaluate(self):
        sys = _binary()
        frame = sys.evaluate(0.5)
        assert set(frame.pos.keys()) == set(sys.nodes)
        assert set(frame.radius.keys()) == set(sys.nodes_of(Body))
        assert set(frame.props.keys()) == set(sys.nodes_of(Body))

    def test_evaluate_without_props(self):
        sys = _binary()
        frame = sys.evaluate(0.5, with_props=False)
        assert set(frame.pos.keys()) == set(sys.nodes)
        assert frame.radius == {}
        assert frame.props == {}

    def test_check_layout_clean(self):
        sys = _binary()
        assert sys.check_layout() == []

    def test_bad_clock(self):
        with pytest.raises(ValueError):
            OrbitPlacement(1.0, clock="bogus")

    def test_switch_evaluation(self):
        a = Body("a", mass=2.0)
        b = Body("b", mass=1.0)
        merged = Body("merged", mass=3.0)
        sw = Switch([OrbitGroup(a, b, sep=10.0, name="bin"), merged], times=[50.0])
        sys = System(sw, TimeMap.linear(0.0, 100.0))
        frame = sys.evaluate(0.25)
        assert frame.active[sys.get_node_by_name("bin")].all()
        assert not frame.active[sys.get_node_by_name("merged")].any()
        frame = sys.evaluate(0.75)
        assert not frame.active[sys.get_node_by_name("bin")].any()
        assert frame.active[sys.get_node_by_name("merged")].all()

    def test_orbit_state(self):
        sys = _binary()
        g = sys.get_node_by_name("bin")
        st = g.placement.orbit_state(g, 0.0)
        assert "a" in st
        assert "e" in st
        assert "r" in st

    def test_placement_is_prepared(self):
        a = Body("a")
        b = Body("b")
        g = OrbitGroup(a, b, sep=10.0)
        sys = System(g, TimeMap.linear(0.0, 1.0))
        assert g.placement.system is sys
        assert g.placement.phase is not None

    def test_speed_applied_to_placement(self):
        a = Body("a", mass=2.0)
        b = Body("b", mass=1.0)
        g = OrbitGroup(a, b, sep=10.0, name="bin")
        System(
            g,
            TimeMap.linear(0.0, 100.0),
            speed=FixedOrbits("bin", 2),
        )
        mech = g.placement
        assert isinstance(mech.speed, FixedOrbits)
        assert np.isclose(mech.orbits_completed(1.0), 2.0, atol=1e-3)

    def test_a_non_positive_orbit_count_is_rejected(self):
        # ``FixedOrbits(ref, 0)`` used to build and then freeze the scene: the
        # speed factor is zero, so nothing moves and nothing says why.
        for bad in (0, -3):
            with pytest.raises(ValueError, match="n must be positive"):
                FixedOrbits("bin", bad)

    def test_elements_does_not_need_the_phase_table(self):
        # ``elements`` is shape only, so it is valid before ``k`` exists.
        a = Body("a", mass=2.0)
        b = Body("b", mass=1.0)
        g = OrbitGroup(a, b, sep=10.0, name="bin")
        System(g, TimeMap.linear(0.0, 100.0))
        mech = g.placement
        mech.k = None
        el = mech.elements(g, np.array([0.0]))
        assert "M" not in el
        assert np.isclose(float(el["a"][0]), 10.0)

    def test_k_is_frozen_when_the_phase_is_rebuilt(self):
        # An event rebuilds the table; ``k`` must not move with it.
        sys = _binary()
        g = sys.get_node_by_name("bin")
        mech = g.placement
        k = mech.k
        mech.sep = mech.sep.then(50.0, 6.0)
        mech.rebuild()
        assert mech.k == k

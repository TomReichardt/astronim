"""Tests for the System base class and the OrbitMechanics."""

import numpy as np
import pytest

from astronim import (
    Body,
    FixedOrbits,
    Group,
    OrbitGroup,
    OrbitMechanics,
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
        # A System with just a leaf (no mechanics) evaluates fine.
        sys = System(Body("x"), TimeMap.linear(0.0, 1.0))
        frame = sys.evaluate(0.5)
        assert set(frame.pos.keys()) == set(sys.nodes)
        assert set(frame.radius.keys()) == set(sys.nodes_of(Body))

    def test_find(self):
        sys = _binary()
        assert sys.find("a").name == "a"
        assert sys.find("b").name == "b"
        assert sys.find("bin").name == "bin"

    def test_resolve_name(self):
        sys = _binary()
        node = sys.resolve("bin")
        assert node.name == "bin"

    def test_resolve_node(self):
        sys = _binary()
        node = sys.nodes_of(Body)[0]
        assert sys.resolve(node) is node

    def test_host_group(self):
        sys = _binary()
        a = sys.find("a")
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


class TestOrbitMechanics:
    """Test the OrbitMechanics attached to a System."""

    def test_build(self):
        sys = _binary()
        assert len(sys.nodes_of(Body)) == 2
        assert len(sys.nodes_of(Group)) == 1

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
            OrbitMechanics(clock="bogus")

    def test_switch_evaluation(self):
        a = Body("a", mass=2.0)
        b = Body("b", mass=1.0)
        merged = Body("merged", mass=3.0)
        sw = Switch([OrbitGroup(a, b, sep=10.0, name="bin"), merged], times=[50.0])
        sys = System(sw, TimeMap.linear(0.0, 100.0))
        frame = sys.evaluate(0.25)
        # Early: the binary is active, merged is not.
        assert frame.active[sys.find("bin")].all()
        assert not frame.active[sys.find("merged")].any()
        frame = sys.evaluate(0.75)
        assert not frame.active[sys.find("bin")].any()
        assert frame.active[sys.find("merged")].all()

    def test_orbit_state(self):
        sys = _binary()
        st = sys.mechanics_for(OrbitPlacement).orbit_state("bin", 0.0)
        assert "a" in st
        assert "e" in st
        assert "r" in st

    def test_auto_detect_mechanics(self):
        a = Body("a")
        b = Body("b")
        g = OrbitGroup(a, b, sep=10.0)
        sys = System(g, TimeMap.linear(0.0, 1.0))
        assert OrbitPlacement in sys.mechanics
        assert isinstance(sys.mechanics[OrbitPlacement], OrbitMechanics)

    def test_speed_applied_to_mechanics(self):
        # A top-level speed policy is applied to the orbital mechanics.
        a = Body("a", mass=2.0)
        b = Body("b", mass=1.0)
        g = OrbitGroup(a, b, sep=10.0, name="bin")
        sys = System(
            g,
            TimeMap.linear(0.0, 100.0),
            speed=FixedOrbits("bin", 2),
        )
        mech = sys.mechanics_for(OrbitPlacement)
        assert isinstance(mech.speed, FixedOrbits)
        # The reference group completes ~2 orbits over the animation.
        assert np.isclose(mech.orbits_completed("bin", 1.0), 2.0, atol=1e-3)

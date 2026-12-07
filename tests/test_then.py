"""Tests for ``Then`` and ``Free``: a group's motion law changing at a time."""

import numpy as np
import pytest

from astronim import Body, Free, Group, OrbitGroup, Supernova, System, TimeMap
from astronim.placements import OrbitPlacement, Placement, orbit_of

T_BOOM = 7.0
T_END = 20.0


class Fixed(Placement):
    """A stub placement: every child at a fixed x offset."""

    def __init__(self, x):
        self.x = x

    def layout(self, group, ctx):
        return {c: ctx.c + np.array([self.x, 0.0, 0.0]) for c in group.children()}


def _pair():
    return Body("a"), Body("b")


def _system(placement, t_end=T_END, **kwargs):
    a, b = _pair()
    g = Group((a, b), placement=placement, name="g")
    return System(g, TimeMap.linear(0.0, t_end), **kwargs), g, a, b


def _type_ia(clock="screen", log=False, orbits=6):
    donor = Body("donor", 2.0, radius=0.3)
    wd = Body("wd", 1.0, radius=0.1)
    orbit = OrbitPlacement(1.2, clock=clock)
    binary = OrbitGroup(donor, wd, sep=1.2, name="binary")
    boom = Supernova(wd, t=T_BOOM)
    binary.placement = orbit.then(boom.t, Free())
    sysm = System(
        binary,
        TimeMap.linear(0.0, T_END),
        speed=__import__("astronim").FixedOrbits("binary", orbits),
        events=[boom],
        log=log,
    )
    return sysm, binary, donor, wd, orbit


class TestThen:
    """``Then`` blends two layouts at a simulation time."""

    def test_first_before_the_switch_and_second_from_it(self):
        sysm, g, a, _ = _system(Fixed(1.0).then(0.5, Fixed(2.0)))
        assert np.isclose(sysm.evaluate(float(sysm.s_at(0.2))).pos[a][0], 1.0)
        assert np.isclose(sysm.evaluate(float(sysm.s_at(0.5))).pos[a][0], 2.0)
        assert np.isclose(sysm.evaluate(float(sysm.s_at(0.9))).pos[a][0], 2.0)

    def test_nested_thens_split_the_windows(self):
        pa, pb, pc = Fixed(1.0), Fixed(2.0), Fixed(3.0)
        sysm, g, a, _ = _system(pa.then(0.5, pb).then(0.7, pc))
        assert pa.window == (-np.inf, 0.5)
        assert pb.window == (0.5, 0.7)
        assert pc.window == (0.7, np.inf)
        for t, x in ((0.2, 1.0), (0.6, 2.0), (0.9, 3.0)):
            assert np.isclose(sysm.evaluate(float(sysm.s_at(t))).pos[a][0], x)

    def test_a_placement_cannot_be_used_twice(self):
        p = Fixed(1.0)
        p.then(0.5, Free())
        with pytest.raises(ValueError, match="only be used in one then"):
            p.then(0.6, Free())

    def test_a_switch_at_the_first_sample_raises(self):
        with pytest.raises(ValueError, match="at or before the first sample"):
            _system(Fixed(1.0).then(0.0, Free()))

    def test_a_switch_past_the_end_is_a_no_op(self):
        sysm, g, a, _ = _system(Fixed(1.0).then(1e6, Fixed(2.0)))
        assert np.isclose(sysm.evaluate(1.0).pos[a][0], 1.0)

    def test_placements_covering_different_children_raise(self):
        class OnlyFirst(Placement):
            def layout(self, group, ctx):
                return {group.children()[0]: ctx.c}

        sysm, g, a, _ = _system(Fixed(1.0).then(0.5, OnlyFirst()))
        with pytest.raises(ValueError, match="must place the same children"):
            sysm.evaluate(0.9)

    def test_system_holds_the_leaves_not_the_composite(self):
        sysm, g, a, _ = _system(Fixed(1.0).then(0.5, Fixed(2.0)))
        assert [type(p).__name__ for p in sysm.placements] == ["Fixed", "Fixed"]

    def test_tree_str_shows_the_leaves(self):
        sysm, binary, *_ = _type_ia()
        assert "Group[OrbitPlacement>Free]" in sysm.tree_str(0.0)


class TestTypeIa:
    """A released orbit: the survivor drifts, the destroyed star is gone."""

    def test_the_donor_is_placed_continuously(self):
        sysm, binary, donor, *_ = _type_ia()
        s0 = float(sysm.s_at(T_BOOM))
        eps = 1e-6
        before = sysm.evaluate(s0 - eps).pos[donor]
        after = sysm.evaluate(s0 + eps).pos[donor]
        assert np.linalg.norm(after - before) < 1e-3

    def test_the_drift_is_a_straight_line(self):
        sysm, binary, donor, *_ = _type_ia()
        s0 = float(sysm.s_at(T_BOOM))
        fr = sysm.evaluate(np.array([s0 + 0.05, s0 + 0.10, s0 + 0.15]))
        off = fr.pos[donor] - fr.pos[binary]
        d1, d2 = off[1] - off[0], off[2] - off[1]
        assert np.linalg.norm(np.cross(d1, d2)) < 1e-12
        assert np.allclose(d1, d2)

    def test_the_drift_is_tangent_to_the_orbit(self):
        sysm, binary, donor, *_ = _type_ia(orbits=40)
        s0 = float(sysm.s_at(T_BOOM))
        fr = sysm.evaluate(np.array([s0, s0 + 0.01]))
        p = fr.pos[donor][0] - fr.pos[binary][0]
        v = (fr.pos[donor][1] - fr.pos[binary][1]) - p
        cos = abs(np.dot(p, v) / (np.linalg.norm(p) * np.linalg.norm(v)))
        # Tangent means perpendicular to the radius: the angle is pi/2.
        assert abs(np.arccos(np.clip(cos, -1.0, 1.0)) - np.pi / 2) < 1e-2

    @pytest.mark.parametrize("clock", ["screen", "simulation"])
    @pytest.mark.parametrize("log", [False, True])
    def test_the_phase_is_flat_after_the_blast(self, clock, log):
        sysm, binary, donor, wd, orbit = _type_ia(clock=clock, log=log)
        s0 = float(sysm.s_at(T_BOOM))
        after = orbit.phase[sysm.s_grid >= s0 + 1e-9]
        assert np.allclose(after, orbit.phase[-1])

    def test_fixed_orbits_counts_orbits_before_the_blast(self):
        sysm, binary, donor, wd, orbit = _type_ia(orbits=6)
        s0 = float(sysm.s_at(T_BOOM))
        i = int(np.searchsorted(sysm.s_grid, s0))
        assert np.isclose(orbit.k * orbit.phase[i] / (2 * np.pi), 6.0, atol=0.05)

    def test_the_log_map_is_built_from_the_orbit(self):
        sysm, binary, donor, wd, orbit = _type_ia(log=True)
        assert sysm.log_map is not None
        assert np.isfinite(sysm.log_map(1.2))

    def test_no_frame_contains_a_non_finite_value(self):
        sysm, binary, donor, wd, orbit = _type_ia()
        fr = sysm.evaluate(np.linspace(0.0, 1.0, 40))
        for node, pos in fr.pos.items():
            assert np.all(np.isfinite(pos)), node.name

    def test_the_destroyed_star_stops_existing(self):
        # ``exists`` is the one statement; radius and opacity are left alone.
        sysm, binary, donor, wd, orbit = _type_ia()
        t = T_END + 1e-9
        assert not wd.exists_at(t).any()
        assert float(wd.mass_at(t)) == 0.0
        assert float(wd.props["radius"](t)) == 0.1
        assert float(wd.props["opacity"](t)) == 1.0

    def test_orbit_of_finds_the_orbit_through_the_composite(self):
        sysm, binary, donor, wd, orbit = _type_ia()
        assert orbit_of(binary) is orbit


class TestFree:
    """``Free`` needs a handover and can override a child's velocity."""

    def test_a_bare_free_raises(self):
        a, b = _pair()
        g = Group((a, b), placement=Free(), name="g")
        sysm = System(g, TimeMap.linear(0.0, 1.0))
        with pytest.raises(RuntimeError, match="needs a then to hand it a starting state"):
            sysm.evaluate(0.5)

    def test_velocity_overrides_one_child_only(self):
        a, b = _pair()
        g = Group((a, b), placement=Fixed(1.0).then(0.5, Free(velocity={a: np.array([0.0, 3.0, 0.0])})), name="g")
        sysm = System(g, TimeMap.linear(0.0, 1.0))
        s0 = float(sysm.s_at(0.5))
        fr = sysm.evaluate(np.array([s0, s0 + 0.1]))
        da = fr.pos[a][1] - fr.pos[a][0]
        db = fr.pos[b][1] - fr.pos[b][0]
        assert np.isclose(da[1], 0.3)
        assert np.isclose(db[1], 0.0)


class TestNothingRemains:
    """``Supernova(mass=None)`` steps the star out of existence."""

    def test_a_lone_star_leaves_nothing(self):
        star = Body("star", 2.0, radius=0.5)
        boom = Supernova(star, t=0.5)
        sysm = System(star, TimeMap.linear(0.0, 1.0), events=[boom])
        assert float(star.mass_at(0.4)) == 2.0
        assert float(star.mass_at(0.6)) == 0.0
        assert star.exists_at(0.4).all()
        assert not star.exists_at(0.6).any()
        # The props are not stepped: ``exists`` is the whole statement.
        assert float(star.props["radius"](0.6)) == 0.5
        assert float(star.props["opacity"](0.6)) == 1.0
        assert np.all(np.isfinite(sysm.evaluate(0.9).pos[star]))

    def test_a_remnant_still_steps(self):
        star = Body("star", 2.0, radius=0.5)
        boom = Supernova(star, t=0.5, mass=1.4)
        System(star, TimeMap.linear(0.0, 1.0), events=[boom])
        assert float(star.mass_at(0.6)) == 1.4

    def test_a_remnant_with_no_mass_raises(self):
        star = Body("star", 2.0)
        with pytest.raises(ValueError, match="cannot also set remnant"):
            Supernova(star, t=0.5, remnant={"radius": 1e-5})

    def test_mass_loss_refuses_a_total_disruption(self):
        from astronim import mass_loss

        a, b = Body("a", 2.0), Body("b", 1.0)
        g = OrbitGroup(a, b, sep=1.0, name="g")
        boom = Supernova(a, t=0.5)
        g.respond_to(boom, mass_loss)
        with pytest.raises(ValueError, match="total disruption ends the orbit"):
            System(g, TimeMap.linear(0.0, 1.0), events=[boom])


class TestZeroRadius:
    """A radius of exactly 0 draws nothing; a tiny positive one draws at the minimum."""

    def test_drawn_radius(self):
        from astronim.render.base import drawn_radius

        assert drawn_radius(0.0, 0.03) == 0.0
        assert drawn_radius(1e-9, 0.03) == 0.03
        assert drawn_radius(0.5, 0.03) == 0.5

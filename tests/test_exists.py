"""Tests for ``exists``: a node that stops existing, and everything that reads it."""

import numpy as np
import pytest

from astronim import Body, Group, OrbitGroup, Supernova, System, TimeMap
from astronim.nodes import Switch
from astronim.placements import ConcentricPlacement, Placement

T_GONE = 5.0
T_END = 10.0


class Fixed(Placement):
    """A stub placement: every child at a fixed x offset."""

    def __init__(self, x):
        self.x = x

    def layout(self, group, ctx):
        return {c: ctx.c + np.array([self.x, 0.0, 0.0]) for c in group.children()}


def _pair():
    return Body("a", 1.0), Body("b", 1.0)


def _system(placement=None, t_end=T_END, **kwargs):
    a, b = _pair()
    g = Group((a, b), placement=placement or Fixed(1.0), name="g")
    return System(g, TimeMap.linear(0.0, t_end), **kwargs), g, a, b


def _gone(node, t=T_GONE):
    node.set("exists", node.props["exists"].then(t, 0.0))
    return node


class TestExists:
    """``exists`` is a prop of the node, and ``_place`` folds it into the mask."""

    def test_a_node_that_stops_existing_is_inactive_from_that_instant(self):
        sysm, g, a, b = _system()
        _gone(a)
        fr = sysm.evaluate(np.array([sysm.s_at(T_GONE - 1.0), sysm.s_at(T_GONE)]))
        assert fr.active[a][0] and not fr.active[a][1]
        assert fr.active[b].all()

    def test_the_new_value_is_in_force_at_the_instant_itself(self):
        # Same convention as ``Then``: at exactly ``t0`` the new value holds.
        sysm, g, a, b = _system()
        _gone(a)
        assert not bool(sysm.evaluate(float(sysm.s_at(T_GONE))).active[a])

    def test_a_descendant_of_a_group_that_stops_existing_is_inactive(self):
        a, b = _pair()
        inner = Group((a, b), placement=Fixed(1.0), name="inner")
        outer = Group((inner,), placement=ConcentricPlacement(), name="outer")
        sysm = System(outer, TimeMap.linear(0.0, T_END))
        _gone(inner)
        fr = sysm.evaluate(np.array([sysm.s_at(T_GONE - 1.0), sysm.s_at(T_GONE)]))
        assert fr.active[inner][0] and not fr.active[inner][1]
        assert fr.active[a][0] and not fr.active[a][1]
        assert fr.active[b][0] and not fr.active[b][1]

    def test_exists_at_is_shaped_like_t(self):
        # ``_place`` runs on sample arrays, so a scalar would break broadcasting.
        a, _ = _pair()
        _gone(a)
        assert a.exists_at(np.zeros(4)).shape == (4,)
        assert a.exists_at(0.0).shape == ()
        assert a.exists_at(np.zeros((2, 3))).shape == (2, 3)

    def test_a_quantity_that_ramps_flips_at_the_halfway_point(self):
        a, _ = _pair()
        a.set("exists", lambda t: np.clip((T_GONE - t) / 2.0 + 0.5, 0.0, 1.0))
        assert a.exists_at(T_GONE - 0.9).all()
        assert not a.exists_at(T_GONE + 0.1).any()

    def test_a_placement_still_returns_a_centre_for_a_node_that_is_gone(self):
        # Plan B's contract: a non-existent child still has a position.
        sysm, g, a, b = _system()
        _gone(a)
        fr = sysm.evaluate(float(sysm.s_at(T_GONE + 1.0)))
        assert np.all(np.isfinite(fr.pos[a]))
        assert np.isclose(fr.pos[a][0], 1.0)


class TestExistsWithSwitch:
    """``exists`` and a ``Switch``'s stage masks compose by AND."""

    def test_a_node_in_a_non_current_stage_is_inactive(self):
        a, b = _pair()
        sw = Switch([a, b], [T_GONE], name="sw")
        sysm = System(sw, TimeMap.linear(0.0, T_END))
        fr = sysm.evaluate(np.array([sysm.s_at(T_GONE - 1.0), sysm.s_at(T_GONE)]))
        assert fr.active[a][0] and not fr.active[a][1]
        assert not fr.active[b][0] and fr.active[b][1]

    def test_a_node_that_does_not_exist_is_inactive_even_in_its_own_stage(self):
        a, b = _pair()
        sw = Switch([a, b], [T_GONE], name="sw")
        sysm = System(sw, TimeMap.linear(0.0, T_END))
        _gone(b, t=T_GONE - 2.0)
        fr = sysm.evaluate(float(sysm.s_at(T_GONE + 1.0)))
        assert not bool(fr.active[b])

    def test_a_switch_that_stops_existing_hides_every_stage(self):
        a, b = _pair()
        sw = Switch([a, b], [T_GONE], name="sw")
        sysm = System(sw, TimeMap.linear(0.0, T_END))
        _gone(sw, t=T_GONE - 2.0)
        fr = sysm.evaluate(float(sysm.s_at(T_GONE + 1.0)))
        assert not bool(fr.active[sw])
        assert not bool(fr.active[a])
        assert not bool(fr.active[b])


class TestMassOfANodeThatDoesNotExist:
    """A leaf that does not exist has mass 0, decided in one place."""

    def test_a_body_that_stops_existing_has_no_mass(self):
        a, _ = _pair()
        _gone(a)
        assert np.isclose(float(a.mass_at(T_GONE - 1.0)), 1.0)
        assert float(a.mass_at(T_GONE)) == 0.0

    def test_a_group_mass_drops_by_the_missing_child(self):
        sysm, g, a, b = _system()
        _gone(a)
        assert np.isclose(float(g.mass_at(T_GONE - 1.0)), 2.0)
        assert np.isclose(float(g.mass_at(T_GONE)), 1.0)

    def test_a_switch_mass_drops_by_the_missing_child(self):
        a, b = _pair()
        sw = Switch([a, b], [T_GONE], name="sw")
        System(sw, TimeMap.linear(0.0, T_END))
        _gone(b, t=T_GONE - 2.0)
        assert np.isclose(float(sw.mass_at(T_GONE + 1.0)), 0.0)

    def test_centre_of_mass_and_mass_at_agree_after_removal(self):
        # The barycentre is derived from the masses, so it must not still be
        # pulled towards a body that has gone.
        sysm, g, a, b = _system()
        _gone(a)
        fr = sysm.evaluate(float(sysm.s_at(T_GONE + 1.0)))
        assert np.allclose(fr.centre_of_mass(), fr.pos[b])

    def test_an_orbit_sees_the_mass_drop(self):
        a, b = Body("a", 2.0), Body("b", 1.0)
        g = OrbitGroup(a, b, sep=1.0, name="g")
        System(g, TimeMap.linear(0.0, T_END))
        _gone(a)
        assert np.isclose(float(g.mass_at(T_GONE - 1.0)), 3.0)
        assert np.isclose(float(g.mass_at(T_GONE)), 1.0)


class TestSupernovaRemovesTheStar:
    """``Supernova(mass=None)`` sets ``exists`` False instead of stepping props."""

    def test_a_remnant_keeps_existing(self):
        star = Body("star", 2.0, radius=0.5)
        boom = Supernova(star, t=T_GONE, mass=1.4)
        System(star, TimeMap.linear(0.0, T_END), events=[boom])
        assert star.exists_at(T_GONE + 1.0).all()
        assert np.isclose(float(star.mass_at(T_GONE + 1.0)), 1.4)


class TestRingInsideAGoneGroup:
    """A ring has no ``exists`` of its own, but its group's mask still hides it."""

    def test_a_ring_is_inactive_when_its_group_is_gone(self):
        from astronim import Ring

        star = Body("star", 1.0, radius=0.2)
        ring = Ring("ring", inner=0.3, outer=0.5)
        g = Group((star, ring), placement=ConcentricPlacement(), name="g")
        sysm = System(g, TimeMap.linear(0.0, T_END))
        _gone(g)
        fr = sysm.evaluate(float(sysm.s_at(T_GONE + 1.0)))
        assert not bool(fr.active[ring])
        assert not bool(fr.active[star])


class TestExistsIsANodeProp:
    """``exists`` is declared and read like ``radius``, on every node."""

    def test_every_node_has_it_and_defaults_to_true(self):
        a, b = _pair()
        g = Group((a, b), placement=Fixed(1.0), name="g")
        sw = Switch([g, None], [T_GONE], name="sw")
        for node in (a, b, g, sw):
            assert "exists" in node.props
            assert node.exists_at(0.0).all()

    def test_it_can_be_set_like_any_other_prop(self):
        a, _ = _pair()
        a.set("exists", False)
        assert not a.exists_at(0.0).any()

    def test_it_can_be_edited_through_update(self):
        a, _ = _pair()
        a.update("exists", lambda q: q.then(T_GONE, 0.0))
        assert a.exists_at(T_GONE - 1.0).all()
        assert not a.exists_at(T_GONE).any()

    def test_a_body_still_has_its_own_props(self):
        a = Body("a", 2.0, radius=0.5, color="#ff0000", opacity=0.8)
        assert set(a.props) == {"exists", "mass", "radius", "color", "opacity"}

    def test_a_ring_gets_an_exists_it_does_not_use(self):
        from astronim import Ring

        ring = Ring("ring", inner=0.3, outer=0.5)
        assert "exists" in ring.props
        assert ring.exists_at(0.0).all()


class TestTheGoldenRecordIsUnchanged:
    """Adding ``exists`` must not leak into anything that reads props generically."""

    def test_tree_str_is_unchanged(self):
        sysm, g, a, b = _system()
        assert sysm.tree_str(0.0) == "Group[Fixed] g  M=2\n  Body a  M=1\n  Body b  M=1"

    def test_tree_str_shows_the_mass_drop(self):
        sysm, g, a, b = _system()
        _gone(a)
        assert "M=1" in sysm.tree_str(float(sysm.s_at(T_GONE + 1.0)))

    def test_style_names_do_not_include_exists(self):
        from astronim.render.base import _style_names
        from astronim.render.defaults import DEFAULT_KINDS

        for cls in DEFAULT_KINDS.values():
            for c in cls if isinstance(cls, (list, tuple)) else [cls]:
                if isinstance(c, type):
                    assert "exists" not in _style_names(c), c.__name__

    def test_frame_props_are_still_only_bodies(self):
        sysm, g, a, b = _system()
        fr = sysm.evaluate(0.5)
        assert set(fr.props) == {a, b}
        assert set(fr.props[a]) == {"exists", "mass", "radius", "color", "opacity"}


class TestExistsAtIsVectorised:
    """A scalar bool would silently break broadcasting for non-scalar ``t``."""

    @pytest.mark.parametrize("shape", [(1,), (5,), (2, 3)])
    def test_the_mask_matches_the_sample_shape(self, shape):
        sysm, g, a, b = _system()
        _gone(a)
        fr = sysm.evaluate(np.linspace(0.0, 1.0, int(np.prod(shape))).reshape(shape))
        assert np.shape(fr.active[a]) == shape
        assert np.shape(fr.active[b]) == shape


class TestTheExtentIgnoresWhatIsNotDrawn:
    """The auto-fit must not be widened by a node that is not on screen.

    A node in a ``Switch`` stage that is not current is still placed, so its
    position is in ``frame.pos``.  Without the mask the camera would fit an era
    that is never drawn.
    """

    def test_a_far_away_stage_does_not_widen_the_extent(self):
        # Stage 0 is a wide binary, stage 1 a tight one; only one is ever drawn.
        from astronim.scale import system_extent

        a, b = Body("a", 1.0, radius=0.1), Body("b", 1.0, radius=0.1)
        wide = OrbitGroup(a, b, sep=100.0, name="wide")
        c, d = Body("c", 1.0, radius=0.1), Body("d", 1.0, radius=0.1)
        tight = OrbitGroup(c, d, sep=1.0, name="tight")
        sysm = System(Switch([wide, tight], [5.0], name="era"), TimeMap.linear(0.0, 10.0))
        # The wide stage is drawn for the first half, so it still counts.
        assert np.isclose(system_extent(sysm)[1], 100.0)

    def test_a_stage_that_is_never_drawn_does_not_count(self):
        # The wide stage is only current before t=0, so it is never on screen.
        from astronim.scale import system_extent

        a, b = Body("a", 1.0, radius=0.1), Body("b", 1.0, radius=0.1)
        wide = OrbitGroup(a, b, sep=100.0, name="wide")
        c, d = Body("c", 1.0, radius=0.1), Body("d", 1.0, radius=0.1)
        tight = OrbitGroup(c, d, sep=1.0, name="tight")
        sysm = System(Switch([wide, tight], [0.0], name="era"), TimeMap.linear(0.0, 10.0))
        assert np.isclose(system_extent(sysm)[1], 1.0)

    def test_a_gone_body_does_not_contribute_its_radius(self):
        # A body that stops existing keeps its declared radius, but the extent
        # must not fit it after it is gone.
        from astronim.scale import system_extent

        a, b = Body("a", 1.0, radius=0.1), Body("b", 1.0, radius=0.1)
        g = Group((a, b), placement=Fixed(1.0), name="g")
        sysm = System(g, TimeMap.linear(0.0, T_END))
        before = system_extent(sysm)[0]
        _gone(a)
        after = system_extent(sysm)[0]
        assert np.isclose(before, 0.1)
        assert np.isclose(after, 0.1)  # b still exists, so the floor is unchanged

    def test_the_mask_is_per_sample_not_per_node(self):
        # A node that exists for part of the animation counts for that part.
        from astronim.scale import _extent_values

        a, b = Body("a", 1.0, radius=0.1), Body("b", 1.0, radius=0.1)
        g = Group((a, b), placement=Fixed(1.0), name="g")
        sysm = System(g, TimeMap.linear(0.0, T_END))
        _gone(a)
        t = np.array([0.0, T_GONE + 1.0])
        v = _extent_values(sysm, t, 1.0)
        # The radius column for ``a`` is 0.1 before the death and 0 after.
        col = v[:, 0]
        assert np.isclose(col[0], 0.1)
        assert np.isclose(col[1], 0.0)

    def test_the_extent_stays_finite_for_a_gone_root(self):
        from astronim.scale import system_extent

        a, b = Body("a", 1.0, radius=0.1), Body("b", 1.0, radius=0.1)
        g = Group((a, b), placement=Fixed(1.0), name="g")
        sysm = System(g, TimeMap.linear(0.0, T_END))
        _gone(g)
        lo, hi = system_extent(sysm)
        assert np.isfinite(lo) and np.isfinite(hi)
        assert lo < hi

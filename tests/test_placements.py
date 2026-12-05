"""Tests for the table-driven placements."""

import numpy as np
import pytest

from astronim import Body, Group, System, Table, TablePlacement, TimeMap


def _table():
    return Table.from_dict(
        {
            "t": [0.0, 1.0, 2.0],
            "ax": [0.0, 1.0, 2.0],
            "ay": [0.0, 0.0, 0.0],
            "bx": [0.0, -1.0, -2.0],
            "by": [0.0, 1.0, 1.0],
        },
        time="t",
    )


class TestTablePlacement:
    """Test the tabulated-offset placement."""

    def test_children_land_on_their_offsets(self):
        tab = _table()
        a, b = Body("a"), Body("b")
        g = Group(
            (a, b),
            placement=TablePlacement(
                {a: (tab.quantity("ax"), tab.quantity("ay")), b: (tab.quantity("bx"), tab.quantity("by"))}
            ),
            name="g",
        )
        sys = System(g, TimeMap.linear(0.0, 2.0))
        frame = sys.evaluate(1.0)
        assert np.allclose(frame.pos[a][:2], [2.0, 0.0])
        assert np.allclose(frame.pos[b][:2], [-2.0, 1.0])

    def test_offsets_are_relative_to_the_group(self):
        # A nested group inherits the parent's position, so offsets are added to it.
        tab = _table()
        a = Body("a")
        inner = Group((a,), placement=TablePlacement({a: (tab.quantity("ax"), tab.quantity("ay"))}), name="inner")
        outer = Group((inner,), name="outer")
        sys = System(outer, TimeMap.linear(0.0, 2.0))
        frame = sys.evaluate(1.0)
        assert np.allclose(frame.pos[a][:2], [2.0, 0.0])

    def test_a_child_without_an_offset_sits_at_the_centre(self):
        tab = _table()
        a, b = Body("a"), Body("b")
        g = Group((a, b), placement=TablePlacement({a: (tab.quantity("ax"), tab.quantity("ay"))}), name="g")
        sys = System(g, TimeMap.linear(0.0, 2.0))
        frame = sys.evaluate(1.0)
        assert np.allclose(frame.pos[b], frame.pos[g])

    def test_accepts_plain_numbers(self):
        a = Body("a")
        g = Group((a,), placement=TablePlacement({a: (1.5, -2.5)}), name="g")
        sys = System(g, TimeMap.linear(0.0, 1.0))
        frame = sys.evaluate(0.0)
        assert np.allclose(frame.pos[a][:2], [1.5, -2.5])


class TestGroupFromTable:
    """Test the Group.from_table convenience constructor."""

    def test_builds_a_table_driven_group(self):
        tab = _table()
        a, b = Body("a"), Body("b")
        g = Group.from_table(tab, {a: ("ax", "ay"), b: ("bx", "by")}, name="g")
        assert g.name == "g"
        assert g.children() == (a, b)
        assert isinstance(g.placement, TablePlacement)

    def test_positions_match_the_columns(self):
        tab = _table()
        a, b = Body("a"), Body("b")
        g = Group.from_table(tab, {a: ("ax", "ay"), b: ("bx", "by")}, name="g")
        sys = System(g, TimeMap.linear(0.0, 2.0))
        frame = sys.evaluate(1.0)
        assert np.allclose(frame.pos[a][:2], [2.0, 0.0])
        assert np.allclose(frame.pos[b][:2], [-2.0, 1.0])

    def test_default_name(self):
        tab = _table()
        a = Body("a")
        g = Group.from_table(tab, {a: ("ax", "ay")})
        assert g.name == "group(a)"

    def test_missing_column_raises(self):
        tab = _table()
        a = Body("a")
        with pytest.raises(KeyError):
            Group.from_table(tab, {a: ("nope", "ay")})


def _context(system, s=0.0):
    from astronim.placements import PlacementContext

    s = np.asarray(s, dtype=float)
    return PlacementContext(
        system=system,
        s=s,
        t=system.time_map(s),
        pos={},
        act={},
        c=np.zeros(s.shape + (3,)),
        active=np.ones(s.shape, dtype=bool),
    )


class TestLayoutContract:
    """A placement returns a centre per child instead of writing into the frame."""

    def test_every_placement_returns_one_centre_per_child_in_order(self):
        from astronim import ConcentricGroup, OrbitGroup, Ring
        from astronim.placements import ConcentricPlacement, OrbitPlacement

        a, b = Body("a"), Body("b")
        cases = [
            (OrbitGroup(a, b, sep=10.0, name="bin"), OrbitPlacement),
            (Group((a, b), placement=TablePlacement({a: (1.0, 2.0)}), name="tab"), TablePlacement),
            (ConcentricGroup([Body("p"), Ring("r", inner=2.0, outer=3.0)], name="con"), ConcentricPlacement),
        ]
        for group, kind in cases:
            sys = System(group, TimeMap.linear(0.0, 1.0))
            ctx = _context(sys)
            out = group.placement.layout(group, ctx)
            assert isinstance(group.placement, kind)
            assert list(out) == list(group.children())
            for centre in out.values():
                assert np.shape(centre) == np.shape(ctx.c)

    def test_layout_does_not_mutate_its_context(self):
        from astronim import OrbitGroup

        a, b = Body("a"), Body("b")
        g = OrbitGroup(a, b, sep=10.0, name="bin")
        sys = System(g, TimeMap.linear(0.0, 1.0))
        ctx = _context(sys, 0.25)
        first = g.placement.layout(g, ctx)
        second = g.placement.layout(g, ctx)
        assert ctx.pos == {} and ctx.act == {}
        for child in g.children():
            assert np.array_equal(first[child], second[child])

    def test_a_missing_child_raises(self):
        from astronim.placements import Placement

        class Forgetful(Placement):
            def layout(self, group, ctx):
                return {}

        a, b = Body("a"), Body("b")
        g = Group((a, b), placement=Forgetful(), name="forgetful")
        sys = System(g, TimeMap.linear(0.0, 1.0))
        with pytest.raises(ValueError, match="must return a centre for every child of 'forgetful'"):
            sys.evaluate(0.0)

    def test_an_extra_child_raises(self):
        from astronim.placements import Placement

        class Generous(Placement):
            def layout(self, group, ctx):
                return {child: ctx.c for child in (*group.children(), Body("ghost"))}

        a = Body("a")
        g = Group((a,), placement=Generous(), name="generous")
        sys = System(g, TimeMap.linear(0.0, 1.0))
        with pytest.raises(ValueError, match="must return a centre for every child of 'generous'"):
            sys.evaluate(0.0)

    def test_two_layouts_compose(self):
        # The point of returning values: a placement can blend two others.
        from astronim.placements import Placement

        class Blend(Placement):
            def __init__(self, first, second, switch):
                self.first, self.second, self.switch = first, second, switch

            def layout(self, group, ctx):
                a = self.first.layout(group, ctx)
                b = self.second.layout(group, ctx)
                return {child: np.where(ctx.t[..., None] < self.switch, a[child], b[child]) for child in a}

        a, b = Body("a"), Body("b")
        near = TablePlacement({a: (1.0, 0.0), b: (-1.0, 0.0)})
        far = TablePlacement({a: (5.0, 0.0), b: (-5.0, 0.0)})
        g = Group((a, b), placement=Blend(near, far, switch=1.0), name="blend")
        sys = System(g, TimeMap.linear(0.0, 2.0))
        assert np.allclose(sys.evaluate(0.0).pos[a][:2], [1.0, 0.0])
        assert np.allclose(sys.evaluate(1.0).pos[a][:2], [5.0, 0.0])
        assert np.allclose(sys.evaluate(0.0).pos[b][:2], [-1.0, 0.0])
        assert np.allclose(sys.evaluate(1.0).pos[b][:2], [-5.0, 0.0])

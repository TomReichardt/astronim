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
        # A table-driven group nested inside another group inherits the
        # parent's position, so the offsets are added to it.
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

    def test_describe(self):
        tab = _table()
        a = Body("a")
        p = TablePlacement({a: (tab.quantity("ax"), tab.quantity("ay"))})
        assert "table-driven" in p.describe(0.0)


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

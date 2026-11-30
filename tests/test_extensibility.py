"""Tests that a new phenomenon can be added without touching the framework.

The point of the ``systems`` / ``orbit`` split is extensibility: adding a
new kind of physics (mass transfer, a gravitational-wave event, an
asteroid belt, ...) should mean writing a ``Placement`` and an
``Artist``, then wiring them up — never editing ``System``, ``Frame`` or
``SystemView``.

These tests build a deliberately silly phenomenon (a "pulsar" whose
children breathe in and out) entirely from the public extension points,
and check that the generic machinery drives it end to end.
"""

import numpy as np

from astronim import Body, System, TimeMap
from astronim.nodes import Group
from astronim.placements import Placement
from astronim.render import Artist, SystemView


# ---------------------------------------------------------------------------
# A new phenomenon, defined only through the public extension points.
# ---------------------------------------------------------------------------
class BreathingPlacement(Placement):
    """Children sit on a ring whose radius pulses with progress.

    The placement owns its own physics: there is no second class to
    write and no registry to update.
    """

    def radius_at(self, s):
        """Ring radius at progress ``s`` (pulses between 1 and 3)."""
        return 2.0 + np.sin(2.0 * np.pi * np.asarray(s, dtype=float))

    def place(self, group, ctx):
        radius = self.radius_at(ctx.s)
        n = len(group.children())
        for i, child in enumerate(group.children()):
            angle = 2.0 * np.pi * i / n
            offset = np.stack(
                [radius * np.cos(angle), radius * np.sin(angle), np.zeros_like(radius)],
                axis=-1,
            )
            ctx.place(child, ctx.c + offset)


class BreathingGroup(Group):
    """A group that breathes, using :class:`BreathingPlacement`."""

    def __init__(self, children, *, name=None):
        super().__init__(children, placement=BreathingPlacement(), name=name)


class DotArtist(Artist):
    """Draws a node as a dot at its position (no manim needed to test)."""

    def __init__(self, node, **style):
        super().__init__(name="dot", **style)
        self.node = node
        self.last = None

    def update_from_frame(self, frame):
        self.last = np.asarray(frame.get_node_state(self.node).pos, dtype=float)


#: The whole "installation" step for the render side: one registry entry.
#: No subclass, no method to override, no change to the view.
BREATHING_KINDS = {BreathingGroup: {"dot": DotArtist}}


def _breathing_system():
    a = Body("a", mass=1.0, radius=0.1)
    b = Body("b", mass=1.0, radius=0.1)
    g = BreathingGroup([a, b], name="breath")
    return System(g, TimeMap.linear(0.0, 100.0))


class TestNewPhenomenon:
    def test_the_placement_is_prepared_by_the_system(self):
        # System prepares every placement in the tree; nothing had to be
        # passed in explicitly and there is no registry to update.
        sys = _breathing_system()
        assert sys.get_node_by_name("breath").placement.system is sys

    def test_the_generic_evaluator_drives_the_new_placement(self):
        # System.evaluate knows nothing about breathing, yet it places the
        # children correctly because it delegates to the placement.
        sys = _breathing_system()
        frame = sys.evaluate(0.0)
        a, b = sys.get_node_by_name("a"), sys.get_node_by_name("b")
        sep = np.linalg.norm(frame.pos[a] - frame.pos[b])
        # At s=0 the radius is 2, so the two children are 4 apart.
        assert np.isclose(sep, 4.0)

    def test_the_phenomenon_animates(self):
        sys = _breathing_system()
        a, b = sys.get_node_by_name("a"), sys.get_node_by_name("b")
        seps = []
        for s in [0.0, 0.25, 0.5, 0.75]:
            f = sys.evaluate(s)
            seps.append(np.linalg.norm(f.pos[a] - f.pos[b]))
        # The ring pulses, so the separation is not constant.
        assert not np.allclose(seps, seps[0])

    def test_the_render_layer_builds_its_artist_from_the_registry(self):
        # One registry entry is all the render side needs: the view is
        # unchanged and knows nothing about breathing.
        sys = _breathing_system()
        view = SystemView(sys, kinds=BREATHING_KINDS)
        assert any(isinstance(a, DotArtist) for a in view.artists)

    def test_the_view_renders_the_new_phenomenon(self):
        sys = _breathing_system()
        view = SystemView(sys, kinds=BREATHING_KINDS)
        view.progress.set_value(0.25)
        view.refresh()
        dots = [a for a in view.artists if isinstance(a, DotArtist)]
        assert dots and all(d.last is not None for d in dots)

    def test_the_framework_was_not_modified(self):
        # A guard against the split quietly regressing: the generic
        # modules must not import the orbit phenomenon at module level.
        # (Lazy imports inside orbit-specific diagnostic methods are
        # allowed, so only top-level imports are checked.)
        import ast
        import pathlib

        import astronim.systems.base as base

        tree = ast.parse(pathlib.Path(base.__file__).read_text())
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module:
                assert "orbit" not in node.module, f"{base.__name__} imports {node.module} at module level"

    def test_the_layering_is_one_directional(self):
        # The tree must not reach forward into a phenomenon.  ``nodes``
        # knows about quantities and constants; it must not import
        # ``placements`` (which positions its children) or ``orbit``
        # (which is one phenomenon's physics) at module level, or adding
        # a second phenomenon would mean editing the framework.
        #
        # ``systems`` is allowed to import ``placements`` -- it builds the
        # ``PlacementContext`` it hands to them, so that edge points
        # *down* into the strategy layer -- but not ``orbit``.
        #
        # ``nodes.orbit`` is a *module inside* ``nodes``, not the
        # ``orbit`` package, so the check compares the resolved module
        # path rather than looking for the substring.
        import ast
        import pathlib

        root = pathlib.Path(__file__).resolve().parents[1] / "src" / "astronim"
        forbidden = {
            "nodes": {"astronim.placements", "astronim.orbit"},
            "systems": {"astronim.orbit"},
        }
        for pkg, banned in forbidden.items():
            for f in (root / pkg).rglob("*.py"):
                tree = ast.parse(f.read_text())
                for node in tree.body:
                    if not isinstance(node, ast.ImportFrom) or not node.module:
                        continue
                    # Resolve the relative import to an absolute module path.
                    if node.level:
                        parts = list(f.relative_to(root).with_suffix("").parts[:-1])
                        parts = parts[: len(parts) - (node.level - 1)] if node.level > 1 else parts
                        target = ".".join(["astronim", *parts, node.module])
                    else:
                        target = node.module
                    assert target not in banned, f"{f.name} imports {target} at module level"

    def test_placements_do_not_import_the_tree(self):
        # ``placements`` is the strategy layer: it positions a group's
        # children but must not know what a node *is*.  Keeping the edge
        # one-way is what removed the old ``nodes`` <-> ``placements``
        # import cycle, so guard it.
        import ast
        import pathlib

        root = pathlib.Path(__file__).resolve().parents[1] / "src" / "astronim"
        for f in (root / "placements").rglob("*.py"):
            tree = ast.parse(f.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    assert "nodes" not in node.module.split("."), f"{f.name} imports {node.module}"
                elif isinstance(node, ast.Import):
                    for a in node.names:
                        assert "nodes" not in a.name.split("."), f"{f.name} imports {a.name}"

    def test_a_new_placement_can_contribute_to_the_auto_fit(self):
        # The camera has to know how big a system is, and only the
        # placement knows the scale of the motion it produces.  The hook
        # is generic, so a new phenomenon is fitted without touching
        # ``scale.py``.
        from astronim.scale import system_extent

        class WidePlacement(BreathingPlacement):
            def extent(self, system, t):
                return [np.full(np.shape(t), 50.0)]

        a = Body("a", mass=1.0, radius=0.1)
        b = Body("b", mass=1.0, radius=0.1)
        g = Group((a, b), placement=WidePlacement(), name="wide")
        sys = System(g, TimeMap.linear(0.0, 100.0))
        assert system_extent(sys)[1] == 50.0

    def test_a_new_placement_can_ignore_the_speed_policy(self):
        # ``set_speed``/``set_rate`` default to doing nothing, so a
        # placement with no notion of rate needs no code at all -- and
        # ``System`` needs no ``hasattr`` probe to skip it.
        from astronim import RawScale

        a = Body("a", mass=1.0, radius=0.1)
        b = Body("b", mass=1.0, radius=0.1)
        g = Group((a, b), placement=BreathingPlacement(), name="breath")
        sys = System(g, TimeMap.linear(0.0, 100.0), speed=RawScale(2.0))
        # No exception, and the placement is still prepared.
        assert sys.get_node_by_name("breath").placement.system is sys

    def test_placements_are_isolated(self):
        # Adding a phenomenon must not disturb the built-in physics: each
        # group owns its own placement instance, so there is no shared
        # registry to collide in.
        sys = _breathing_system()
        assert isinstance(sys.get_node_by_name("breath").placement, BreathingPlacement)

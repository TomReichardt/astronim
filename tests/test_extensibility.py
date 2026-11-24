"""Tests that a new phenomenon can be added without touching the framework.

The point of the ``systems`` / ``orbit`` split is extensibility: adding a
new kind of physics (mass transfer, a gravitational-wave event, an
asteroid belt, ...) should mean writing a ``Placement``, a ``Mechanics``
and an ``Artist``, then wiring them up — never editing ``System``,
``Frame`` or ``SystemView``.

These tests build a deliberately silly phenomenon (a "pulsar" whose
children breathe in and out) entirely from the public extension points,
and check that the generic machinery drives it end to end.
"""

import numpy as np

from astronim import Body, System, TimeMap
from astronim.nodes import Group, Placement
from astronim.render import Artist, SystemView
from astronim.systems.mechanics import PLACEMENT_MECHANICS, Mechanics


# ---------------------------------------------------------------------------
# A new phenomenon, defined only through the public extension points.
# ---------------------------------------------------------------------------
class BreathingPlacement(Placement):
    """Children sit on a ring whose radius pulses with progress."""

    def place(self, group, system, c, active, s, t, pos, act):
        mech = system.mechanics_for(BreathingPlacement)
        radius = mech.radius_at(s)
        n = len(group.children())
        for i, child in enumerate(group.children()):
            angle = 2.0 * np.pi * i / n
            offset = np.stack(
                [radius * np.cos(angle), radius * np.sin(angle), np.zeros_like(radius)],
                axis=-1,
            )
            system._place(child, c + offset, active, s, t, pos, act)


class BreathingMechanics(Mechanics):
    """The shared physics for :class:`BreathingPlacement`."""

    placement_type = BreathingPlacement

    def radius_at(self, s):
        """Ring radius at progress ``s`` (pulses between 1 and 3)."""
        return 2.0 + np.sin(2.0 * np.pi * np.asarray(s, dtype=float))


class BreathingGroup(Group):
    """A group that breathes, using :class:`BreathingPlacement`."""

    def __init__(self, children, *, name=None):
        super().__init__(children, placement=BreathingPlacement(), name=name)

    def artists(self, system):
        """Draw each child as a dot.

        Declaring the look on the class is the whole "installation"
        step for the render side: no registry, no separate factory.
        """
        return [DotArtist(child) for child in self.children()]


class DotArtist(Artist):
    """Draws a node as a dot at its position (no manim needed to test)."""

    def __init__(self, node):
        super().__init__()
        self.node = node
        self.last = None

    def update(self, frame):
        self.last = np.asarray(frame.pos[frame.system.resolve(self.node)], dtype=float)


# Register the physics.  The render side needs nothing beyond the class.
PLACEMENT_MECHANICS[BreathingPlacement] = BreathingMechanics


def _breathing_system():
    a = Body("a", mass=1.0, radius=0.1)
    b = Body("b", mass=1.0, radius=0.1)
    g = BreathingGroup([a, b], name="breath")
    return System(g, TimeMap.linear(0.0, 100.0))


class TestNewPhenomenon:
    def test_mechanics_is_auto_detected_from_the_placement(self):
        # System finds the mechanics by looking at the placement types in
        # the tree; nothing had to be passed in explicitly.
        sys = _breathing_system()
        assert isinstance(sys.mechanics_for(BreathingPlacement), BreathingMechanics)

    def test_the_generic_evaluator_drives_the_new_placement(self):
        # System.evaluate knows nothing about breathing, yet it places the
        # children correctly because it delegates to the placement.
        sys = _breathing_system()
        frame = sys.evaluate(0.0)
        a, b = sys.find("a"), sys.find("b")
        sep = np.linalg.norm(frame.pos[a] - frame.pos[b])
        # At s=0 the radius is 2, so the two children are 4 apart.
        assert np.isclose(sep, 4.0)

    def test_the_phenomenon_animates(self):
        sys = _breathing_system()
        a, b = sys.find("a"), sys.find("b")
        seps = []
        for s in [0.0, 0.25, 0.5, 0.75]:
            f = sys.evaluate(s)
            seps.append(np.linalg.norm(f.pos[a] - f.pos[b]))
        # The ring pulses, so the separation is not constant.
        assert not np.allclose(seps, seps[0])

    def test_the_render_layer_auto_builds_its_artist(self):
        # SystemView asks each node for its artists, so the new node type
        # is drawn without any change to the view.
        sys = _breathing_system()
        view = SystemView(sys)
        assert any(isinstance(a, DotArtist) for a in view.artists)

    def test_the_view_renders_the_new_phenomenon(self):
        sys = _breathing_system()
        view = SystemView(sys)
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
        import astronim.systems.mechanics as mech

        for mod in (base, mech):
            tree = ast.parse(pathlib.Path(mod.__file__).read_text())
            for node in tree.body:
                if isinstance(node, ast.ImportFrom) and node.module:
                    assert "orbit" not in node.module, f"{mod.__name__} imports {node.module} at module level"

    def test_the_layering_is_one_directional(self):
        # nodes -> systems -> orbit.  The framework must never reach
        # forward into a phenomenon, or adding a second phenomenon would
        # mean editing the framework.
        import ast
        import pathlib

        root = pathlib.Path(__file__).resolve().parents[1] / "src" / "astronim"
        for pkg in ("nodes", "systems"):
            for f in (root / pkg).rglob("*.py"):
                tree = ast.parse(f.read_text())
                for node in tree.body:
                    if isinstance(node, ast.ImportFrom) and node.module:
                        assert "orbit" not in node.module, f"{f.name} imports {node.module} at module level"

    def test_mechanics_entries_are_isolated(self):
        # Adding a phenomenon must not disturb the built-in physics.
        from astronim.orbit.group import OrbitPlacement
        from astronim.orbit.mechanics import OrbitMechanics

        assert PLACEMENT_MECHANICS[OrbitPlacement] is OrbitMechanics
        assert PLACEMENT_MECHANICS[BreathingPlacement] is BreathingMechanics

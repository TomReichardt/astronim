"""Tests for hiding a node that has stopped existing, in one place."""

import numpy as np

from astronim import Body, OrbitGroup, Supernova, System, TimeMap
from astronim.placements import OrbitPlacement
from astronim.render import ClockArtist, ShockwaveArtist, SystemView

T_GONE = 5.0
T_END = 10.0


def _binary():
    a = Body("a", mass=2.0, radius=0.3)
    b = Body("b", mass=1.0, radius=0.1)
    g = OrbitGroup(a, b, sep=10.0, name="bin")
    return System(g, TimeMap.linear(0.0, T_END)), g, a, b


def _gone(node, t=T_GONE):
    node.set("exists", node.props["exists"].then(t, 0.0))
    return node


def _at(view, s):
    view.progress.set_value(s)
    view.refresh()
    return view


def _fill(artist):
    """Fill opacity of the artist's own shape, not of the VGroup wrapper."""
    shape = getattr(artist, "disc", None) or getattr(artist, "text", None) or artist
    return shape.get_fill_opacity()


def _stroke(artist):
    return artist.get_stroke_opacity()


class TestTheViewHidesAGoneNode:
    """``refresh`` is the one place a node that stopped existing is hidden."""

    def test_the_sphere_is_hidden_after_the_node_goes(self):
        sysm, g, a, b = _binary()
        _gone(a)
        view = SystemView(sysm)
        sphere = view.find(a, "sphere")[0]
        _at(view, float(sysm.s_at(T_GONE - 1.0)))
        assert _fill(sphere) > 0.0
        _at(view, float(sysm.s_at(T_GONE + 1.0)))
        assert _fill(sphere) == 0.0

    def test_the_label_is_hidden_after_the_node_goes(self):
        sysm, g, a, b = _binary()
        _gone(a)
        view = SystemView(sysm)
        label = view.find(a, "label")[0]
        _at(view, float(sysm.s_at(T_GONE - 1.0)))
        assert _fill(label) > 0.0
        _at(view, float(sysm.s_at(T_GONE + 1.0)))
        assert _fill(label) == 0.0

    def test_the_companion_is_untouched(self):
        sysm, g, a, b = _binary()
        _gone(a)
        view = SystemView(sysm)
        sphere = view.find(b, "sphere")[0]
        _at(view, float(sysm.s_at(T_GONE + 1.0)))
        assert _fill(sphere) > 0.0

    def test_a_node_that_comes_back_is_drawn_again(self):
        # The hide path must not be a one-way door.
        sysm, g, a, b = _binary()
        _gone(a)
        view = SystemView(sysm)
        sphere = view.find(a, "sphere")[0]
        _at(view, float(sysm.s_at(T_GONE + 1.0)))
        assert _fill(sphere) == 0.0
        _at(view, float(sysm.s_at(T_GONE - 1.0)))
        assert _fill(sphere) > 0.0

    def test_only_the_current_sample_decides(self):
        # An artist draws one instant, so a node that exists now is drawn now,
        # even if it is gone later in the same evaluation.
        sysm, g, a, b = _binary()
        _gone(a)
        view = SystemView(sysm)
        sphere = view.find(a, "sphere")[0]
        _at(view, float(sysm.s_at(T_GONE - 1.0)))
        assert _fill(sphere) > 0.0


class TestSubjectsThatAreNotNodes:
    """The clock and the shockwave must survive a removed star."""

    def test_the_clock_still_draws(self):
        sysm, g, a, b = _binary()
        _gone(a)
        view = SystemView(sysm)
        view.add_artist(view, "clock", ClockArtist())
        clock = view.find(view, "clock")[0]
        _at(view, float(sysm.s_at(T_GONE + 1.0)))
        assert _fill(clock) > 0.0

    def test_the_shockwave_still_draws_after_the_star_is_gone(self):
        # The blast is centred on the star but is not the star, so it has to
        # outlive it -- otherwise it would vanish at the instant it fires.
        a = Body("a", mass=2.0, radius=0.3)
        b = Body("b", mass=1.0, radius=0.1)
        orbit = OrbitPlacement(10.0)
        g = OrbitGroup(a, b, sep=10.0, name="bin")
        boom = Supernova(b, t=T_GONE)
        g.placement = orbit.then(boom.t, __import__("astronim").Free())
        sysm = System(g, TimeMap.linear(0.0, T_END), events=[boom])

        view = SystemView(sysm)
        wave = view.find(boom, "shockwave")[0]
        assert isinstance(wave, ShockwaveArtist)
        _at(view, float(sysm.s_at(T_GONE + 0.2)))
        # The flash is brief; the rings are what carries the blast afterwards.
        assert any(r.get_stroke_opacity() > 0.0 for r in wave.rings)

    def test_the_shockwave_is_not_hidden_by_its_subject(self):
        # Its subject is the star, which is gone; ``follows`` is what saves it.
        assert ShockwaveArtist.follows is False


class TestTheTrailOutlivesItsNode:
    """A trail draws a history, so it keeps the path up to the node's death."""

    def test_the_trail_is_not_hidden_when_its_node_goes(self):
        sysm, g, a, b = _binary()
        _gone(a)
        view = SystemView(sysm)
        # The trail is keyed under the group but draws the child.
        trail = view.find(g, "trail_a")[0]
        assert trail.subject is a
        _at(view, float(sysm.s_at(T_GONE + 1.0)))
        assert _stroke(trail) > 0.0

    def test_the_trail_keeps_the_path_up_to_the_death(self):
        sysm, g, a, b = _binary()
        _gone(a)
        view = SystemView(sysm)
        trail = view.find(g, "trail_a")[0]
        _at(view, float(sysm.s_at(T_GONE + 1.0)))
        drawn = sum(len(sg.points) for sg in trail.segments)
        assert drawn > 0

    def test_the_trail_drops_the_samples_after_the_death(self):
        # ``sample_path`` returns the mask, and the trail keeps only the
        # samples where the node existed.
        from astronim.render.artists.trail import sample_path

        sysm, g, a, b = _binary()
        _gone(a)
        s_end = float(sysm.s_at(T_GONE + 1.0))
        ss, pts, act = sample_path(sysm, a, 0.0, s_end, n_points=60)
        assert not act.all()
        assert act[0]
        assert not act[-1]
        assert len(ss[act]) < len(ss)

    def test_the_trail_is_marked_as_not_following(self):
        from astronim.render.artists.trail import TrailArtist

        assert TrailArtist.follows is False


class TestTheHidePathIsNotTheOpacityFallback:
    """The ``set_opacity(1.0)`` fallback must not undo a hide."""

    def test_a_hidden_artist_is_not_restored_by_the_fallback(self):
        sysm, g, a, b = _binary()
        _gone(a)
        view = SystemView(sysm)
        sphere = view.find(a, "sphere")[0]
        _at(view, float(sysm.s_at(T_GONE + 1.0)))
        assert _fill(sphere) == 0.0
        # A second refresh must not bring it back either.
        _at(view, float(sysm.s_at(T_GONE + 1.0)))
        assert _fill(sphere) == 0.0


class TestAGroupSubject:
    """The barycentre and the orbit guide draw a group, not a body."""

    def test_the_orbit_guide_is_hidden_when_its_group_goes(self):
        sysm, g, a, b = _binary()
        _gone(g)
        view = SystemView(sysm)
        guide = view.find(g, "guide")[0]
        _at(view, float(sysm.s_at(T_GONE - 1.0)))
        assert guide.get_stroke_opacity() > 0.0
        _at(view, float(sysm.s_at(T_GONE + 1.0)))
        assert guide.get_stroke_opacity() == 0.0

    def test_the_barycentre_is_hidden_when_its_group_goes(self):
        sysm, g, a, b = _binary()
        _gone(g)
        view = SystemView(sysm)
        bary = view.find(g, "barycentre")[0]
        _at(view, float(sysm.s_at(T_GONE - 1.0)))
        assert bary.dot.get_fill_opacity() > 0.0
        _at(view, float(sysm.s_at(T_GONE + 1.0)))
        assert bary.dot.get_fill_opacity() == 0.0

    def test_the_children_of_a_gone_group_are_hidden_too(self):
        sysm, g, a, b = _binary()
        _gone(g)
        view = SystemView(sysm)
        sphere = view.find(a, "sphere")[0]
        _at(view, float(sysm.s_at(T_GONE + 1.0)))
        assert _fill(sphere) == 0.0


class TestASwitchStageStillHides:
    """Removing the per-artist checks must not change how a stage hides."""

    def _switched(self):
        from astronim.nodes import Switch

        a = Body("a", mass=2.0, radius=0.3)
        b = Body("b", mass=1.0, radius=0.1)
        sw = Switch([a, b], [T_GONE], name="sw")
        return System(sw, TimeMap.linear(0.0, T_END)), a, b

    def test_a_stage_that_is_not_current_is_hidden(self):
        sysm, a, b = self._switched()
        view = SystemView(sysm)
        sa, sb = view.find(a, "sphere")[0], view.find(b, "sphere")[0]
        _at(view, float(sysm.s_at(T_GONE - 1.0)))
        assert _fill(sa) > 0.0
        assert _fill(sb) == 0.0
        _at(view, float(sysm.s_at(T_GONE + 1.0)))
        assert _fill(sa) == 0.0
        assert _fill(sb) > 0.0

    def test_a_stage_that_is_not_current_is_hidden_even_if_it_exists(self):
        # The stage mask and ``exists`` are independent: a node in a stage that
        # is not current is hidden whether or not it exists.
        sysm, a, b = self._switched()
        view = SystemView(sysm)
        sb = view.find(b, "sphere")[0]
        _at(view, float(sysm.s_at(T_GONE - 1.0)))
        assert _fill(sb) == 0.0
        assert b.exists_at(T_GONE - 1.0).all()


class TestTheMaskIsPerSample:
    """``_subject_exists`` reads the current sample, not the whole array."""

    def test_a_batch_evaluation_does_not_hide_a_node_that_exists_now(self):
        sysm, g, a, b = _binary()
        _gone(a)
        view = SystemView(sysm)
        sphere = view.find(a, "sphere")[0]
        # A batch frame where the node exists at the first sample only.
        frame = sysm.evaluate(np.array([sysm.s_at(T_GONE - 1.0), sysm.s_at(T_GONE + 1.0)]))
        assert view._subject_exists(sphere, frame)
        frame = sysm.evaluate(np.array([sysm.s_at(T_GONE + 1.0), sysm.s_at(T_GONE - 1.0)]))
        assert not view._subject_exists(sphere, frame)

    def test_a_subject_that_is_not_a_node_is_never_hidden(self):
        sysm, g, a, b = _binary()
        view = SystemView(sysm)
        view.add_artist(view, "clock", ClockArtist())
        clock = view.find(view, "clock")[0]
        assert view._subject_exists(clock, sysm.evaluate(0.5))


class TestTheBlastOutlivesTheStar:
    """The shockwave is centred on the star but must not follow it away."""

    def _released(self):
        from astronim import Free
        from astronim.placements import OrbitPlacement

        a = Body("a", mass=2.0, radius=0.3)
        b = Body("b", mass=1.0, radius=0.1)
        orbit = OrbitPlacement(10.0)
        g = OrbitGroup(a, b, sep=10.0, name="bin")
        boom = Supernova(b, t=T_GONE)
        g.placement = orbit.then(boom.t, Free())
        return System(g, TimeMap.linear(0.0, T_END), events=[boom]), g, a, b, boom

    def test_the_blast_is_centred_where_the_star_was(self):
        sysm, g, a, b, boom = self._released()
        view = SystemView(sysm)
        wave = view.find(boom, "shockwave")[0]
        s_boom = float(sysm.s_at(T_GONE))
        expected = np.asarray(sysm.evaluate(s_boom).pos[b], dtype=float) * view.unit
        _at(view, s_boom)
        centre = np.asarray(wave.flash.get_center(), dtype=float)
        assert np.allclose(centre[:2], expected[:2])

    def test_the_blast_does_not_drift_with_the_free_child(self):
        # The star keeps drifting after the blast; the flash must not follow it.
        sysm, g, a, b, boom = self._released()
        view = SystemView(sysm)
        wave = view.find(boom, "shockwave")[0]
        s_boom = float(sysm.s_at(T_GONE))
        _at(view, s_boom)
        at_blast = np.asarray(wave.flash.get_center(), dtype=float)
        _at(view, s_boom + 0.05)
        later = np.asarray(wave.flash.get_center(), dtype=float)
        # The blast is 0.55 scene units across; a drift of a few percent of
        # that is the star's own motion within the blast, not a follow.
        assert np.linalg.norm(later[:2] - at_blast[:2]) < 0.05

    def test_the_star_keeps_its_radius_and_opacity(self):
        sysm, g, a, b, boom = self._released()
        assert np.isclose(float(b.props["radius"](T_GONE + 1.0)), 0.1)
        assert np.isclose(float(b.props["opacity"](T_GONE + 1.0)), 1.0)
        assert float(b.mass_at(T_GONE + 1.0)) == 0.0

    def test_free_moves_an_inactive_child_without_breaking(self):
        sysm, g, a, b, boom = self._released()
        fr = sysm.evaluate(np.linspace(0.0, 1.0, 20))
        assert not fr.active[b][-1]
        assert np.all(np.isfinite(fr.pos[b]))
        assert np.all(np.isfinite(fr.pos[a]))

    def test_the_diagnostics_still_pass(self):
        sysm, g, a, b, boom = self._released()
        assert sysm.check_layout(verbose=False) == []
        sysm.check_motion(run_time=10.0, verbose=False)

    def test_check_layout_still_reports_a_real_overlap(self):
        # ``check_layout`` skips inactive groups, so a genuine overlap before
        # the blast must still be reported.
        from astronim import Free
        from astronim.placements import OrbitPlacement

        c = Body("c", mass=2.0, radius=0.3)
        d = Body("d", mass=1.0, radius=0.1)
        g = OrbitGroup(c, d, sep=0.3, name="tight")
        boom = Supernova(d, t=T_GONE)
        g.placement = OrbitPlacement(0.3).then(boom.t, Free())
        sysm = System(g, TimeMap.linear(0.0, T_END), events=[boom])
        assert sysm.check_layout(verbose=False)

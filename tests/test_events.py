"""Tests for the process-event API."""

import numpy as np
import pytest

from astronim import Body, Event, MassTransfer


class TestEvent:
    """Test the base event shape."""

    def test_rejects_a_backwards_interval(self):
        with pytest.raises(ValueError):
            Event(5.0, 5.0)
        with pytest.raises(ValueError):
            Event(6.0, 5.0)

    def test_done_ramps_from_zero_to_one(self):
        e = Event(2.0, 4.0)
        assert np.isclose(e.done(0.0), 0.0)
        assert np.isclose(e.done(2.0), 0.0)
        assert np.isclose(e.done(4.0), 1.0)
        assert np.isclose(e.done(99.0), 1.0)

    def test_done_is_monotone(self):
        e = Event(2.0, 4.0)
        vals = e.done(np.linspace(0.0, 6.0, 61))
        assert np.all(np.diff(vals) >= -1e-12)

    def test_duration(self):
        assert np.isclose(Event(2.0, 5.0).duration, 3.0)

    def test_active_at(self):
        e = Event(2.0, 4.0)
        assert not e.active_at(1.9)
        assert e.active_at(2.0)
        assert e.active_at(3.9)
        assert not e.active_at(4.0)

    def test_window_returns_to_zero(self):
        e = Event(2.0, 4.0)
        w = e.window()
        assert np.isclose(w(1.0), 0.0)
        assert np.isclose(w(3.0), 1.0)
        assert np.isclose(w(5.0), 0.0)

    def test_base_names_itself_after_its_class(self):
        # The base has no look, but it does have a name, so the registry
        # can always find an event.
        assert Event(0.0, 1.0).name == "Event"

    def test_an_instant_event_has_a_positive_window(self):
        e = Event(5.0)
        assert e.stop > e.start
        assert e.t == 5.0

    def test_apply_runs_once(self):
        e = Event(0.0, 1.0)
        e.apply()
        with pytest.raises(ValueError, match="already applied"):
            e.apply()

    def test_two_unnamed_events_collide_in_the_registry(self):
        # Both default to the class name, so the registry cannot tell
        # them apart.  It raises rather than silently suffixing, and the
        # message says why.
        from astronim import Body, System, TimeMap

        star = Body("star", 1.0)
        with pytest.raises(ValueError, match="defaults to its class name"):
            System(star, TimeMap.linear(0.0, 1.0), events=[Event(0.0, 0.5), Event(0.5, 1.0)])

    def test_repr(self):
        assert "Event" in repr(Event(0.0, 1.0))


class TestMassTransfer:
    """Test the Roche-lobe-overflow event."""

    def _pair(self):
        return Body("donor", 1.5), Body("accretor", 1.0)

    def _transfer(self, **kwargs):
        # Constructing an event changes nothing, so the tests apply it
        # explicitly rather than going through a whole System.
        donor, accretor = self._pair()
        tr = MassTransfer(donor, accretor, start=3.0, stop=7.0, amount=0.5, **kwargs)
        tr.apply()
        return donor, accretor, tr

    def test_constructing_it_changes_nothing(self):
        donor, accretor = self._pair()
        MassTransfer(donor, accretor, start=3.0, stop=7.0, amount=0.5)
        assert np.isclose(donor.mass_at(10.0), 1.5)
        assert np.isclose(accretor.mass_at(10.0), 1.0)

    def test_moves_mass_from_donor_to_accretor(self):
        donor, accretor, _ = self._transfer()
        assert np.isclose(donor.mass_at(0.0), 1.5)
        assert np.isclose(donor.mass_at(10.0), 1.0)
        assert np.isclose(accretor.mass_at(0.0), 1.0)
        assert np.isclose(accretor.mass_at(10.0), 1.5)

    def test_conserves_total_mass(self):
        donor, accretor, _ = self._transfer()
        for t in np.linspace(0.0, 10.0, 21):
            total = float(donor.mass_at(t)) + float(accretor.mass_at(t))
            assert np.isclose(total, 2.5)

    def test_mass_is_flat_outside_the_episode(self):
        donor, _, _ = self._transfer()
        assert np.isclose(donor.mass_at(0.0), donor.mass_at(3.0))
        assert np.isclose(donor.mass_at(7.0), donor.mass_at(10.0))

    def test_rate_is_negative_and_zero_outside(self):
        _, _, tr = self._transfer()
        assert float(tr.rate(5.0)) < 0.0
        assert np.isclose(float(tr.rate(0.0)), 0.0, atol=1e-9)
        assert np.isclose(float(tr.rate(10.0)), 0.0, atol=1e-9)

    def test_rate_integrates_to_the_amount(self):
        _, _, tr = self._transfer()
        t = np.linspace(0.0, 10.0, 20001)
        moved = -np.trapezoid(tr.rate(t), t)
        assert np.isclose(moved, 0.5, atol=1e-3)

    def test_rejects_a_non_positive_amount(self):
        donor, accretor = self._pair()
        with pytest.raises(ValueError):
            MassTransfer(donor, accretor, start=3.0, stop=7.0, amount=0.0)

    def test_repr_names_both_stars(self):
        _, _, tr = self._transfer()
        assert "donor" in repr(tr) and "accretor" in repr(tr)

    def test_the_registry_gives_it_a_stream_particles_and_a_disk(self):
        from astronim import OrbitGroup, System, TimeMap
        from astronim.render import AccretionDiskArtist, StreamArtist, StreamParticlesArtist, SystemView

        donor, accretor = self._pair()
        tr = MassTransfer(donor, accretor, start=3.0, stop=7.0, amount=0.5)
        g = OrbitGroup(donor, accretor, sep=10.0, name="bin")
        sys = System(g, TimeMap.linear(0.0, 10.0), events=[tr])
        view = SystemView(sys)
        assert isinstance(view.find(tr, "stream")[0], StreamArtist)
        assert isinstance(view.find(tr, "particles")[0], StreamParticlesArtist)
        assert isinstance(view.find(tr, "disk")[0], AccretionDiskArtist)

    def test_its_artists_are_driven_by_the_event_rate(self):
        from astronim import OrbitGroup, System, TimeMap
        from astronim.render import SystemView

        donor, accretor = self._pair()
        tr = MassTransfer(donor, accretor, start=3.0, stop=7.0, amount=0.5)
        g = OrbitGroup(donor, accretor, sep=10.0, name="bin")
        sys = System(g, TimeMap.linear(0.0, 10.0), events=[tr])
        view = SystemView(sys)
        for name in ("stream", "particles", "disk"):
            assert view.find(tr, name)[0].rate is tr.rate

    def test_an_event_name_must_be_unique(self):
        from astronim import OrbitGroup, System, TimeMap

        donor, accretor = self._pair()
        tr = MassTransfer(donor, accretor, start=3.0, stop=7.0, amount=0.5, name="bin")
        g = OrbitGroup(donor, accretor, sep=10.0, name="bin")
        with pytest.raises(ValueError, match="bin"):
            System(g, TimeMap.linear(0.0, 10.0), events=[tr])

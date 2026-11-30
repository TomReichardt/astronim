"""Tests for the instantaneous mass-loss element update."""

import numpy as np
import pytest

from astronim.orbit.massloss import lose_mass


def radius(el):
    """Radius from elements (perifocal conic equation)."""
    return el["p"] / (1.0 + el["e"] * np.cos(el["nu"]))


class TestLoseMass:
    def test_position_is_continuous(self):
        # Claude's check: e=0.5, nu=90 deg, M=25, dm=5.
        el = lose_mass(a=1.0, e=0.5, w=0.0, nu=np.pi / 2, m_total=25.0, dm=5.0)
        assert radius(el) == pytest.approx(0.75, rel=1e-12)

    def test_angular_momentum_is_conserved(self):
        el = lose_mass(a=1.0, e=0.5, w=0.0, nu=np.pi / 2, m_total=25.0, dm=5.0)
        assert el["p"] * 20.0 == pytest.approx(0.75 * 25.0, rel=1e-12)

    def test_circular_shortcut(self):
        # For a circular start: e' = dm/M', a' = a*M'/(M - 2*dm), w' = theta.
        el = lose_mass(a=1.0, e=0.0, w=0.0, nu=1.1, m_total=25.0, dm=10.0)
        assert el["e"] == pytest.approx(10.0 / 15.0, rel=1e-12)
        assert el["a"] == pytest.approx(3.0, rel=1e-12)
        assert el["w"] == pytest.approx(1.1, rel=1e-12)
        # The event point becomes periapsis.
        assert el["a"] * (1.0 - el["e"]) == pytest.approx(1.0, rel=1e-12)

    def test_unbound_is_reported(self):
        el = lose_mass(a=1.0, e=0.0, w=0.0, nu=1.1, m_total=25.0, dm=13.6)
        assert el["e"] == pytest.approx(13.6 / 11.4, rel=1e-12)
        assert el["e"] >= 1.0
        assert not el["bound"]
        assert el["a"] == np.inf

    def test_circularising_singularity_keeps_position(self):
        # e = dm/M, loss at apoapsis: e' -> 0 and w' is meaningless.
        m_total, dm = 25.0, 5.0
        el = lose_mass(a=1.0, e=dm / m_total, w=0.0, nu=np.pi, m_total=m_total, dm=dm)
        assert el["e"] == pytest.approx(0.0, abs=1e-12)
        # w' is garbage, but nu' = theta - w' still gives the right radius.
        assert radius(el) == pytest.approx(1.0 + dm / m_total, rel=1e-12)

    def test_no_loss_is_identity(self):
        el = lose_mass(a=2.0, e=0.3, w=0.7, nu=1.2, m_total=10.0, dm=0.0)
        assert el["a"] == pytest.approx(2.0, rel=1e-12)
        assert el["e"] == pytest.approx(0.3, rel=1e-12)
        assert el["w"] == pytest.approx(0.7, rel=1e-12)
        assert el["nu"] == pytest.approx(1.2, rel=1e-12)

    def test_rejects_total_loss(self):
        with pytest.raises(ValueError):
            lose_mass(a=1.0, e=0.0, w=0.0, nu=0.0, m_total=10.0, dm=10.0)


class TestSupernova:
    """The event: positions continuous, barycentre moves, orbit responds."""

    def _system(self, ecc=0.3, mass=1.4, t=10.0):
        from astronim import Body, OrbitGroup, Supernova, System, TimeMap

        star, comp = Body("star", 15.0), Body("companion", 10.0)
        binary = OrbitGroup(star, comp, sep=3.0, ecc=ecc, name="binary")
        boom = Supernova("boom", star, binary, t=t, mass=mass)
        return System(binary, TimeMap.linear(0, 20.0), events=[boom]), star, comp, boom

    def test_positions_are_continuous(self):
        system, star, comp, boom = self._system()
        before = system.evaluate(float(system.s_at(boom.t - 1e-6)))
        after = system.evaluate(float(system.s_at(boom.t + 1e-6)))
        for node in (star, comp):
            assert np.allclose(before.pos[node], after.pos[node], atol=1e-3)

    def test_barycentre_moves(self):
        system, star, comp, boom = self._system()
        before = system.evaluate(float(system.s_at(boom.t - 1e-6)))
        after = system.evaluate(float(system.s_at(boom.t + 1e-6)))
        assert not np.allclose(before.centre_of_mass(), after.centre_of_mass(), atol=1e-3)

    def test_orbit_widens(self):
        system, star, comp, boom = self._system()
        assert boom.elements["a"] > 3.0
        assert boom.elements["bound"]

    def test_mass_drops(self):
        system, star, comp, boom = self._system()
        assert float(star.mass_at(boom.t - 1.0)) == pytest.approx(15.0)
        assert float(star.mass_at(boom.t + 1.0)) == pytest.approx(1.4)

    def test_rejects_gain(self):
        from astronim import Body, OrbitGroup, Supernova

        star, comp = Body("star", 15.0), Body("companion", 10.0)
        binary = OrbitGroup(star, comp, sep=3.0)
        with pytest.raises(ValueError):
            Supernova("boom", star, binary, t=10.0, mass=20.0)

    def test_unbound_keeps_periapsis(self):
        # A loss big enough to unbind cannot be drawn as an ellipse, so
        # the fallback keeps the periapsis distance exact.
        system, star, comp, boom = self._system(mass=1.4, t=4.0)
        assert not boom.elements["bound"]
        q = boom.elements["q"]
        a = float(np.asarray(system.get_node_by_name("binary").sep(boom.t + 1.0)))
        e = float(np.asarray(system.get_node_by_name("binary").ecc(boom.t + 1.0)))
        assert e == pytest.approx(0.99)
        assert a * (1.0 - e) == pytest.approx(q, rel=1e-6)

    def test_unbound_positions_still_continuous(self):
        system, star, comp, boom = self._system(mass=1.4, t=4.0)
        before = system.evaluate(float(system.s_at(boom.t - 1e-6)))
        after = system.evaluate(float(system.s_at(boom.t + 1e-6)))
        for node in (star, comp):
            assert np.allclose(before.pos[node], after.pos[node], atol=1e-3)


class TestSupernovaArtists:
    def _view(self):
        from astronim import Body, OrbitGroup, Supernova, System, TimeMap
        from astronim.render import SystemView

        star, comp = Body("star", 15.0), Body("companion", 10.0)
        binary = OrbitGroup(star, comp, sep=3.0, name="binary")
        boom = Supernova("boom", star, binary, t=10.0, mass=1.4)
        sys = System(binary, TimeMap.linear(0.0, 20.0), events=[boom])
        return SystemView(sys), boom

    def test_the_registry_gives_it_a_shockwave(self):
        from astronim.render import ShockwaveArtist

        view, boom = self._view()
        art = view.artist(boom, "shockwave")
        assert isinstance(art, ShockwaveArtist)
        assert art.t_boom == pytest.approx(10.0)

    def test_the_shockwave_can_be_removed(self):
        from astronim import Body, OrbitGroup, Supernova, System, TimeMap
        from astronim.render import SystemView

        star, comp = Body("star", 15.0), Body("companion", 10.0)
        binary = OrbitGroup(star, comp, sep=3.0, name="binary")
        boom = Supernova("boom", star, binary, t=10.0, mass=1.4)
        sys = System(binary, TimeMap.linear(0.0, 20.0), events=[boom])
        view = SystemView(sys, overrides={boom: {"shockwave": None}})
        with pytest.raises(KeyError):
            view.artist(boom, "shockwave")

"""Tests for the star artist and the Roche shape factory.

The artist knows only its subject and a shape function; the Roche knowledge
lives in ``roche_shape``.  These tests pin both halves of that split, plus the
two bugs the split fixed.
"""

import numpy as np
import pytest
from scipy.spatial import ConvexHull

from astronim import Body, FixedOrbits, OrbitGroup, System, TimeMap
from astronim.render.artists import StarArtist, roche_shape
from astronim.render.artists.sphere import SphereArtist
from astronim.render.artists.star import disc
from astronim.render.base import binary_frame
from astronim.render.shapes import ANCHORS
from astronim.roche import roche_lobe

T_END = 10.0
_Z = np.array([0.0, 0.0, 1.0])


def build(r_donor, sep=1.0, m_donor=1.5, m_acc=1.0):
    donor = Body("donor", m_donor, radius=r_donor)
    acc = Body("accretor", m_acc, radius=0.02)
    binary = OrbitGroup(donor, acc, sep=sep, name="binary")
    sysm = System(binary, TimeMap.linear(0, T_END), speed=FixedOrbits("binary", 8, gamma=1.0))
    return sysm, donor, acc


def frame_at(sysm, s=0.0, scale=1.0):
    frame = sysm.evaluate(s)
    frame.scale = scale
    return frame


def curve_of(mobject, per_curve=24):
    """The drawn curve of a mobject, sampled from its cubic control points.

    ``set_points`` stores four control points per curve, and the curve passes
    through the first and last of each.  Measuring the control points instead
    would overstate the extent, because the handles reach past the anchors.
    """
    p = np.asarray(mobject.points, dtype=float).reshape(-1, 4, 3)
    t = np.linspace(0.0, 1.0, per_curve, endpoint=False)[None, :, None]
    b = (1 - t) ** 3 * p[:, :1] + 3 * (1 - t) ** 2 * t * p[:, 1:2] + 3 * (1 - t) * t**2 * p[:, 2:3] + t**3 * p[:, 3:4]
    return b.reshape(-1, 3)


def extent(mobject, anchor):
    """The largest distance from ``anchor`` to the drawn curve."""
    return np.linalg.norm(curve_of(mobject)[:, :2] - anchor[:2], axis=1).max()


class TestBinaryFrame:
    """The one place that turns two nodes into the numbers a Roche shape needs."""

    def test_it_returns_the_direction_separation_and_mass_ratio(self):
        sysm, donor, acc = build(r_donor=0.28, sep=2.0, m_donor=1.5, m_acc=1.0)
        e1, sep, q = binary_frame(frame_at(sysm), donor, acc)
        assert np.isclose(sep, 2.0)
        assert np.isclose(q, 1.0 / 1.5)
        assert np.isclose(np.linalg.norm(e1), 1.0)

    def test_the_direction_points_from_the_donor_to_the_accretor(self):
        sysm, donor, acc = build(r_donor=0.28)
        frame = frame_at(sysm)
        e1, _, _ = binary_frame(frame, donor, acc)
        d = np.asarray(frame.get_node_state(acc).pos) - np.asarray(frame.get_node_state(donor).pos)
        assert np.allclose(e1, d / np.linalg.norm(d))

    def test_a_coincident_pair_does_not_divide_by_zero(self):
        # Two bodies at the same place have no direction; the shape must still
        # be drawable rather than raising.
        sysm, donor, acc = build(r_donor=0.28, sep=0.0)
        e1, sep, _ = binary_frame(frame_at(sysm), donor, acc)
        assert sep == 0.0
        assert np.allclose(e1, [1.0, 0.0, 0.0])


class TestTheSmallRadiusRule:
    """Below the table's smallest level the surface is a scaled sphere."""

    def test_a_tiny_donor_is_a_circle_of_the_drawn_radius(self):
        # The table's smallest level is r_eq = 0.03 of the separation.  A donor
        # below that must not be drawn as a 0.03 sphere.
        sysm, donor, acc = build(r_donor=0.01)
        frame = frame_at(sysm, scale=2.25)
        out = roche_shape(donor, acc)(frame, frame.right, frame.up, 0.01 * 2.25)
        assert np.isclose(np.linalg.norm(out, axis=1).mean(), 0.01 * 2.25, rtol=5e-3)

    def test_the_circle_is_round(self):
        # The smallest level is a sphere to 9 parts in 1e4, but its projected
        # hull is a coarse polygon and resampling to ANCHORS cuts its corners,
        # so the outline is round to 2.3e-3 -- invisible, and not exact.
        sysm, donor, acc = build(r_donor=0.01)
        frame = frame_at(sysm)
        out = roche_shape(donor, acc)(frame, frame.right, frame.up, 0.01)
        r = np.linalg.norm(out, axis=1)
        assert np.allclose(r, r.mean(), rtol=5e-3)

    def test_crossing_the_smallest_level_has_no_jump(self):
        # The smallest level already agrees with a sphere to 9 parts in 1e4, so
        # the polygon's size must be continuous across the boundary.
        sizes = []
        for frac in (0.028, 0.029, 0.030, 0.031, 0.032):
            sysm, donor, acc = build(r_donor=frac)
            frame = frame_at(sysm)
            out = roche_shape(donor, acc)(frame, frame.right, frame.up, frac)
            sizes.append(np.linalg.norm(out, axis=1).mean())
        sizes = np.array(sizes)
        assert np.allclose(sizes, [0.028, 0.029, 0.030, 0.031, 0.032], rtol=2e-3)
        assert np.all(np.diff(sizes) > 0.0)

    def test_the_surface_scales_below_the_table(self):
        # The physics, not the artist, owns the small-radius rule.  The same
        # claim is made directly against RocheLobe in test_roche_lobe.py; this
        # one only checks that the factory passes the radius through.
        lobe = roche_lobe(1.0 / 1.5)
        sysm, donor, acc = build(r_donor=0.01)
        frame = frame_at(sysm)
        out = roche_shape(donor, acc)(frame, frame.right, frame.up, 0.01)
        assert np.isclose(np.linalg.norm(out, axis=1).mean(), 0.01, rtol=5e-3)
        assert lobe.r_eq[0] > 0.01


class TestTheLobeShape:
    """At and above the smallest level the silhouette is the lobe."""

    def test_at_the_lobe_radius_the_outline_reaches_l1(self):
        lobe = roche_lobe(1.0 / 1.5)
        sysm, donor, acc = build(r_donor=lobe.r_full)
        frame = frame_at(sysm)
        out = roche_shape(donor, acc)(frame, frame.right, frame.up, lobe.r_full)
        assert np.isclose(np.linalg.norm(out, axis=1).max(), lobe.l1_distance, rtol=5e-3)

    def test_the_outline_is_rotated_with_the_binary_not_shrunk(self):
        # The lobe is built along +x; the binary's donor-to-accretor direction
        # rotates, so the silhouette must rotate with it and keep its size.
        lobe = roche_lobe(1.0 / 1.5)
        sysm, donor, acc = build(r_donor=lobe.r_full)
        sizes = []
        for s in (0.0, 0.1, 0.25, 0.5):
            frame = frame_at(sysm, s)
            out = roche_shape(donor, acc)(frame, frame.right, frame.up, lobe.r_full)
            sizes.append(np.linalg.norm(out, axis=1).max())
        assert np.allclose(sizes, lobe.l1_distance, rtol=5e-3)

    def test_a_donor_larger_than_the_lobe_keeps_its_own_size(self):
        # Step 7b: a star bigger than its lobe is no longer clamped to it.  The
        # lobe shrinks with the separation, so clamping drew a fixed-radius
        # giant smaller and smaller as its companion plunged in.
        lobe = roche_lobe(1.0 / 1.5)
        sysm, donor, acc = build(r_donor=0.60)
        big = roche_shape(donor, acc)(frame_at(sysm), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), 0.60)
        assert np.linalg.norm(big, axis=1).max() > lobe.l1_distance

    def test_the_tip_points_at_the_companion(self):
        # The offsets are measured from the donor, so the lobe's longest reach is
        # along the donor-to-accretor direction.  Which way that is in the
        # projected frame depends on the orbit phase, so compare directions
        # rather than assuming +x.  The lobe is asymmetric, so its boundary
        # centroid is *not* the donor and must not be asserted to be.
        lobe = roche_lobe(1.0 / 1.5)
        sysm, donor, acc = build(r_donor=lobe.r_full)
        frame = frame_at(sysm)
        out = roche_shape(donor, acc)(frame, frame.right, frame.up, lobe.r_full)
        tip = out[np.argmax(np.linalg.norm(out, axis=1))]
        p0 = np.asarray(frame.get_node_state(donor).pos, dtype=float)
        p2 = np.asarray(frame.get_node_state(acc).pos, dtype=float)
        toward = (p2 - p0) / np.linalg.norm(p2 - p0)
        assert np.dot(tip / np.linalg.norm(tip), toward[:2]) > 0.999

    def test_the_outline_is_a_closed_outline_not_a_spiral(self):
        # The lobe table returns its surface in Fibonacci-spiral order, so
        # joining those points in order scribbles across the shape.  The
        # silhouette must trace the edge: its path length is the hull's
        # perimeter, not hundreds of times it.
        lobe = roche_lobe(1.0 / 1.5)
        sysm, donor, acc = build(r_donor=lobe.r_full)
        frame = frame_at(sysm)
        out = roche_shape(donor, acc)(frame, frame.right, frame.up, lobe.r_full)
        closed = np.vstack([out, out[:1]])
        path = np.linalg.norm(np.diff(closed, axis=0), axis=1).sum()
        hull = out[ConvexHull(out).vertices]
        perimeter = np.linalg.norm(np.diff(np.vstack([hull, hull[:1]]), axis=0), axis=1).sum()
        assert np.isclose(path, perimeter, rtol=1e-6)

    def test_the_outline_has_the_shared_anchor_count(self):
        lobe = roche_lobe(1.0 / 1.5)
        sysm, donor, acc = build(r_donor=lobe.r_full)
        frame = frame_at(sysm)
        out = roche_shape(donor, acc)(frame, frame.right, frame.up, lobe.r_full)
        assert len(out) == ANCHORS

    def test_the_outline_scales_with_the_view_unit(self):
        # The offsets are in scene units, so doubling the view's unit doubles
        # them.  Returning separation units would leave them unchanged.
        lobe = roche_lobe(1.0 / 1.5)
        sizes = []
        for unit in (1.0, 2.0, 4.0):
            sysm, donor, acc = build(r_donor=lobe.r_full)
            frame = frame_at(sysm, scale=unit)
            out = roche_shape(donor, acc)(frame, frame.right, frame.up, lobe.r_full * unit)
            sizes.append(np.linalg.norm(out, axis=1).max())
        assert np.allclose(sizes, np.array([1.0, 2.0, 4.0]) * lobe.l1_distance, rtol=5e-3)


class TestTheOutOfPlaneComponent:
    """Bug 1: the lobe's z component was dropped, flattening it under any tilt."""

    def test_the_edge_on_height_is_the_surfaces_z_extent(self):
        # Seen edge-on (right = e1, up = z) the silhouette's height is the lobe's
        # extent along the orbit normal.  Dropping z made it exactly zero, so
        # this is the bug's regression test.
        lobe = roche_lobe(1.0 / 1.5)
        surface = lobe.surface(lobe.r_full)
        expected = surface[:, 2].max() - surface[:, 2].min()
        sysm, donor, acc = build(r_donor=lobe.r_full)
        frame = frame_at(sysm)
        e1, _, _ = binary_frame(frame, donor, acc)
        out = roche_shape(donor, acc)(frame, e1, _Z, lobe.r_full)
        assert np.isclose(out[:, 1].max() - out[:, 1].min(), expected, rtol=5e-3)
        assert expected > 0.5 * lobe.l1_distance

    def test_face_on_is_unchanged_by_the_fix(self):
        # The z component projects to nothing face-on, so the face-on silhouette
        # must be the same as projecting only x and y.
        lobe = roche_lobe(1.0 / 1.5)
        sysm, donor, acc = build(r_donor=lobe.r_full)
        frame = frame_at(sysm)
        e1, sep, _ = binary_frame(frame, donor, acc)
        out = roche_shape(donor, acc)(frame, np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), lobe.r_full)
        surface = lobe.surface(lobe.r_full)
        axes = np.stack([e1, np.cross(_Z, e1), _Z])
        flat = surface @ axes @ np.stack([[1.0, 0, 0], [0, 1.0, 0]], axis=1)
        assert np.isclose(np.linalg.norm(out, axis=1).max(), np.linalg.norm(flat, axis=1).max() * sep, rtol=5e-3)


class TestNoCompanionNoDistortion:
    """A donor whose companion has gone is a plain disc, not a lobe at nothing."""

    def test_a_companion_of_zero_mass_gives_a_round_disc(self):
        # After a supernova the companion has no mass, so there is no L1 and no
        # lobe.  The donor must not keep pointing at where the companion was.
        sysm, donor, acc = build(r_donor=0.28, m_acc=0.0)
        frame = frame_at(sysm)
        out = roche_shape(donor, acc, fill=1.0)(frame, frame.right, frame.up, 0.28)
        r = np.linalg.norm(out, axis=1)
        assert np.allclose(r, 0.28, rtol=5e-3)

    def test_an_inactive_companion_gives_a_round_disc(self):
        # A ``Switch`` stage can hide the companion while it still has mass.
        # The shape follows what is drawn, so it must go round too.
        sysm, donor, acc = build(r_donor=0.28)
        frame = frame_at(sysm)
        frame.active[acc] = False
        out = roche_shape(donor, acc, fill=1.0)(frame, frame.right, frame.up, 0.28)
        r = np.linalg.norm(out, axis=1)
        assert np.allclose(r, 0.28, rtol=5e-3)

    def test_the_disc_is_the_one_the_default_shape_draws(self):
        # The fallback is ``disc``, not a second circle: a donor with no
        # companion must look exactly like a star that never had one.
        sysm, donor, acc = build(r_donor=0.28, m_acc=0.0)
        frame = frame_at(sysm)
        out = roche_shape(donor, acc, fill=1.0)(frame, frame.right, frame.up, 0.28)
        assert np.allclose(out, disc(frame, frame.right, frame.up, 0.28))

    def test_a_live_companion_still_gives_a_lobe(self):
        # The guard must not swallow the normal case: a lobe-filling donor with
        # a real companion is still pointed.
        sysm, donor, acc = build(r_donor=0.28)
        frame = frame_at(sysm)
        out = roche_shape(donor, acc, fill=1.0)(frame, frame.right, frame.up, 0.28)
        r = np.linalg.norm(out, axis=1)
        assert r.max() / r.min() > 1.1


class TestTheArtist:
    """The artist places the shape at the anchor and scales the halo about it."""

    def test_the_polygon_is_placed_at_the_anchor(self):
        # Every point is anchor + (ox, oy, 0), so the z coordinate is the
        # anchor's and the xy offsets are the outline.  The anchor is the
        # donor's position, which is what the view's camera expects.
        sysm, donor, acc = build(r_donor=0.28)
        frame = frame_at(sysm)
        artist = StarArtist(donor)
        artist.update_from_frame(frame)
        assert np.allclose(artist.anchor, frame.get_node_state(donor).pos)
        assert np.allclose(artist.body_poly.points[:, 2], artist.anchor[2])

    def test_the_default_shape_is_a_disc_of_the_drawn_radius(self):
        sysm, donor, acc = build(r_donor=0.28)
        frame = frame_at(sysm)
        artist = StarArtist(donor)
        artist.update_from_frame(frame)
        assert np.isclose(extent(artist.body_poly, artist.anchor), 0.28, rtol=1e-3)
        assert len(disc(frame, frame.right, frame.up, 0.28)) == ANCHORS

    def test_the_default_shape_imports_nothing_from_roche(self):
        # The artist must not know about binaries; only the factory does.
        import astronim.render.artists.star as module

        assert not hasattr(module, "roche_lobe")
        assert not hasattr(module, "roche_shape")

    def test_the_halo_copies_are_scaled_about_the_anchor(self):
        sysm, donor, acc = build(r_donor=0.28)
        frame = frame_at(sysm)
        artist = StarArtist(donor)
        artist.update_from_frame(frame)
        base = extent(artist.body_poly, artist.anchor)
        for poly, (scale, _) in zip(artist.glow_polys, ((1.20, 0), (1.13, 0), (1.07, 0), (1.03, 0)), strict=True):
            assert np.isclose(extent(poly, artist.anchor) / base, scale, rtol=1e-6)

    def test_glow_zero_hides_the_halo(self):
        sysm, donor, acc = build(r_donor=0.28)
        frame = frame_at(sysm)
        artist = StarArtist(donor, glow=0.0)
        artist.update_from_frame(frame)
        assert all(p.get_fill_opacity() == 0.0 for p in artist.glow_polys)

    def test_glow_is_the_halos_reach(self):
        # ``glow`` scales how far the halo reaches past the body: 0.2 is the
        # default, 0.4 doubles it.  A positive glow also means a visible halo.
        sysm, donor, acc = build(r_donor=0.28)
        frame = frame_at(sysm)
        reaches = []
        for glow in (0.2, 0.4):
            artist = StarArtist(donor, glow=glow)
            artist.update_from_frame(frame)
            base = extent(artist.body_poly, artist.anchor)
            reaches.append(extent(artist.glow_polys[0], artist.anchor) / base)
            assert all(p.get_fill_opacity() > 0.0 for p in artist.glow_polys)
        assert np.isclose(reaches[1] - 1.0, 2.0 * (reaches[0] - 1.0), rtol=1e-6)

    def test_it_follows_its_subject(self):
        # The view hides an artist whose subject stops existing, so this must be
        # True or a removed donor would keep its polygon on screen.
        sysm, donor, acc = build(r_donor=0.28)
        assert StarArtist(donor).follows is True

    def test_the_colour_and_opacity_match_a_sphere_artist(self):
        # The star reuses the sphere's look, so the two must agree for the same
        # body -- otherwise swapping one for the other would change the colour.
        sysm, donor, acc = build(r_donor=0.28)
        frame = frame_at(sysm)
        sphere = SphereArtist(donor)
        sphere.update_from_frame(frame)
        star = StarArtist(donor)
        star.update_from_frame(frame)
        assert star.body_poly.get_fill_color() == sphere.disc.get_fill_color()
        assert star.body_poly.get_fill_opacity() == pytest.approx(sphere.disc.get_fill_opacity())

    def test_a_zero_radius_hides_every_polygon(self):
        sysm, donor, acc = build(r_donor=0.0)
        frame = frame_at(sysm)
        artist = StarArtist(donor)
        artist.update_from_frame(frame)
        assert all(p.get_fill_opacity() == 0.0 for p in artist.polys)

    def test_the_polygons_are_built_once(self):
        # The body and halo polygons exist from __init__ and only change their
        # points, so a per-frame update allocates nothing.
        sysm, donor, acc = build(r_donor=0.28)
        artist = StarArtist(donor)
        before = [id(p) for p in artist.polys]
        for s in (0.0, 0.2, 0.4):
            artist.update_from_frame(frame_at(sysm, s))
        assert before == [id(p) for p in artist.polys]

    def test_the_shape_is_a_plain_vmobject(self):
        # Not a Polygon with placeholder vertices: the points are set outright.
        from manim import VMobject

        sysm, donor, acc = build(r_donor=0.28)
        artist = StarArtist(donor)
        assert all(type(p) is VMobject for p in artist.polys)


class TestTheRadiusScale:
    """Bug 2: radius_scale and min_radius had no effect on the shape."""

    def test_the_radius_scale_reaches_the_roche_shape(self):
        # The bug was that the artist computed the drawn radius and the shape
        # re-read the raw one.  With the radius passed in, the scale must show.
        lobe = roche_lobe(1.0 / 1.5)
        sysm, donor, acc = build(r_donor=0.05)
        frame = frame_at(sysm)
        sizes = []
        for rs in (1.0, 2.0):
            artist = StarArtist(donor, shape=roche_shape(donor, acc), radius_scale=rs)
            artist.update_from_frame(frame)
            sizes.append(extent(artist.body_poly, artist.anchor))
        assert np.isclose(sizes[1], 2.0 * sizes[0], rtol=1e-3)
        assert sizes[0] < lobe.l1_distance

    def test_the_minimum_radius_is_applied(self):
        # A star below the minimum is drawn at the minimum, so it stays visible.
        sysm, donor, acc = build(r_donor=0.001)
        frame = frame_at(sysm)
        artist = StarArtist(donor, min_radius=0.05)
        artist.update_from_frame(frame)
        assert np.isclose(extent(artist.body_poly, artist.anchor), 0.05, rtol=1e-3)


class TestTheFillArgument:
    """``fill`` is an argument of the factory, not a style on the artist."""

    def test_fill_above_one_grows_the_star_past_the_lobe(self):
        # ``fill`` is a fraction of the full lobe and now accepts values above
        # 1, so an example can set an overfilled donor by hand.  The star grows
        # instead of being clamped at the lobe.
        lobe = roche_lobe(1.0 / 1.5)
        sysm, donor, acc = build(r_donor=0.05)
        frame = frame_at(sysm)
        sizes = []
        for fill in (1.0, 1.5, 5.0):
            artist = StarArtist(donor, shape=roche_shape(donor, acc, fill=fill))
            artist.update_from_frame(frame)
            sizes.append(extent(artist.body_poly, artist.anchor))
        assert sizes[0] < sizes[1] < sizes[2]
        assert np.isclose(sizes[0], lobe.l1_distance, rtol=5e-3)

    def test_fill_none_uses_the_radius(self):
        sysm, donor, acc = build(r_donor=0.05)
        frame = frame_at(sysm)
        artist = StarArtist(donor, shape=roche_shape(donor, acc))
        artist.update_from_frame(frame)
        assert np.isclose(extent(artist.body_poly, artist.anchor), 0.05, rtol=1e-3)

    def test_fill_may_be_a_quantity(self):
        from astronim.quantities import Quantity

        lobe = roche_lobe(1.0 / 1.5)
        sysm, donor, acc = build(r_donor=0.05)
        artist = StarArtist(donor, shape=roche_shape(donor, acc, fill=Quantity.ramp(0.0, T_END, 0.0, 1.0)))
        artist.update_from_frame(frame_at(sysm, 0.0))
        assert artist.body_poly.get_fill_opacity() == 0.0
        artist.update_from_frame(frame_at(sysm, T_END))
        assert np.isclose(extent(artist.body_poly, artist.anchor), lobe.l1_distance, rtol=5e-3)

    def test_fill_may_be_a_value_tracker(self):
        from manim import ValueTracker

        lobe = roche_lobe(1.0 / 1.5)
        sysm, donor, acc = build(r_donor=0.05)
        tracker = ValueTracker(0.0)
        artist = StarArtist(donor, shape=roche_shape(donor, acc, fill=tracker))
        artist.update_from_frame(frame_at(sysm, 0.0))
        assert artist.body_poly.get_fill_opacity() == 0.0
        tracker.set_value(1.0)
        artist.update_from_frame(frame_at(sysm, 0.0))
        assert np.isclose(extent(artist.body_poly, artist.anchor), lobe.l1_distance, rtol=5e-3)

    def test_a_zero_fill_draws_nothing(self):
        # A star that has lost its whole envelope has no lobe to draw, and a
        # zero-radius surface has no hull.
        sysm, donor, acc = build(r_donor=0.05)
        artist = StarArtist(donor, shape=roche_shape(donor, acc, fill=0.0))
        artist.update_from_frame(frame_at(sysm))
        assert all(p.get_fill_opacity() == 0.0 for p in artist.polys)

    def test_fill_is_not_a_style(self):
        # It belongs to the factory, so the artist must reject it rather than
        # silently ignore it.
        sysm, donor, acc = build(r_donor=0.05)
        with pytest.raises(TypeError, match="fill"):
            StarArtist(donor, fill=1.0)


class TestTheFrameAxes:
    """The artist reads the screen axes from the frame, never hard-codes them."""

    def test_the_frame_defaults_to_face_on(self):
        sysm, _, _ = build(r_donor=0.28)
        frame = frame_at(sysm)
        assert np.allclose(frame.right, [1.0, 0.0, 0.0])
        assert np.allclose(frame.up, [0.0, 1.0, 0.0])

    def test_the_shape_uses_the_axes_it_is_given(self):
        # A frame whose axes are swapped must give a different silhouette, which
        # proves the shape is not hard-coding (1,0,0) and (0,1,0).
        lobe = roche_lobe(1.0 / 1.5)
        sysm, donor, acc = build(r_donor=lobe.r_full)
        frame = frame_at(sysm)
        shape = roche_shape(donor, acc)
        a = shape(frame, frame.right, frame.up, lobe.r_full)
        b = shape(frame, np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]), lobe.r_full)
        assert not np.isclose(a[:, 0].max(), b[:, 0].max(), rtol=1e-3)


class TestTheDiscShape:
    """The default shape is a plain circle, independent of any companion."""

    def test_it_is_a_circle_of_the_radius(self):
        out = disc(None, np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), 0.3)
        assert np.allclose(np.linalg.norm(out, axis=1), 0.3, rtol=1e-12)
        assert len(out) == ANCHORS


class TestTheSharedShape:
    """One shape function serves the star and the stream, so they cannot drift."""

    def test_a_partial_fill_is_smaller_than_the_full_lobe(self):
        # The shape is the star's current outline, not the full lobe: a donor
        # drawn at 40% must not get a full-lobe-sized halo.
        lobe = roche_lobe(1.0 / 1.5)
        sysm, donor, acc = build(r_donor=lobe.r_full)
        frame = frame_at(sysm)
        full = roche_shape(donor, acc, fill=1.0)(frame, frame.right, frame.up, lobe.r_full)
        part = roche_shape(donor, acc, fill=0.4)(frame, frame.right, frame.up, lobe.r_full)
        assert np.linalg.norm(part, axis=1).max() < 0.6 * np.linalg.norm(full, axis=1).max()

    def test_the_shape_is_none_when_the_nodes_coincide(self):
        sysm, donor, acc = build(r_donor=0.28, sep=0.0)
        frame = frame_at(sysm)
        assert roche_shape(donor, acc)(frame, frame.right, frame.up, 0.28) is None

    def test_the_shape_scales_with_the_view_unit(self):
        lobe = roche_lobe(1.0 / 1.5)
        sizes = []
        for unit in (1.0, 2.0):
            sysm, donor, acc = build(r_donor=lobe.r_full)
            frame = frame_at(sysm, scale=unit)
            out = roche_shape(donor, acc, fill=1.0)(frame, frame.right, frame.up, lobe.r_full)
            sizes.append(np.linalg.norm(out, axis=1).max())
        assert np.isclose(sizes[1], 2.0 * sizes[0], rtol=1e-9)


class TestADonorLargerThanItsLobe:
    """Step 7b: the lobe blends back into a circle as the star outgrows it.

    The lobe scales with the separation, so clamping a fixed-radius giant to it
    drew the giant smaller and smaller as its companion plunged in.  A giant
    should keep its size and swallow the companion.
    """

    @staticmethod
    def _outline(f, sep=1.0, radius=0.28):
        sysm, donor, acc = build(r_donor=radius, sep=sep)
        frame = frame_at(sysm)
        return roche_shape(donor, acc, fill=f)(frame, frame.right, frame.up, radius)

    @staticmethod
    def _from_radius(sep=1.0, radius=0.28):
        # ``fill=None`` derives ``f`` from the drawn radius, which is the
        # common-envelope case: a giant of fixed size, a shrinking separation.
        sysm, donor, acc = build(r_donor=radius, sep=sep)
        frame = frame_at(sysm)
        return roche_shape(donor, acc)(frame, frame.right, frame.up, radius)

    @staticmethod
    def _area(out):
        x, y = out[:, 0], out[:, 1]
        return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))

    def test_the_shape_is_continuous_at_f_one(self):
        # The blend starts at f = 1, so a star just over its lobe must not jump.
        # Resampling to evenly spaced angles broke this: the points moved even
        # where the shape did not.
        lobe = roche_lobe(1.0 / 1.5)
        at = self._outline(1.0)
        just_over = self._outline(1.0 + 1e-6)
        assert np.allclose(at, just_over, atol=1e-6)
        assert lobe.l1_distance > lobe.r_full

    def test_at_the_l1_distance_the_outline_is_a_circle(self):
        # The blend completes when the star's reach equals the separation, i.e.
        # when it has swallowed the companion's centre.  Past that there is
        # nothing left to point at.
        lobe = roche_lobe(1.0 / 1.5)
        f = (lobe.x2 - lobe.x1) / lobe.r_full
        out = self._outline(f * 1.05)
        r = np.linalg.norm(out, axis=1)
        assert np.allclose(r, r.mean(), rtol=1e-6)
        assert np.isclose(r.mean(), f * 1.05 * lobe.r_full, rtol=1e-6)

    def test_the_area_never_decreases_as_the_star_grows(self):
        # A bigger star must never be drawn smaller.  The tolerance is 0.1%:
        # the lobe's projected area is 8.9% larger than a circle of the same
        # volume-equivalent radius, so rounding the tip off must lose a little.
        areas = np.array([self._area(self._outline(f)) for f in np.linspace(0.2, 2.0, 40)])
        assert np.all(np.diff(areas) > -1e-3 * areas[:-1])

    def test_a_fixed_radius_giant_keeps_its_size_as_the_separation_shrinks(self):
        # The common-envelope case.  Clamped to the lobe, the giant shrank from
        # 0.28 to 0.04 as the separation went from 1 to 0.1.
        sizes = [np.linalg.norm(self._from_radius(sep=sep), axis=1).max() for sep in (1.0, 0.5, 0.2, 0.1)]
        assert min(sizes) > 0.9 * max(sizes)
        assert min(sizes) > 0.25

    def test_the_teardrop_shows_only_near_the_lobe_radius(self):
        # The point of the window: a star well inside its lobe is a circle, one
        # about the size of its lobe is a teardrop, and one that has swallowed
        # the companion is a circle again.
        lobe = roche_lobe(1.0 / 1.5)
        roundness = []
        for f in (0.3, 1.0, (lobe.x2 - lobe.x1) / lobe.r_full * 1.05):
            r = np.linalg.norm(self._outline(f), axis=1)
            roundness.append(r.min() / r.max())
        assert roundness[0] > 0.99
        assert roundness[1] < 0.85
        assert roundness[2] > 0.999

    def test_the_shape_follows_the_same_blend(self):
        # The stream's shells are the union of the star's outline and the
        # ribbon, so the shape must blend too or the halo would be a lobe
        # around a circle.
        lobe = roche_lobe(1.0 / 1.5)
        sysm, donor, acc = build(r_donor=0.28)
        frame = frame_at(sysm)
        f = (lobe.x2 - lobe.x1) / lobe.r_full * 1.05
        out = roche_shape(donor, acc, fill=f)(frame, frame.right, frame.up, 0.28)
        r = np.linalg.norm(out, axis=1)
        assert np.allclose(r, r.mean(), rtol=1e-6)

    def test_the_companion_is_drawn_above_the_star_that_swallows_it(self):
        # A giant that has engulfed its companion must not hide it: the
        # companion is drawn after the donor, so it stays visible on top.
        from astronim import MassTransfer
        from astronim.render import SystemView

        donor = Body("donor", 1.5, radius=0.28)
        acc = Body("accretor", 1.0, radius=0.02)
        transfer = MassTransfer(donor, acc, start=0.2, stop=0.8, amount=0.1)
        sysm = System(OrbitGroup(donor, acc, sep=0.2, name="b"), TimeMap.linear(0, T_END), events=[transfer])
        view = SystemView(sysm)
        order = [type(a).__name__ for a in view.artists]
        assert order.index("SphereArtist") > order.index("StarArtist")
        frame = sysm.evaluate(0.5)
        d = np.linalg.norm(np.asarray(frame.get_node_state(acc).pos) - np.asarray(frame.get_node_state(donor).pos))
        assert d < float(frame.get_node_state(donor).radius)

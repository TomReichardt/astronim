"""The default look of each kind of subject.

A subject says *what it is*; this module says *how it looks*.  Each entry maps
an artist *name* to a factory, which is one of three shapes:

* an :class:`~astronim.render.base.Artist` subclass, built as ``cls(subject)``::

      Star: {"sphere": SphereArtist}

* a ``(cls, kwargs)`` pair, built as ``cls(subject, **kwargs)`` -- a default
  style without subclassing::

      Star: {"sphere": (SphereArtist, {"glow": 0.4})}

* a callable ``subject -> Artist``, for artists that need more than the subject
  (a trail needs its group, a stream needs the event's donor and rate)::

      Supernova: {"shockwave": _shockwave}

The name is the key an artist is addressed by, so ``view.find(star, "sphere")``
finds the sphere.  Lookup walks the subject's MRO, so the most specific entry
wins.

Which kinds add which artists:

===============  ==========================================
Kind             Artists
===============  ==========================================
``Leaf``         ``label``
``Body``         ``sphere``, ``label``
``Star``         ``sphere`` (with a glow), ``label``
``Ring``         ``ring``
``Supernova``    ``shockwave``
``MassTransfer`` ``stream``, ``particles``, ``disk``
===============  ==========================================

An ``OrbitGroup`` adds ``guide``, ``barycentre``, ``trail_a`` and ``trail_b``
from :data:`PLACEMENT_KINDS`, keyed on its placement's type rather than its own.

**Merging.**  A ``kinds=`` entry merges with the default entry *by artist name*,
so it changes only the artists it names::

    kinds={Star: {"label": None}}                  # drop the label, keep the sphere
    kinds={Star: {"sphere": (SphereArtist, {"glow": 0.9})}}   # restyle the sphere only

``None`` removes an artist; anything else replaces just that one.  A name the
default does not have is added.  ``placement_kinds=`` merges the same way
against :data:`PLACEMENT_KINDS`.

The view is a subject too, but a single object rather than a class, so it has no
entry here; its furniture is added with
``view.add_artist(view, "clock", ClockArtist)``.

To change the look of one subject, use ``view.find(...).set(...)``; for a whole
class, pass ``kinds=`` to :class:`~astronim.render.view.SystemView`; for
everything, edit this table.
"""

from ..bodies import Body, Ring, Star
from ..events import MassTransfer, Supernova
from ..nodes import Leaf
from ..placements import OrbitPlacement
from .artists import (
    AccretionDiskArtist,
    BarycentreArtist,
    LabelArtist,
    OrbitGuideArtist,
    RingArtist,
    ShockwaveArtist,
    SphereArtist,
    StarArtist,
    StreamArtist,
    StreamParticlesArtist,
    TrailArtist,
    roche_path,
    roche_shape,
    roche_widths,
)

__all__ = ["DEFAULT_KINDS", "EVENT_OVERRIDES", "PLACEMENT_KINDS"]


def _trail(index):
    """A trail for one child of an orbit group.

    A trail is a property of the *orbit*, not of the child: it covers the last
    few visual orbits of the group, which only the placement knows.  So the
    factory closes over the child's index and reads the group at build time.

    Parameters
    ----------
    index : int
        ``0`` or ``1`` -- which child of the group to trail.

    Returns
    -------
    callable
        ``(group, placement) -> TrailArtist``.
    """

    def make(group, placement, **style):
        # A default, not a fixed argument: an override that names ``orbits`` must
        # win.
        style.setdefault("orbits", (group, 0.85))
        return TrailArtist(
            group.children()[index],
            name=f"trail_{'ab'[index]}",
            **style,
        )

    return make


def _shockwave(event, **style):
    """The blast from a supernova, timed by the event itself."""
    style.setdefault("z_index", -1)
    return ShockwaveArtist(
        event.star,
        t_boom=event.t,
        duration=0.1 * max(event.t, 1.0),
        **style,
    )


def _stream(event, **style):
    """The ribbon of material flowing from the donor to the accretor."""
    mouth, tip = roche_widths(event.donor, event.accretor)
    # Behind the donor: the path starts at the donor's centre so the ribbon
    # emerges from inside the star, which only works if the star is drawn over
    # it.  Without this the head is a bare stub across the star's face.
    style.setdefault("z_index", -1)
    return StreamArtist(
        event.donor,
        roche_path(event.donor, event.accretor),
        event.rate,
        # The same shape the donor is drawn with, so the union joins the ribbon
        # to the star the viewer sees rather than to its full lobe.
        shape=roche_shape(event.donor, event.accretor),
        mouth=mouth,
        tip=tip,
        **style,
    )


def _particles(event, **style):
    """The dots riding the stream, sized to match the ribbon."""
    mouth, tip = roche_widths(event.donor, event.accretor)
    # Behind the donor for the same reason as the ribbon they ride.
    style.setdefault("z_index", -1)
    return StreamParticlesArtist(
        event.donor,
        roche_path(event.donor, event.accretor),
        event.rate,
        mouth=mouth,
        tip=tip,
        **style,
    )


def _disk(event, **style):
    """The accretion disk the stream settles into."""
    return AccretionDiskArtist(
        event.donor,
        event.accretor,
        event.rate,
        **{"stroke_color": "#ffb347", **style},
    )


def _roche_donor(event, **style):
    """The donor drawn as its Roche lobe, so the stream leaves a real surface."""
    return StarArtist(
        event.donor,
        shape=roche_shape(event.donor, event.accretor),
        **{"glow": 0.4, **style},
    )


#: A body is a disc plus its name.
_BODY = {"sphere": SphereArtist, "label": LabelArtist}

#: The default look of each kind of subject, keyed by type.
#:
#: Each value is ``{artist name: entry}``, where an entry is an ``Artist``
#: subclass, a ``(class, style-dict)`` pair, or a factory ``subject -> Artist``.
#: Lookup walks the subject's MRO, so a ``Planet`` falls back to the ``Body``
#: entry.  Pass ``kinds=`` to :class:`~astronim.render.view.SystemView` to
#: replace an entry for one project.
DEFAULT_KINDS = {
    Leaf: {"label": LabelArtist},
    Body: _BODY,
    Star: {**_BODY, "sphere": (SphereArtist, {"glow": 0.4})},
    Ring: {"ring": (RingArtist, {"glow": 0.5})},
    Supernova: {"shockwave": _shockwave},
    MassTransfer: {"stream": _stream, "particles": _particles, "disk": _disk},
}

#: Body artists an event replaces, keyed by event type.  A mass transfer
#: reshapes its donor into a Roche lobe, which the donor's own type cannot know
#: about: the shape depends on the companion.
EVENT_OVERRIDES = {MassTransfer: {"sphere": _roche_donor}}

#: Extra artists a group gets from the *type of its placement*, keyed by
#: placement class.  A group is a plain ``Group``, so the orbit's artists cannot
#: be keyed on the group's type.  Lookup walks the placement's MRO.
#:
#: These factories take ``(group, placement, **style)``, unlike the
#: ``DEFAULT_KINDS`` ones, which take ``(subject, **style)``.
PLACEMENT_KINDS = {
    OrbitPlacement: {
        "guide": OrbitGuideArtist,
        "barycentre": BarycentreArtist,
        "trail_a": _trail(0),
        "trail_b": _trail(1),
    },
}

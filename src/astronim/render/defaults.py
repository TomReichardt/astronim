"""The default look of each kind of subject.

A subject -- a node or an event -- says *what it is*; this module says
*how it looks*.  The mapping is a plain table keyed by type, so the
render layer never has to know what a ``Body`` or an orbit is:
it looks the subject's class up in :data:`DEFAULT_KINDS` and builds
whatever that entry names.

Each entry maps an artist *name* to a factory.  A factory is one of:

* an :class:`~astronim.render.base.Artist` subclass, built as
  ``cls(subject)``;
* a ``(cls, kwargs)`` pair, built as ``cls(subject, **kwargs)`` -- the
  way to give a default style without subclassing;
* a callable ``subject -> Artist``, for artists that need more than the
  subject itself (a trail needs the group it belongs to, a stream needs
  the event's donor, accretor and rate).

The name is the key an artist is addressed by, so
``view.find(star, "sphere")`` finds the sphere and
``view.find(transfer, "stream")`` finds the stream.

Lookup walks the subject's MRO, so the most specific entry wins: a
``Star`` gets the ``Star`` entry, a ``Planet`` falls back to ``Body``,
and a ``Body`` falls back to ``Leaf``.  A type with no entry gets no
artists -- which is the right default for a bare ``Node`` or ``Event``.

The view is a subject too, but it is a single object rather than a
class, so it has no entry here.  Its furniture (a clock, a backdrop) is
added explicitly with ``view.add_artist(view, "clock", ClockArtist)``,
which keeps this table a pure type -> look mapping.

To change the look of one subject, use ``view.find(...).set(...)``; to
change it for a whole class, pass ``kinds=`` to
:class:`~astronim.render.view.SystemView`; to change it for everything,
edit this table.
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
    StreamArtist,
    StreamParticlesArtist,
    TrailArtist,
)

__all__ = ["DEFAULT_KINDS", "PLACEMENT_KINDS"]


def _trail(index):
    """A trail for one child of an orbit group.

    A trail is a property of the *orbit*, not of the child: it covers the
    last few visual orbits of the group, which only the placement knows.
    So the factory closes over the child's index and reads the group at
    build time.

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
        # ``orbits`` is a default, not a fixed argument: an override that
        # names it (to draw the trail in another frame) must win.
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
    return StreamArtist(event.donor, event.accretor, event.rate, **style)


def _particles(event, **style):
    """The dots riding the stream."""
    return StreamParticlesArtist(event.donor, event.accretor, event.rate, **style)


def _disk(event, **style):
    """The accretion disk the stream settles into."""
    return AccretionDiskArtist(
        event.donor,
        event.accretor,
        event.rate,
        **{"stroke_color": "#ffb347", **style},
    )


#: A body is a disc plus its name.
_BODY = {"sphere": SphereArtist, "label": LabelArtist}

#: The default look of each kind of subject, keyed by type.
DEFAULT_KINDS = {
    Leaf: {"label": LabelArtist},
    Body: _BODY,
    Star: {**_BODY, "sphere": (SphereArtist, {"glow": 0.4})},
    Ring: {"ring": (RingArtist, {"glow": 0.5})},
    Supernova: {"shockwave": _shockwave},
    MassTransfer: {"stream": _stream, "particles": _particles, "disk": _disk},
}

#: Extra artists a group gets from the *type of its placement*, keyed by
#: placement class.  A group is a plain ``Group`` now, so the orbit's
#: artists cannot be keyed on the group's type; they are keyed on what
#: makes it an orbit.  Lookup walks the placement's MRO, so a subclass
#: inherits its parent's artists.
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

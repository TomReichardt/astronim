"""Default artist registrations.

The built-in registrations map the standard node classes to their artists:

* :class:`~astronim.bodies.Body` -> :class:`SphereArtist` +
  :class:`LabelArtist`
* :class:`~astronim.orbit.group.OrbitGroup` -> :class:`OrbitGuideArtist`
  + :class:`BarycentreArtist`
* :class:`~astronim.orbit.group.RingGroup` -> :class:`RingArtist`
* :class:`~astronim.nodes.Leaf` -> :class:`LabelArtist`

``register_defaults`` populates the registry so that ``SystemView`` can
auto-build a sensible set of artists.  Because ``artists_for`` uses the
most specific registered class, a node subclass that registers its own
artists replaces this whole set.
"""

from ..bodies import Body
from ..nodes import Leaf
from ..orbit.group import OrbitGroup, RingGroup
from .artists import BarycentreArtist, LabelArtist, OrbitGuideArtist, RingArtist, SphereArtist
from .registry import register

__all__ = ["register_defaults"]


def _sphere(node, system):
    return SphereArtist(node, glow=0.4)


def _orbit_guide(node, system):
    return [OrbitGuideArtist(node), BarycentreArtist(node)]


def _ring(node, system):
    return RingArtist(node)


def _label(node, system):
    return LabelArtist(node)


def register_defaults():
    """Register the built-in node -> artist mappings.

    Idempotent: registering the same factory twice is harmless (it would
    just build the artist twice), so this simply registers each once.

    ``Body`` gets both the sphere and the label (a body is drawn as a
    disc and named).  ``Leaf`` also gets the label so any future
    non-``Body`` leaf is still named.  Because ``artists_for`` uses the
    most specific registered class, a ``Body`` subclass that registers
    its own artists replaces this whole set.
    """
    register(Body, _sphere, _label)
    register(OrbitGroup, _orbit_guide)
    register(RingGroup, _ring)
    register(Leaf, _label)

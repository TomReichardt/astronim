"""Default artist registrations.

The built-in registrations map the standard node classes to their artists:

* :class:`~astronim.bodies.Star` -> :class:`SphereArtist` (with a glow)
  + :class:`LabelArtist`
* :class:`~astronim.bodies.Planet` / :class:`~astronim.bodies.Moon` ->
  :class:`SphereArtist` (plain) + :class:`LabelArtist`
* :class:`~astronim.bodies.Body` -> :class:`SphereArtist` +
  :class:`LabelArtist`
* :class:`~astronim.orbit.group.OrbitGroup` -> :class:`OrbitGuideArtist`
  + :class:`BarycentreArtist`
* :class:`~astronim.bodies.Ring` -> :class:`RingArtist`
* :class:`~astronim.nodes.Leaf` -> :class:`LabelArtist`

``register_defaults`` populates the registry so that ``SystemView`` can
auto-build a sensible set of artists.  Because ``artists_for`` uses the
most specific registered class, a node subclass that registers its own
artists replaces this whole set.
"""

from ..bodies import Body, Moon, Planet, Ring, Star
from ..nodes import Leaf
from ..orbit.group import OrbitGroup
from .artists import BarycentreArtist, LabelArtist, OrbitGuideArtist, RingArtist, SphereArtist
from .registry import register

__all__ = ["register_defaults"]


def _sphere(node, system):
    return SphereArtist(node)


def _glowing_sphere(node, system):
    return SphereArtist(node, glow=0.4)


def _orbit_guide(node, system):
    return [OrbitGuideArtist(node), BarycentreArtist(node)]


def _ring(node, system):
    return RingArtist(node, glow=0.5)


def _label(node, system):
    return LabelArtist(node)


def register_defaults():
    """Register the built-in node -> artist mappings.

    Idempotent: registering the same factory twice is harmless (it would
    just build the artist twice), so this simply registers each once.

    ``Star`` gets a glowing sphere plus a label; ``Planet`` and ``Moon``
    get a plain sphere plus a label; any other ``Body`` gets a plain
    sphere plus a label.  ``Leaf`` also gets the label so any future
    non-``Body`` leaf is still named.  Because ``artists_for`` uses the
    most specific registered class, a ``Body`` subclass that registers
    its own artists replaces this whole set.
    """
    register(Star, _glowing_sphere, _label)
    register(Planet, _sphere, _label)
    register(Moon, _sphere, _label)
    register(Body, _sphere, _label)
    register(OrbitGroup, _orbit_guide)
    register(Ring, _ring)
    register(Leaf, _label)

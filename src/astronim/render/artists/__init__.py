"""Concrete artists: each draws one aspect of a system.

Artists are manim-dependent; they read an evaluated
:class:`~astronim.systems.base.Frame` and update their mobjects.
"""

from .barycentre import BarycentreArtist
from .clock import ClockArtist
from .label import LabelArtist
from .orbit_guide import OrbitGuideArtist
from .ring import RingArtist
from .sphere import SphereArtist
from .stream import AccretionDiskArtist, StreamArtist, StreamParticlesArtist
from .trail import TrailArtist

__all__ = [
    "SphereArtist",
    "TrailArtist",
    "OrbitGuideArtist",
    "BarycentreArtist",
    "RingArtist",
    "LabelArtist",
    "ClockArtist",
    "StreamArtist",
    "StreamParticlesArtist",
    "AccretionDiskArtist",
]

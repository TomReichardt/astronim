"""Concrete artists: each draws one aspect of a system.

Artists are manim-dependent; they read an evaluated
:class:`~astronim.systems.base.Frame` and update their mobjects.
"""

from .barycentre import BarycentreArtist
from .caption import CaptionArtist
from .clock import ClockArtist
from .disk import DiskArtist
from .label import LabelArtist
from .orbit_guide import OrbitGuideArtist
from .rate import RateArtist
from .ring import RingArtist
from .roche import roche_path, roche_shape, roche_widths
from .shockwave import ShockwaveArtist
from .sphere import SphereArtist
from .star import StarArtist
from .starfield import StarfieldArtist
from .stream import AccretionDiskArtist, StreamArtist, StreamParticlesArtist
from .trail import TrailArtist
from .wavefront import WavefrontArtist

__all__ = [
    "SphereArtist",
    "StarArtist",
    "roche_path",
    "roche_shape",
    "roche_widths",
    "TrailArtist",
    "OrbitGuideArtist",
    "BarycentreArtist",
    "RingArtist",
    "LabelArtist",
    "ClockArtist",
    "StreamArtist",
    "StreamParticlesArtist",
    "AccretionDiskArtist",
    "DiskArtist",
    "ShockwaveArtist",
    "StarfieldArtist",
    "CaptionArtist",
    "RateArtist",
    "WavefrontArtist",
]

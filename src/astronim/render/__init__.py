"""manim rendering layer.

``SystemView`` is a mobject that owns a progress tracker and a list of
*artists*.  Each frame it evaluates the ``System`` once and hands the
resulting ``Frame`` to every artist; artists decide how to draw it.  Add
your own by subclassing :class:`Artist` (or just :class:`SphereArtist`)
and overriding ``update``.

    view = SystemView(system)
    self.add(view)
    play_progress(self, view, run_time=40)

Artists are auto-built from the
:data:`~astronim.render.registry.ARTIST_REGISTRY` by walking the
system's nodes, or overridden per node with a dict, or supplied as a
plain list for full manual control.
"""

from .artists import (
    AccretionDiskArtist,
    BarycentreArtist,
    CaptionArtist,
    ClockArtist,
    LabelArtist,
    OrbitGuideArtist,
    RateArtist,
    RingArtist,
    ShockwaveArtist,
    SphereArtist,
    StarfieldArtist,
    StreamArtist,
    StreamParticlesArtist,
    TrailArtist,
    WavefrontArtist,
)
from .base import Artist, BillboardArtist, sample_path, to_manim_color
from .camera import DEFAULT_FRAME, Camera
from .defaults import register_defaults
from .registry import ARTIST_REGISTRY, artists_for, register
from .trails import trails
from .view import SystemView, play_progress

__all__ = [
    "Artist",
    "BillboardArtist",
    "Camera",
    "DEFAULT_FRAME",
    "SphereArtist",
    "TrailArtist",
    "sample_path",
    "OrbitGuideArtist",
    "BarycentreArtist",
    "RingArtist",
    "LabelArtist",
    "ClockArtist",
    "StreamArtist",
    "StreamParticlesArtist",
    "AccretionDiskArtist",
    "ShockwaveArtist",
    "StarfieldArtist",
    "CaptionArtist",
    "RateArtist",
    "WavefrontArtist",
    "SystemView",
    "play_progress",
    "to_manim_color",
    "register_defaults",
    "register",
    "artists_for",
    "ARTIST_REGISTRY",
    "trails",
]

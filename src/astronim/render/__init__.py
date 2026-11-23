"""manim rendering layer.

``SystemView`` is a mobject that owns a progress tracker and a list of
*artists*.  Each frame it evaluates the ``System`` once and hands the
resulting ``Frame`` to every artist; artists decide how to draw it.  Add
your own by subclassing :class:`Artist` (or just :class:`SphereArtist`)
and overriding ``update``.

    view = SystemView(system)
    self.add(view)
    play_progress(self, view, run_time=40)

Artists are supplied by the nodes themselves, via
:meth:`~astronim.nodes.Node.artists`, or overridden per node with a
dict, or supplied as a plain list for full manual control.  An explicit
:func:`~astronim.render.register` wins over a node's own method, for
node types you do not own.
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
    "register",
    "artists_for",
    "ARTIST_REGISTRY",
    "trails",
]

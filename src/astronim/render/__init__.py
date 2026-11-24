"""manim rendering layer.

Building a visualisation is four steps, each with its own module:

1. **Build the system** -- :class:`~astronim.systems.base.System`, pure
   physics, no manim.
2. **Assemble the artists** -- :func:`~astronim.render.assembly.assemble`
   asks each node how it looks (``Node.artists``).  Trails, guides,
   labels and event visuals all arrive the same way.
3. **Frame it** -- :func:`~astronim.render.framing.fit_zoom` and
   :func:`~astronim.render.framing.anchor_pan` choose the zoom and pan.
4. **Render it** -- :class:`~astronim.render.view.SystemView` owns the
   progress tracker, the camera and the artists, and redraws them each
   frame.

In practice step 4 does 2 and 3 for you::

    view = SystemView(system)
    self.add(view)
    play_progress(self, view, run_time=40)

To draw a node differently, give it a ``style`` dict or subclass it and
override ``artists``.  To draw something the library does not have,
subclass :class:`Artist` and override ``update``.
"""

from .artists import (
    AccretionDiskArtist,
    BarycentreArtist,
    CaptionArtist,
    ClockArtist,
    DiskArtist,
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
from .assembly import assemble
from .base import Artist, BillboardArtist, resolve, sample_path, to_manim_color
from .camera import DEFAULT_FRAME, Camera
from .framing import anchor_pan, fit_zoom, fit_zoom_at
from .view import SystemView, play_progress

__all__ = [
    # The four steps
    "assemble",
    "fit_zoom",
    "fit_zoom_at",
    "anchor_pan",
    "SystemView",
    "play_progress",
    # Building blocks
    "Artist",
    "BillboardArtist",
    "Camera",
    "DEFAULT_FRAME",
    "resolve",
    "sample_path",
    "to_manim_color",
    # Concrete artists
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
    "DiskArtist",
    "ShockwaveArtist",
    "StarfieldArtist",
    "CaptionArtist",
    "RateArtist",
    "WavefrontArtist",
]

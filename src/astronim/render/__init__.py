"""manim rendering layer.

Building a visualisation is three steps, each with its own module:

1. **Build the system** -- :class:`~astronim.systems.base.System`, pure
   physics, no manim.
2. **Assemble the artists** -- :func:`~astronim.render.assembly.assemble`
   asks each node how it looks (``Node.artists``).  Trails, guides,
   labels and event visuals all arrive the same way.
3. **Render it** -- :class:`~astronim.render.view.SystemView` owns the
   progress tracker and the artists, and redraws them each frame.

In practice step 3 does 2 for you::

    view = SystemView(system)
    view.add_to(self)
    play_progress(self, view, run_time=40)

To draw a node differently, give it a ``style`` dict or subclass it and
override ``artists``.  To draw something the library does not have,
subclass :class:`Artist` and override ``update_from_frame``.

A ``SystemView`` is a plain manim ``VGroup``: it draws in the system's
own units and applies one constant scale, ``system.scale``, to convert
them to scene units.  It knows nothing about cameras.  Zooming, panning
and tilting are ordinary manim, done on the scene's camera -- so a
``ThreeDCamera`` scene gets a tilted view for free.

Add a view with ``view.add_to(scene)`` rather than ``scene.add(view)``.
The camera is only known once the view joins a scene, and artists that
set ``billboard`` or ``hud`` need to be registered on it.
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
from .base import Artist, pin_to_frame, resolve, sample_path, to_manim_color
from .view import DEFAULT_FRAME, SystemView, play_progress

__all__ = [
    # The three steps
    "assemble",
    "SystemView",
    "play_progress",
    # Building blocks
    "Artist",
    "DEFAULT_FRAME",
    "resolve",
    "sample_path",
    "to_manim_color",
    "pin_to_frame",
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

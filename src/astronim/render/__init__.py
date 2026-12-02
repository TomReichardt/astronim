"""manim rendering layer.

Building a visualisation is three steps, each with its own module:

1. **Build the system** -- :class:`~astronim.systems.base.System`, pure
   physics, no manim.
2. **Assemble the artists** -- :func:`~astronim.render.assembly.assemble`
   looks each subject's type up in
   :data:`~astronim.render.defaults.DEFAULT_KINDS` and builds the artists
   that entry names.  Trails, guides, labels and event visuals all
   arrive the same way.
3. **Render it** -- :class:`~astronim.render.view.SystemView` owns the
   progress tracker and the artists, and redraws them each frame.

In practice step 3 does 2 for you::

    view = SystemView(system)
    view.add_to(self)
    play_progress(self, view, run_time=40)

To change how something looks, edit the built view.  There is one
selector and four verbs::

    view.find(star, "sphere").set(glow=0.9)   # restyle what is there
    view.find(SphereArtist).set(glow=0.9)     # ... every sphere
    view.add_artist(star, "halo", Halo)       # draw something new
    view.remove_artist(star, "label")         # stop drawing something
    view.replace_artist(star, "sphere", Big)  # swap one for another

To change the look of a whole class before the view is built, pass
``kinds=``.  To draw something the library does not have, subclass
:class:`Artist` and add it with ``view.add_artist``.

A ``SystemView`` is a plain manim ``VGroup``: it draws in the system's
own units and applies one constant unit conversion,
:attr:`~astronim.render.view.SystemView.unit`, to turn them into scene
units.  It knows nothing about cameras.  Zooming, panning and tilting
are ordinary manim, done on the scene's camera -- so a ``ThreeDCamera``
scene gets a tilted view for free.

Add a view with ``view.add_to(scene)`` rather than ``scene.add(view)``.
The camera is only known once the view joins a scene, and artists whose
``space`` is ``"billboard"`` or ``"hud"`` need to be registered on it.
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
from .base import Artist, Wrapped, on_frame, pin_to_frame, resolve, sample_path, to_manim_color
from .defaults import DEFAULT_KINDS
from .view import DEFAULT_FRAME, SystemView, play_progress

__all__ = [
    # The three steps
    "assemble",
    "DEFAULT_KINDS",
    "SystemView",
    "play_progress",
    # Building blocks
    "Artist",
    "Wrapped",
    "on_frame",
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

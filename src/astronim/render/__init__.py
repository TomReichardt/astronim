# Export rule: everything in ``__all__`` is also importable from ``astronim``.
"""manim rendering layer.

Building a visualisation is three steps: build the ``System`` (pure physics),
assemble the artists (:func:`~astronim.render.view.assemble` looks each
subject's type up in :data:`~astronim.render.defaults.DEFAULT_KINDS`), and
render it (:class:`~astronim.render.view.SystemView`).  In practice the third
does the second for you::

    view = SystemView(system)
    view.add_to(self)
    play_progress(self, view, run_time=40)

To change how something looks, edit the built view.  There is one selector and
four verbs::

    view.find(star, "sphere").set(glow=0.9)   # restyle what is there
    view.find(SphereArtist).set(glow=0.9)     # ... every sphere
    view.add_artist(star, "halo", Halo)       # draw something new
    view.remove_artist(star, "label")         # stop drawing something
    view.replace_artist(star, "sphere", Big)  # swap one for another

To change the look of a whole class before the view is built, pass ``kinds=``.
To draw something the library does not have, subclass :class:`Artist` and add it
with ``view.add_artist``.

A ``SystemView`` is a plain manim ``VGroup``: it draws in the system's own units
and applies one constant unit conversion, ``SystemView.unit``.  It knows nothing
about cameras, so zooming, panning and tilting are ordinary manim on the scene's
camera.

Add a view with ``view.add_to(scene)`` rather than ``scene.add(view)``: the
camera is only known once the view joins a scene, and artists whose ``space`` is
``"billboard"`` or ``"hud"`` need to be registered on it.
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
    StarArtist,
    StarfieldArtist,
    StreamArtist,
    StreamParticlesArtist,
    TrailArtist,
    WavefrontArtist,
)
from .artists.trail import sample_path
from .base import Artist, Wrapped, flat3, on_frame, resolve, to_manim_color, vec3
from .defaults import DEFAULT_KINDS
from .view import DEFAULT_FRAME, Selection, SystemView, assemble, pin_to_frame, play_progress

__all__ = [
    # The three steps
    "assemble",
    "DEFAULT_KINDS",
    "SystemView",
    "Selection",
    "play_progress",
    # Building blocks
    "Artist",
    "Wrapped",
    "on_frame",
    "DEFAULT_FRAME",
    "resolve",
    "sample_path",
    "to_manim_color",
    "vec3",
    "flat3",
    "pin_to_frame",
    # Concrete artists
    "SphereArtist",
    "StarArtist",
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

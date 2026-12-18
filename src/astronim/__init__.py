"""Astronim - Animating astrophysical systems with Manim.

Tools for animating binary star evolution: orbits, mass transfer, stellar
evolution, supernovae and compact objects.
"""

# Export rule: ``astronim.__all__`` is the curated set a scene needs; each
# subpackage's ``__all__`` is its complete public surface.

__version__ = "0.1.0"
__author__ = "Tom Reichardt"

# Physics: the tree, the bodies, the orbital model, the events.
from .bodies import Body, Moon, Planet, Ring, Star
from .events import Event, MassTransfer, Supernova
from .nodes import ConcentricGroup, Group, Leaf, Node, OrbitGroup, Switch, orbit_group_from_peri_apo
from .orbit import (
    G_AU_MSUN_YR,
    check_layout,
    check_motion,
    kepler_position,
    lose_mass,
    solve_kepler,
    true_anomaly,
)
from .placements import (
    ConcentricPlacement,
    Free,
    OrbitPlacement,
    Placement,
    PlacementContext,
    TablePlacement,
    Then,
    mass_loss,
)
from .quantities import (
    ColorQuantity,
    Quantity,
    as_quantity,
    parse_color,
)

# Render layer (manim)
from .render import (
    DEFAULT_FRAME,
    DEFAULT_KINDS,
    AccretionDiskArtist,
    Artist,
    BarycentreArtist,
    CaptionArtist,
    ClockArtist,
    LabelArtist,
    OrbitGuideArtist,
    RateArtist,
    RingArtist,
    Selection,
    ShockwaveArtist,
    SphereArtist,
    StarArtist,
    StarfieldArtist,
    StreamArtist,
    StreamParticlesArtist,
    SystemView,
    TrailArtist,
    WavefrontArtist,
    Wrapped,
    assemble,
    flat3,
    on_frame,
    pin_to_frame,
    play_progress,
    to_manim_color,
    vec3,
)
from .roche import roche_curve, roche_lobe
from .scale import Scale, fit_scale, linear_scale, log_scale, system_extent
from .systems import FixedOrbits, Frame, NodeState, RawScale, System, TimeMap
from .table import Table

__all__ = [
    # Bodies and the tree
    "Body",
    "Star",
    "Planet",
    "Moon",
    "Ring",
    "Node",
    "Leaf",
    "Group",
    "Switch",
    "OrbitGroup",
    "orbit_group_from_peri_apo",
    "ConcentricGroup",
    # Quantities
    "Quantity",
    "ColorQuantity",
    "as_quantity",
    "parse_color",
    # Events
    "Event",
    "MassTransfer",
    "Supernova",
    # Placements
    "Placement",
    "PlacementContext",
    "TablePlacement",
    "ConcentricPlacement",
    "OrbitPlacement",
    "Then",
    "Free",
    "mass_loss",
    # Systems
    "System",
    "Frame",
    "NodeState",
    "TimeMap",
    "FixedOrbits",
    "RawScale",
    # Orbital physics
    "solve_kepler",
    "true_anomaly",
    "kepler_position",
    "G_AU_MSUN_YR",
    "lose_mass",
    "check_layout",
    "check_motion",
    # Roche geometry
    "roche_curve",
    "roche_lobe",
    # Tables and scales
    "Table",
    "Scale",
    "log_scale",
    "linear_scale",
    "system_extent",
    "fit_scale",
    # Render layer
    "assemble",
    "DEFAULT_KINDS",
    "SystemView",
    "Selection",
    "play_progress",
    "Artist",
    "Wrapped",
    "on_frame",
    "DEFAULT_FRAME",
    "to_manim_color",
    "vec3",
    "flat3",
    "pin_to_frame",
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
    "ShockwaveArtist",
    "StarfieldArtist",
    "CaptionArtist",
    "RateArtist",
    "WavefrontArtist",
]

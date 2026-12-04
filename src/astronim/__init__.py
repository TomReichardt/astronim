"""Astronim - Animating astrophysical systems with Manim.

This package provides tools to create animations of binary star evolution,
including orbits, mass transfer, stellar evolution, supernovae, and compact objects.
"""

__version__ = "0.1.0"
__author__ = "Tom Reichardt"

# Physics: the tree, the bodies, the orbital model, the events.
from .bodies import Body, Moon, Planet, Ring, Star
from .events import Event, MassTransfer, Supernova
from .nodes import ConcentricGroup, Group, Leaf, Node, OrbitGroup, Switch, orbit_group_from_peri_apo
from .orbit import (
    G_AU_MSUN_YR,
    FixedOrbits,
    FixedPeriod,
    RawScale,
)
from .orbit import (
    solve_kepler as orbit_solve_kepler,
)
from .orbit import (
    true_anomaly as orbit_true_anomaly,
)
from .placements import (
    ConcentricPlacement,
    OrbitPlacement,
    Placement,
    PlacementContext,
    TablePlacement,
    mass_loss,
    orbit_of,
)
from .quantities import (
    ColorQuantity,
    Quantity,
    as_color_quantity,
    as_quantity,
    blackbody_hex,
    blackbody_rgb,
    parse_color,
)

# Render layer (manim)
from .render import (
    Artist,
    BarycentreArtist,
    ClockArtist,
    LabelArtist,
    OrbitGuideArtist,
    SphereArtist,
    SystemView,
    TrailArtist,
    play_progress,
    sample_path,
    to_manim_color,
)
from .scale import Scale, linear_scale, log_scale
from .systems import Frame, System, TimeMap
from .table import Table

__all__ = [
    # Robust function-based model
    "Body",
    "Star",
    "Planet",
    "Moon",
    "Ring",
    "Quantity",
    "ColorQuantity",
    "as_quantity",
    "as_color_quantity",
    "parse_color",
    "blackbody_rgb",
    "Group",
    "TablePlacement",
    "Event",
    "MassTransfer",
    "Supernova",
    "OrbitGroup",
    "orbit_group_from_peri_apo",
    "ConcentricGroup",
    "Switch",
    "Node",
    "Leaf",
    "Placement",
    "PlacementContext",
    "OrbitPlacement",
    "orbit_of",
    "mass_loss",
    "ConcentricPlacement",
    "TimeMap",
    "FixedOrbits",
    "FixedPeriod",
    "RawScale",
    "System",
    "Frame",
    "G_AU_MSUN_YR",
    "orbit_solve_kepler",
    "orbit_true_anomaly",
    "Table",
    "Scale",
    "log_scale",
    "linear_scale",
    # Render layer
    "Artist",
    "SphereArtist",
    "TrailArtist",
    "sample_path",
    "OrbitGuideArtist",
    "BarycentreArtist",
    "LabelArtist",
    "ClockArtist",
    "SystemView",
    "play_progress",
    "to_manim_color",
    "blackbody_hex",
]

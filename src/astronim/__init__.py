"""Astronim - Animating astrophysical systems with Manim.

This package provides tools to create animations of binary star evolution,
including orbits, mass transfer, stellar evolution, supernovae, and compact objects.
"""

__version__ = "0.1.0"
__author__ = "Tom Reichardt"

# Robust function-based model
from .bodies import Body, Moon, Planet, Ring, Star
from .events import Event, MassTransfer, Supernova
from .nodes import Leaf
from .orbit import (
    G_AU_MSUN_YR,
    ConcentricGroup,
    ConcentricPlacement,
    FixedOrbits,
    FixedPeriod,
    Group,
    Node,
    OrbitGroup,
    OrbitMechanics,
    OrbitPlacement,
    Placement,
    RawScale,
    Switch,
    TimeMap,
)
from .orbit import (
    solve_kepler as orbit_solve_kepler,
)
from .orbit import (
    true_anomaly as orbit_true_anomaly,
)
from .placements import TablePlacement
from .quantities import (
    ColorQuantity,
    Quantity,
    as_color_quantity,
    as_quantity,
    blackbody_rgb,
    parse_color,
)

# Render layer (manim)
from .render import (
    Artist,
    BarycentreArtist,
    BillboardArtist,
    Camera,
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
from .systems import Frame, Mechanics, System
from .table import Table

# Utilities
from .utils import temperature_to_color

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
    "ConcentricGroup",
    "Switch",
    "Node",
    "Leaf",
    "Placement",
    "OrbitPlacement",
    "ConcentricPlacement",
    "TimeMap",
    "FixedOrbits",
    "FixedPeriod",
    "RawScale",
    "System",
    "Mechanics",
    "OrbitMechanics",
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
    "BillboardArtist",
    "Camera",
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
    # Utilities
    "temperature_to_color",
]

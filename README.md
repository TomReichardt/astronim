# Astronim

A Python package for creating beautiful animations of astrophysical systems (binary stars, planets, compact objects) with Manim.

## Features

- 🌟 **Binary star orbits** - Visualize two stars orbiting their common center of mass
- 🔄 **Orbital evolution** - Show changing separation and eccentricity over time
- 💫 **Mass transfer** - Animate Roche lobe overflow and accretion streams
- ⭐ **Stellar evolution** - Track changes in radius, temperature, and luminosity
- 💥 **Supernovae** - Dramatic core-collapse events
- 🕳️ **Compact objects** - White dwarfs, neutron stars, and black holes
- 🌊 **Gravitational waves** - Visualize spacetime ripples

## Installation

This project uses [uv](https://github.com/astral-sh/uv) for package management:

```bash
# Install dependencies
uv sync
```

## Quick Start

### 1. Run an example animation

```bash
# Basic binary orbit
uv run python examples/basic_binary.py --disable_caching

# Triple star system
uv run python examples/triple_star.py --disable_caching

# Evolving star with a planetary system
uv run python examples/evolving_planets.py --disable_caching
```

Rendered videos are saved to `media/videos/<quality>/<scene_name>.mp4`

### 2. Create your own animation

The package is built around a small set of composable primitives:

- **`Body`** - a star, planet, or compact object with time-dependent
  properties (mass, radius, colour) as `Quantity` timelines. `Star`,
  `Planet` and `Moon` are subclasses that get different default looks
  (e.g. stars glow).
- **`Group`** - a generic internal tree node: children plus a
  *placement* strategy that decides how they are positioned and moved
  relative to the group. Groups nest to any depth.
- **`OrbitGroup`** - a `Group` whose two children orbit their common
  centre of mass with genuine Kepler motion. Build a planet around a
  star, that star in a binary, and a wide third star around the pair.
- **`Ring`** - a single concentric ring band around a body (a leaf
  node drawn as a filled annulus).
- **`ConcentricGroup`** - a `Group` that places a central body and its
  `Ring`s at the same centre (e.g. planetary rings; multiple rings
  show gaps).
- **`System`** - the base class for any animated system: a root node,
  a `TimeMap` (how screen time maps to simulation time), a `speed`
  policy (how fast objects move relative to the animation time), and
  automatic scaling of separations and radii to scene units. It holds a
  dict of `Mechanics` (keyed by placement type) that provide the
  physics.
- **`Mechanics`** - pluggable physics attached to a `System`. `System`
  auto-detects which mechanics it needs from the placement types in the
  tree (via the `PLACEMENT_MECHANICS` registry), or you can supply them
  explicitly.
- **`OrbitMechanics`** - the Kepler mechanics: evaluates the whole
  tree with genuine orbital mechanics. This is what you use for binary
  stars, planets, and compact objects. Its speed is set through the
  `System`'s `speed` argument.
- **`SystemView`** + artists - the render layer that draws the system.

```python
from astronim import (
    Body, ColorQuantity, OrbitGroup, System, TimeMap, FixedOrbits,
)
from astronim.render import (
    SystemView, play_progress,
)
from manim import Scene, config


def build_system():
    star = Body("star", 1.0, radius=1.0, color=ColorQuantity.blackbody(5778))
    planet = Body("planet", 1e-3, radius=0.1, color="#4aa3ff")
    star_planet = OrbitGroup(star, planet, sep=5.0, name="star+planet")
    return System(
        star_planet, TimeMap.linear(0, 1e9),
        speed=FixedOrbits("star+planet", 6, gamma=1.0),
    )


class MyScene(Scene):
    def construct(self):
        self.camera.background_color = "#0b0d12"
        system = build_system()
        view = SystemView(system)
        self.add(view)
        play_progress(self, view, to=1.0, run_time=20.0)


if __name__ == "__main__":
    config.output_file = "my_scene.mp4"
    MyScene().render()
```

Then run it:

```bash
uv run python my_script.py --disable_caching
```

## Fitting the system to the frame

By default a `System` auto-scales itself so the whole system fits the
frame.  You can make this explicit and re-fit at any time with
`System.fit()`:

```python
system.fit(frame=(14.222, 8.0), margin=0.9)   # fit to the manim frame
```

`frame` is the `(width, height)` of the view in scene units and
`margin` is the fraction of the frame half-height the largest orbit may
occupy.  This is the same logic `System.__init__` uses when no
`sep_map` / `radius_map` are supplied, exposed so you can re-fit after
changing the system or to a different frame.

## Viewing angle (camera)

`SystemView` accepts a `Camera` that projects the 3D scene positions
onto the 2D screen plane, so you can view the system from any angle:

```python
from astronim.render import Camera, SystemView

view = SystemView(system, camera=Camera(direction=(0.0, 1.0, 0.0)))
```

The default camera looks down the `-z` axis (the standard top-down
view).  `BillboardArtist` is a base class for artists whose mobjects
always face the camera, so flat shapes stay readable from any angle.

## Project Structure

```
astronim/
├── src/astronim/
│   ├── __init__.py          # Package exports
│   ├── bodies/              # Body, Star, Planet, Moon, Ring (leaf nodes)
│   ├── quantities/          # Quantity, ColorQuantity (scipy interpolation)
│   ├── orbit/               # Building blocks: Group, Switch, TimeMap, speed
│   │   ├── group.py         #   Node, Group, OrbitGroup, ConcentricGroup, Switch
│   │   ├── timemap.py       #   TimeMap (screen time -> sim time)
│   │   ├── speed.py         #   FixedOrbits, FixedPeriod, RawScale
│   │   ├── kepler.py        #   solve_kepler, true_anomaly
│   │   ├── scaling.py       #   auto_scale (default sep/radius maps)
│   │   └── diagnostics.py   #   check_layout, check_motion, tree_str
│   ├── systems/             # System + pluggable mechanics
│   │   ├── base.py          #   System, Frame (shared foundation)
│   │   ├── mechanics.py     #   Mechanics base + PLACEMENT_MECHANICS registry
│   │   └── orbit.py         #   OrbitMechanics (Kepler evaluation)
│   ├── table.py             # Table (CSV/dict -> Quantity timelines)
│   ├── scale.py             # Scale, log_scale, linear_scale
│   ├── render/              # manim rendering layer
│   │   ├── base.py          #   Artist base, to_manim_color, sample_path
│   │   ├── registry.py      #   ARTIST_REGISTRY (node class -> artists)
│   │   ├── defaults.py      #   register_defaults (built-in registrations)
│   │   ├── trails.py        #   trails() builder
│   │   ├── view.py          #   SystemView, play_progress
│   │   └── artists/         #   Sphere, Trail, OrbitGuide, Barycentre,
│   │                         #   Ring, Label, Clock artists
│   └── utils/               # Utility functions
├── examples/                 # Example animation scripts
├── tests/                   # Unit tests
└── pyproject.toml           # Project configuration
```

## How the pieces fit together

The package is organised as a **data pipeline**: you *build* a system,
*evaluate* it, and *render* it.  Each stage is a separate layer, so you
can use the earlier stages without manim.

```
  build                        evaluate                    render
  ─────                        ────────                    ──────
  Quantity / ColorQuantity     System.evaluate(s)          SystemView
  (time-varying values)        -> Frame (positions,         + artists
       │                            radii, props)              │
       ▼                                                      ▼
  Body (leaf)  ──►  Group / Switch  ──►  System  ──►  play_progress
  (mass, radius,     (tree: OrbitGroup,  (ties tree to   (drives the
   colour, ...)       ConcentricGroup,    TimeMap +       animation)
                       Ring, ...)          Mechanics)
```

- **`quantities`** — the foundation.  `Quantity` is a scalar function of
  time; `ColorQuantity` returns RGB.  Everything that varies (mass,
  radius, separation, colour) is a `Quantity`.
- **`bodies`** — `Body` is a leaf: a named bag of `Quantity` properties
  (mass, radius, colour, ...).  `Star`, `Planet` and `Moon` are
  subclasses that get different default looks; `Ring` is a leaf node
  representing a single ring band.
- **`orbit`** — the tree and its evaluation.  `Group` is a generic
  internal node with a *placement* strategy; `OrbitGroup` (two sub-trees
  orbiting their barycentre) and `ConcentricGroup` (a central body and
  its `Ring`s at the same centre) are concrete placements.  `Switch`
  (different sub-trees in different eras) composes to any depth.
  `TimeMap` maps animation progress to simulation time; `speed`
  policies fix the visual orbital rate.  `scaling` and `diagnostics`
  are helpers: auto-scaling chooses default sep/radius maps, and
  diagnostics check layout/motion before rendering.
- **`systems`** — `System` is the generic base: it owns the tree, the
  `TimeMap`, the scaling maps, and a dict of `Mechanics` (keyed by
  placement type) that provide the physics.  `OrbitMechanics` is the
  Kepler mechanics (phase accumulation, osculating elements, orbit
  queries).  `System` auto-detects which mechanics it needs from the
  placement types in the tree, or you can supply them explicitly.
- **`table`** — loads tabular simulation output (dict or CSV) into
  `Quantity` objects.
- **`scale`** — reusable physical->scene unit maps (`log_scale`,
  `linear_scale`).
- **`render`** — the manim layer.  `SystemView` owns a progress tracker
  and a list of *artists*; each frame it evaluates the `System`
  once and hands the `Frame` to every artist to draw.

### Choosing artists

`SystemView` builds its artists in one of three ways:

* **Auto-build (default)** — pass no `artists` argument.  `SystemView`
  walks the system's nodes and looks up artist factories in the
  :data:`~astronim.render.registry.ARTIST_REGISTRY`, keyed by node
  class.  The built-in registrations draw a `Body` as a sphere (plus a
  label), an `OrbitGroup` with an orbit guide and barycentre marker, and
  a `Ring` as a ring.  Trails are added by default (pass
  `trails=False` to disable, or a dict of keyword arguments to
  :func:`~astronim.render.trails.trails` to configure them).
* **Per-node override** — pass a dict `{node: [artist, ...]}`.  Those
  nodes use the given artists; the rest are auto-built.
* **Full manual control** — pass a plain list of `Artist` objects.

Add extra artists (e.g. a clock) with ``view.add_artist(artist)``.

To draw a custom node type, subclass a node (e.g. `Body`) and register
artist factories for it:

```python
from astronim.render import register, Artist

class Star(Body):
    pass

class StarArtist(Artist):
    def __init__(self, node, system):
        super().__init__()
        self.node = node
        # ... build your mobject ...

register(Star, lambda node, system: StarArtist(node, system))
```

Registering for a subclass **replaces** the inherited artists (a `Star`
gets `StarArtist` instead of the default sphere).  Trails are built
separately via :func:`~astronim.render.trails.trails`, since they span
multiple nodes and are configurable.

The key idea: **`System` is the only thing that knows about time and
space.**  It owns the `TimeMap`, the sep/radius maps, and the
`Mechanics` (which own the speed policy and phase accumulation).
Everything else (bodies, groups, quantities) is pure data with no
notion of animation progress.  To query the tree by node type, use
``system.nodes_of(Body)`` (or any node class) rather than a growing
set of type-specific attributes.

## Example Scripts

| Script | Demonstrates |
|--------|--------------|
| `basic_binary.py` | Basic stable binary orbit (q = 0.5) |
| `triple_star.py` | Hierarchical triple (inner binary + eccentric outer star) |
| `evolving_planets.py` | Evolving star with a planetary system |
| `inspiralling_binary.py` | Binary spiralling together as the orbit decays |

## Development

### Running tests

```bash
uv run pytest
```

## License

MIT License - see LICENSE file for details.

## Author

Tom Reichardt <treichardt@swin.edu.au>

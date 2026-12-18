# Astronim

A Python package for creating beautiful animations of astrophysical systems (binary stars, planets, compact objects) with Manim.

## Features

- 🌟 **Binary star orbits** - Visualize two stars orbiting their common center of mass
- 🔄 **Orbital evolution** - Show changing separation and eccentricity over time
- 💫 **Mass transfer** - Animate Roche lobe overflow and accretion streams
- ⏱️ **Events** - Gate any property to an episode with `Quantity.window`, drive cumulative change with `Quantity.ramp`, and derive rates with `Quantity.rate`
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
  a `TimeMap` (how screen time maps to simulation time), and a `speed`
  policy (how fast objects move relative to the animation time).  It is
  purely physical: positions and radii come back in your own units, and
  the render layer does the screen conversion.
- **`Placement`** - the physics of a group, owned by the group itself.
  A placement positions its group's children at each progress value, and
  may precompute anything that needs the whole animation (an orbit's
  accumulated phase, say) in `prepare()`.  There is no registry and no
  second object: to add a phenomenon you write one `Placement`.
- **`OrbitPlacement`** - the Kepler placement: positions a two-body
  group with genuine orbital mechanics. This is what you use for binary
  stars, planets, and compact objects. Its speed is set through the
  `System`'s `speed` argument.
- **`SystemView`** + artists - the render layer that draws the system.

Building a visualisation is three steps, each with its own module:

1. **Build the system** — `System`, pure physics, no manim.
2. **Assemble the artists** — `assemble()` looks each node up in a
   registry of node class -> artists.
3. **Render it** — `SystemView` draws it.

`SystemView` does steps 2 for you, so the common case is one line.

```python
from astronim import (
    Body, ColorQuantity, OrbitGroup, System, TimeMap, FixedOrbits,
)
from astronim.render import SystemView, play_progress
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
        view = SystemView(build_system())
        view.add_to(self)
        play_progress(self, view, to=1.0, run_time=20.0)


if __name__ == "__main__":
    config.output_file = "my_scene.mp4"
    MyScene().render()
```

Then run it:

```bash
uv run python my_script.py --disable_caching
```

## Scaling: physical units to the screen

A `System` is **purely physical**.  `System.evaluate()` returns
positions and radii in your own units (AU, solar radii, ...) and carries
no screen geometry at all.  Turning them into scene units is a single
constant, `SystemView.unit`, fitted once from the system's whole extent.

### One unit for everything

All lengths in a system (orbit separations and body radii) are assumed
to be in the **same physical units**.  The conversion to scene units is
then a single linear factor, owned by the view:

```python
view.unit             # scene units per physical unit, e.g. 0.36
```

Because separations and radii share that one factor, drawn sizes are
physically comparable — a body whose physical radius exceeds an orbit's
separation visibly reaches past it (e.g. a star engulfing a planet).

The unit lives on the view rather than the system for two reasons: two
views of one system may want different zooms, and `scale` is already a
method on manim's `Mobject`.

### Choosing the unit

`SystemView` fits the system itself.  You can override it, or measure it
with different knobs:

```python
from astronim.render import SystemView
from astronim.scale import fit_scale

# Automatic (the default): fitted to the system's whole life.
view = SystemView(system)

# Automatic, with bodies drawn 3x their true size.
view = SystemView(system, unit=fit_scale(system, body_scale=3.0))

# Fully explicit: no auto-fit, this unit is used as-is.
view = SystemView(system, unit=0.06)
```

| knob | meaning | automatic default |
| --- | --- | --- |
| `unit` | scene units per physical unit | fitted to the system's extent |
| `body_scale` | radius exaggeration factor | `1.0` (faithful) |
| `margin` | fraction of the frame half-height to fill | `0.9` |

The unit is always **linear**.  Log compression is not a rendering
concern — it changes which orbit is drawn — so it lives on the geometry
instead (see below).

`body_scale` multiplies a body's physical radius *before* the scale, so
it changes how large bodies look relative to the orbits without touching
the orbits themselves.  `body_scale=1.0` (the default) is physically
faithful.  Individual artists can still tweak their own size with
`radius_scale` (e.g. `SphereArtist(planet, radius_scale=1.5)`).

### Log-compressed orbits

When a system spans orders of magnitude, a linear map squeezes the inner
orbits into the star.  Passing `log=True` to `System` compresses the
semi-major axis logarithmically:

```python
system = System(root, time_map, log=True)
view = SystemView(system)          # the view stays linear
```

The compression is applied to the semi-major axis *before* the Kepler
solve, so the result is a genuine ellipse — just a different one.  That
is why it belongs to the geometry rather than the renderer: applying a
log warp to finished positions would turn a circular orbit into a
wobbling, non-closed curve.  The map is exposed as `system.log_map`, and
the view uses it for body radii too, so drawn sizes stay comparable (a
body that engulfs an orbit visibly does so).

### Re-fitting to a different frame

`frame` is the `(width, height)` of the frame in scene units and
`margin` is the fraction of the frame half-height the largest extent may
occupy.  Re-measure at any time with `fit_scale()` and assign it to the
view's `unit`:

```python
from astronim.scale import fit_scale

view.unit = fit_scale(system, frame=(14.222, 8.0), margin=0.9)
view.unit = fit_scale(system, margin=0.5)   # leave a wide border
```

The next `refresh()` picks it up, so the zoom can change part-way
through a scene without touching the physics.  This is useful after
changing the system, or when a 3D camera changes how much of the scene
is visible.

### Zooming and panning

Zooming and panning are **not** astronim's business.  A `SystemView` is
a plain manim `VGroup`, so you do them the ordinary manim way — on the
scene's camera, or with a mobject transform:

```python
# Pan: an ordinary mobject transform.
view.add_updater(lambda m: m.move_to(-barycentre(m.progress.get_value())))

# Zoom: the camera's job.
self.camera.frame.set_width(8.0)          # MovingCameraScene
```

A system that shrinks or grows dramatically (an inspiralling binary, an
expanding envelope) keeps its *physical* size on screen, because the
unit is fitted once over the system's whole life.  If you want it to
hold a constant *screen* size instead, that is a camera zoom, and you
animate it like any other camera move.

### Why the unit is on the view

The unit is a unit conversion — "how many scene units is one AU" — but
it is a *rendering* decision, so it belongs to the view.  That keeps
`System` purely physical: it has no dependency on manim's frame size at
all, and can be inspected and tested in its own units.  It also means
two views of one system can use different zooms, and that the name
`scale` stays free for manim's own `Mobject.scale` method.

Fitting once, from the system's whole extent, makes the unit a constant:
it never overflows the frame, and it never changes under the artists'
feet.  Assigning a new `view.unit` re-fits the next frame, so a scene
can change the zoom part-way through without touching the physics.

### Who moves when the masses change

An `OrbitGroup` divides the separation between its two children by
**live mass**, so the group's barycentre stays at the placement centre
and the bodies move as the masses change.

That is deliberate, and it is what keeps nested systems well behaved: a
group's centre is always its own barycentre, whatever its children are
doing.  A group nested inside another group therefore contributes a
well-defined centre to its parent, and the parent's own barycentre is
unaffected by what happens inside it.

The consequence is that a mass change moves the *bodies*, not the
centre.  When a star collapses and lightens, its companion slides inward
to keep the barycentre fixed.  If the mass change is a true step, that
slide is a teleport — so give the mass a short continuous ramp instead.
Over a window that is small compared with the animation the slide reads
as a jump anyway, and nothing teleports.

```python
# Fast but continuous: the bodies slide, the barycentre holds still.
mass = Quantity.interp(
    [0.0, T_MS_END, T_SHED, T_BOOM],
    [15.0, 14.5, 12.0, 1.4],
    kind="pchip",
)
```

The orbit's shape is not recomputed from the new masses — the
eccentricity and semi-major axis are whatever you declared them to be.
That is not what a real supernova does, but astronim is an animation
library rather than a simulation code, and holding the orbit fixed keeps
the result legible.

### Anchoring the view to the barycentre

If you *do* want the barycentre centred — for a system whose centre
drifts, or one placed off-origin — pan the view with an updater.  It is
an ordinary mobject transform, so nothing in `SystemView` needs to know
about it:

```python
pan = barycentre_pan(system, ease=0.04)   # s -> (2,) scene units
view.add_updater(lambda m: m.move_to([-pan(m.progress.get_value())[0],
                                      -pan(m.progress.get_value())[1], 0.0]))
```

The pan is eased rather than snapped, so when the barycentre moves the
view glides across instead of cutting.  The bodies keep their true
positions throughout — only the view moves.

The easing is applied to the *masses*, not to the view position.  The
barycentre is a mass-weighted mean, so smoothing the mass history
smooths the barycentre itself, and the view can then track it exactly.
Smoothing the view position directly would leave it permanently lagging
a barycentre that keeps orbiting, and never settling on it.

`examples/core_collapse_table.py` has a worked `_barycentre_pan` helper.

### Driving a group from a table

If your positions come from an external N-body code or a
stellar-evolution history file, you do not need a new node type: a
`Placement` is just a strategy for positioning a group's children, so
reading the offsets out of a table is enough.

```python
import numpy as np

from astronim import Group, Table

history = np.genfromtxt("history.csv", names=True, delimiter=",")
tab = Table.from_dict({name: history[name] for name in history.dtype.names}, time="star_age")
binary = Group.from_table(
    tab,
    {"star": ("star_x", "star_y"), "planet": ("planet_x", "planet_y")},
)
```

`TablePlacement` (in `astronim.placements`) is the underlying placement,
and it is exported from the package root.  The offsets are *added* to the
group's own position, so a table-driven group can still be nested inside
an orbiting one.

Because the positions are tabulated independently of the masses, a mass
can drop in a single row without moving anything — which is exactly what
a core-collapse history needs.  `examples/core_collapse_table.py` is the
worked example.

The one exception is `log`, which genuinely is geometry: it changes the
semi-major axis the Kepler solve sees, so it cannot be applied after the
fact.  It is therefore a `System` constructor argument, set once, rather
than a per-frame rendering choice.

## Viewing angle

astronim does not have its own camera, and `SystemView` knows nothing
about cameras.  Artists place their mobjects in 3D, so the scene's own
camera projects them — a `ThreeDCamera` gives you a tilted view for
free:

```python
from manim import DEGREES, Scene, ThreeDCamera
from astronim.render import SystemView

class Tilted(Scene):
    def __init__(self, **kwargs):
        super().__init__(camera_class=ThreeDCamera, **kwargs)
        self.camera.phi_tracker.set_value(60 * DEGREES)
        self.camera.theta_tracker.set_value(-45 * DEGREES)
        self.camera.focal_distance = 1e9   # orthographic

    def construct(self):
        view = SystemView(system)
        view.add_to(self)
```

> **Gotcha:** setting `self.camera.phi = ...` after construction does
> nothing — `get_phi()` reads `phi_tracker`.  Use
> `phi_tracker.set_value(...)` and then `reset_rotation_matrix()`.

Because the projection is manim's own, a flat shape like a ring or a
disc foreshortens correctly with no help from astronim: a ring really
does lie in the system's equatorial plane, so a tilted camera draws it
as an ellipse.

A body, though, is a sphere, and a sphere must stay circular from every
angle.  Artists therefore declare how they want to be treated, and
`view.add_to(scene)` tells the camera:

| `space` | Meaning | Artists |
| --- | --- | --- |
| `"billboard"` | Always face the viewer | `SphereArtist`, `BarycentreArtist`, `LabelArtist`, `RateArtist` |
| `"hud"` | Pinned to the screen, never moves | `ClockArtist`, `CaptionArtist`, `StarfieldArtist` |
| `"world"` (default) | Ordinary geometry | everything else |

`Artist.billboard` and `Artist.hud` are read-only properties derived from
`space`, so a subclass sets one class attribute and the view does the
rest.

This is why the view is added with `view.add_to(self)` rather than
`self.add(view)`: the camera is only known once the view joins a scene,
and billboarding is a camera setting.  On a plain 2D `Scene` there is
nothing to register — the 2D camera ignores `z`, so the call is a no-op
and the output is pixel-identical.

### Keeping a HUD in sync

manim's `add_fixed_in_frame_mobjects` registers the submobjects that
exist *at the moment you call it*.  A `Text` rebuilt with `become` gets
brand new glyphs, and those are not in the registry — so they are
projected like ordinary geometry and drift while the rest of the text
stays put.  A clock going from `t = 9` to `t = 10` is the classic case.

`add_to` therefore uses `pin_to_frame`, which installs an updater that
re-registers whenever the family changes:

```python
from astronim.render import pin_to_frame

pin_to_frame(scene.camera, label)                  # stay put on screen
pin_to_frame(scene.camera, label, billboard=True)  # face the viewer
```

Use it directly if you add your own HUD mobject outside a `SystemView`.
It is a no-op on a plain 2D camera.

The default 2D camera ignores `z` entirely, so a scene that does not ask
for a `ThreeDCamera` gets exactly the top-down view astronim has always
drawn.

## Project Structure

```
astronim/
├── src/astronim/
│   ├── __init__.py          # Package exports
│   ├── constants.py         # G_AU_MSUN_YR (shared physical constants)
│   ├── nodes/               # The tree: what a node *is*
│   │   ├── base.py          #   Node, Leaf
│   │   ├── group.py         #   Group (children + a placement)
│   │   ├── switch.py        #   Switch (different sub-trees per era)
│   │   ├── orbit.py         #   OrbitGroup (two sub-trees, Kepler)
│   │   └── concentric.py    #   ConcentricGroup (body + rings)
│   ├── placements/          # The strategies: how children *move*
│   │   ├── base.py          #   Placement, PlacementContext, Then
│   │   ├── table.py         #   TablePlacement (drive a group from a table)
│   │   ├── orbit.py         #   OrbitPlacement (Kepler motion, drawn_orbit)
│   │   ├── free.py          #   Free (straight-line drift after a release)
│   │   └── concentric.py    #   ConcentricPlacement (all at one centre)
│   ├── bodies/              # Body, Star, Planet, Moon, Ring (leaf nodes)
│   ├── quantities/          # Quantity, ColorQuantity (scipy interpolation)
│   ├── systems/             # THE GENERIC FRAMEWORK (no phenomenon here)
│   │   ├── base.py          #   System (the tree + its time mapping)
│   │   ├── frame.py         #   Frame, NodeState (what artists read)
│   │   ├── timemap.py       #   TimeMap (screen time -> sim time)
│   │   ├── speed.py         #   FixedOrbits, RawScale (how many orbits to fit)
│   │   └── diagnostics.py   #   tree_str (generic hierarchy outline)
│   ├── orbit/               # Orbital PHYSICS only (no nodes, no placements)
│   │   ├── kepler.py        #   solve_kepler, true_anomaly, kepler_position
│   │   ├── massloss.py      #   lose_mass (element update after a mass step)
│   │   └── diagnostics.py   #   check_layout, check_motion
│   ├── events/              # Process events
│   │   ├── base.py          #   Event (interval, progress curve)
│   │   ├── transfer.py      #   MassTransfer (Roche-lobe overflow)
│   │   └── supernova.py     #   Supernova (instantaneous mass loss)
│   ├── table.py             # Table (CSV/dict -> Quantity timelines)
│   ├── scale.py             # Scale, log_scale, linear_scale, fit_scale
│   ├── render/              # manim rendering layer
│   │   ├── defaults.py      #   DEFAULT_KINDS: node class -> its artists
│   │   ├── view.py          #   SystemView, assemble, play_progress
│   │   ├── base.py          #   Artist base, to_manim_color
│   │   └── artists/         #   Sphere, Trail, OrbitGuide, Barycentre,
│   │                         #   Ring, Label, Clock, Stream, Hotspot artists
├── examples/                 # Example animation scripts
├── tests/                   # Unit tests
└── pyproject.toml           # Project configuration
```

The three-way split is deliberate, and each edge points one way:

* `nodes/` says what a node **is** — a name, a mass, children.  It does
  not know how its children move.
* `placements/` says how children **move**.  It never imports `nodes/`:
  it only calls `group.children()`, which is duck-typed.  That one-way edge
  is what removed the old `nodes` ↔ `placements` import cycle.
* `systems/` is the *generic* framework (trees, time mapping, the
  evaluation loop).  It knows nothing about orbits, but it does own the
  speed policy: how many orbits to fit into an animation is a property of
  the animation, not of the orbital physics.
* `orbit/` is orbital **physics** only — Kepler geometry, mass loss.  It
  has no nodes and no placements, so anything can import it without
  dragging the tree along.

Adding another phenomenon means adding a placement (and, if the tree
shape is new, a group) — see
[Adding a new phenomenon](#adding-a-new-phenomenon).

## Adding a new phenomenon

The framework is built so that a new kind of physics — mass transfer, a
gravitational-wave event, an asteroid belt — is a *new package*, not an
edit to `System`.  You need two small pieces, and only the first is
required.

1. **A `Placement`** — how a group's children are arranged.  It gets a
   context holding the group's barycentre and returns a centre for each
   child.  It owns its own physics, so there is no second class to write
   and no registry to update:

   ```python
   from astronim.placements import Placement

   class StreamPlacement(Placement):
       def layout(self, group, ctx):
           return {
               child: ctx.c + offset
               for child, offset in zip(group.children(), self.offsets(ctx.s))
           }

       def offsets(self, s):
           ...
   ```

   Returning the centres rather than writing them means two placements can
   be combined: one can call another's `layout` and blend the results.
   `Placement.then(t, other)` is the built-in case — the first placement
   until simulation time `t`, the second afterwards — and `Free` is the
   straight-line drift a released group falls into:

   ```python
   binary.placement = orbit.then(boom.t, Free())
   ```

   `Then` measures the state at the handover and passes it to `Free`
   through the optional `begin(s0, state)` hook, so `Free` needs to know
   nothing about the orbit.  A placement's `window` is the interval it is
   in force; the orbit's phase stops accumulating outside it and its
   artists stop drawing.

   If the motion depends on an integral over the whole animation (an
   orbit's accumulated phase, say), override `prepare(system, group)` to
   precompute it once.  The base implementation just records the system
   and group.

2. **An `Artist`** — how it is drawn (only if the built-in artists do not
   fit).  An artist holds the node it draws as an ordinary attribute, so
   it can read that node's properties each frame:

   ```python
   from astronim.render import Artist

   class BeltArtist(Artist):
       def __init__(self, group, **kwargs):
           super().__init__(name="belt", **kwargs)
           self.group = group

       def update_from_frame(self, frame): ...
   ```

Then say which artists draw it, and the generic machinery picks it up:

```python
from astronim.render import SystemView

view = SystemView(system, kinds={StreamGroup: {"belt": BeltArtist}})
```

`kinds` is a registry of node class -> `{name: artist factory}`, merged
over `DEFAULT_KINDS`.  A subclass inherits the nearest entry, so a new
node type needs one line and no change to the view.  `System` prepares
every placement in the tree, and `tree_str` shows your node's own numbers
if you override `Node.describe`.  Nothing in `systems/` or `render/`
needs to change — `tests/test_extensibility.py` builds a whole new
phenomenon this way and asserts the framework modules never import it.

## Events: things that happen at a certain time

Most astrophysical stories are *episodes*: mass transfer starts, a star
goes supernova, a body is captured.  You do not need a separate event
system for this — an event is just a `Quantity` that is shaped like one,
and every property in the tree already accepts a `Quantity`.  Three
primitives cover the cases:

| Primitive | Shape | Use it for |
| --- | --- | --- |
| `Quantity.ramp(t0, t1, v0, v1)` | rises then **holds** | cumulative change: how much has happened by now |
| `Quantity.window(t0, t1)` | on **only** between `t0` and `t1` | a rate, a visibility, "is this happening now?" |
| `Quantity.step(t0, v0, v1)` | jumps at `t0` | an instantaneous change of regime |

The distinction between `ramp` and `window` is the one that bites: a
window *returns to its outside value*, so using it for a mass history
gives the mass back at the end of the episode.  Use `ramp` for anything
cumulative.

```python
# A donor that transfers 0.5 Msun between t=3 and t=7.
done = Quantity.ramp(3.0, 7.0, 0.0, 1.0)          # 0 -> 1, then held
donor = Body("donor", 2.0 - 0.5 * done)
accretor = Body("accretor", 1.0 + 0.5 * done)

# The rate is the derivative of the state, not a separate input.
mdot = donor.props["mass"].rate()                  # Msun / time

# A flare that is only visible during its episode.
flare = Body("flare", 1.0, opacity=Quantity.window(4.0, 5.0, fade=0.2))
```

Because the episode is defined once and everything else is derived from
it, the two stars cannot disagree about how much mass moved, and the
rate is guaranteed to be consistent with the mass history.

`Quantity.rate()` uses central differences, so it works on any quantity
— tabulated, analytic, or composed.  Prefer `kind="smooth"` or
`"pchip"` tables when you intend to differentiate them; a piecewise
linear table has a piecewise constant derivative.

### Events

An **event** is a plain Python object that owns one physical process and
supplies everything that process implies: the quantities it changes and
the rate recovered from them.  Declaring the process once means it
cannot disagree with itself:

```python
transfer = MassTransfer(donor, accretor, start=T_START, stop=T_STOP, amount=0.5)

sep = SEP_0 + (SEP_1 - SEP_0) * transfer.done
binary = OrbitGroup(donor, accretor, sep=sep)
system = System(binary, TimeMap.linear(0, T_END), events=[transfer])
```

Constructing an event changes nothing.  `System` applies it once, before
anything reads a quantity, and records the edit on the node it touched
(`donor.history`).  That is why the same event cannot be shared between
two systems.

`transfer.done` is the cumulative ramp and `transfer.rate` the transfer
rate.  The name is a keyword argument, and it is how the render layer
finds the event: `DEFAULT_KINDS` maps `MassTransfer` to a stream,
particles and a disk, so `view.find("mt", "stream")` reaches the ribbon.
Events are ordinary objects with ordinary constructors — there is no
schema, and they compose with the rest of the library.

### What an event does to an orbit

An event edits nodes; it does not know about orbits.  A supernova is a
mass step and nothing else, so a lone star explodes without any orbit
machinery:

```python
System(solo, events=[Supernova(solo, t=10.0, mass=1.4)])
```

In a binary, the orbit has to be told what to do about it.  Register a
response on the group, and it runs once the placements are built:

```python
boom = Supernova(star, t=10.0, mass=1.4)
binary = OrbitGroup(star, companion, sep=3.0).respond_to(boom, mass_loss)
system = System(binary, events=[boom])
```

`mass_loss` reshapes the orbit around the bodies, so they do not jump.
The barycentre does move — a mass step translates the pair by
`(f' - f) * rel`, because the ejecta carry momentum away.  A response
must not add or remove nodes: the tree is indexed before placements
prepare, so structural edits belong in the event's own `_apply`.

### Structural events

For an event that changes the *topology* of the tree — a merger (two
bodies become one) or a disruption (one becomes none) — use `Switch`,
which shows different sub-trees in different eras:

```python
Switch([before, after], [t_merger])   # a merger
Switch([star, None], [t_disrupt])     # a disruption; None means "nothing here"
```

A 1-to-1 replacement is *not* a structural event: it is a property
change, and belongs in the properties.  Give one body stepped quantities
instead:

```python
star = Star(
    "star",
    Quantity.step(T_BOOM, 15.0, 1.4),
    radius=Quantity.interp(knots, radii, kind="pchip").then(T_BOOM, 0.08),
    color=ColorQuantity.blackbody(teff).then(T_BOOM, "#cfe4ff"),
)
```

`examples/mass_transfer.py` is the worked example of the event API, and
`examples/core_collapse.py` of the stepped-property form.
`examples/type_ia_supernova.py` shows the case where the *motion law*
changes rather than the mass: `orbit.then(boom.t, Free())`.

### Drawing an event

Three artists turn a rate into a picture, so you do not have to write a
custom `Artist` for the common cases:

| Artist | Draws |
| --- | --- |
| `StreamArtist(subject, path, rate)` | the stream as a filled ribbon along a path |
| `StreamParticlesArtist(subject, path, rate)` | particles riding that ribbon |
| `AccretionDiskArtist(subject, target, rate)` | the disk the material settles into |

All of them take the event *rate* (a `Quantity`, e.g.
`donor.props["mass"].rate()`) and normalise it by its own peak, so they
switch on and off with the episode and their brightness follows how fast
the event is happening:

```python
from astronim.render import AccretionDiskArtist, StreamArtist, StreamParticlesArtist
from astronim.render.artists import roche_path

mdot = donor.props["mass"].rate()
path = roche_path(donor, accretor)
view.add_artist(transfer, "stream", StreamArtist(donor, path, mdot, z_index=-1))
view.add_artist(transfer, "particles", StreamParticlesArtist(donor, path, mdot, z_index=-1))
view.add_artist(transfer, "disk", AccretionDiskArtist(donor, accretor, mdot, z_index=-1))
```

The stream's **subject** is the body it comes out of, and its **path**
is a callable `frame -> (N, 3)` giving the centreline in scene units.
`roche_path` is the ballistic Roche-lobe trajectory; any callable will
do, so a comet tail or a jet is the same artist with a different path.

The ribbon is the region between the centreline offset by `+half_width`
and by `-half_width`.  The half-width is `mouth` at the start and
narrows to `tip` at the end, following
`tip + (mouth - tip) * (1 - v) ** taper`; both default to a fraction of
the path's length, so the stream keeps its proportions as the orbit
widens.  `shells` is a tuple of `(width fraction, opacity)` pairs, one
per nested ribbon, which gives the stream a soft edge — manim fills are
flat, so a single polygon would look like a cut-out.

The ribbon runs from the subject's centre rather than being cut back to
its surface, so its flat end cap is hidden inside the star.  Give it a
negative `z_index` so it draws behind the body:

```python
view.add_artist(transfer, "stream", StreamArtist(donor, path, mdot, z_index=-1))
```

`tip` is what the stream ends on.  It defaults to a small fraction of the
path's length rather than zero, so the ribbon has a narrow flat end
instead of a degenerate point; put the end inside the disk and the cap
is hidden.  `feather` is separate: it is the length over which a stream
that has *stopped* being fed drains away, tapering its upstream end to a
point rather than vanishing all at once.

`shape=` is how the stream joins the star.  Pass the same shape function
the star is drawn with and the union joins the ribbon to the outline the
viewer actually sees, rather than to a second projection of it:

```python
from astronim.render.artists import roche_shape

shape = roche_shape(donor, accretor)
view.add_artist(transfer, "stream", StreamArtist(donor, path, mdot, shape=shape, z_index=-1))
```

`StreamParticlesArtist` scatters its particles across the ribbon's
width, using a fixed random offset per particle so the scatter is
identical on every frame.  Pass it the same `mouth`, `tip` and `taper`
as the ribbon so the particles stay inside the band, and keep its
`stroke_color` clearly brighter than the ribbon — a particle only a
shade lighter than the stream it rides is invisible.

A particle's position along the stream is the *cumulative integral* of
the rate, which makes all of these artists stateless: any progress value
gives the same picture, so scrubbing to an arbitrary frame is exact and
nothing drifts between frames.

#### A stream between anything

Nothing above is specific to Roche lobes.  A straight line is a path:

```python
import numpy as np
from astronim.render import StreamArtist

def jet(frame):
    """A straight line from the subject, 2 units long, in scene units."""
    start = np.asarray(frame.get_node_state(star).pos)
    return start + np.linspace(0.0, 2.0, 40)[:, None] * np.array([1.0, 0.0, 0.0])

view.add_artist(view, "jet", StreamArtist(star, jet, rate, stroke_color="#8fd0ff"))
```

The artist asks the frame for the subject's position each frame, so the
jet follows the star without any further wiring.

#### The stream is a real trajectory

The centreline is not a hand-drawn curve.  It is a **ballistic
Roche-lobe trajectory**, integrated in the corotating frame with the
Coriolis force included: material leaves the donor through the inner
Lagrange point `L1` and follows the potential until it reaches the
disk's outer edge (or the accretor's surface, if the disk would lie
inside the star).  Nothing is tuned to make it graze — how far it wraps
is whatever the potential gives, so a compact accretor is swept past by
a wide arc while a large one is hit almost head-on.

The size of the accretion disk comes from the angular momentum the
material carries **as it leaves `L1`**, which is the standard result
(Lubow & Shu 1975; Flannery 1975):

$$r_\text{circ} = \frac{j^2}{G M_\text{acc}} = a\,(1+q)\,\left(\frac{b_1}{a}\right)^4$$

where $b_1$ is the distance from `L1` to the accretor and $q$ is the
donor-to-accretor mass ratio.  For $q=1$, $b_1 = 0.5a$ and
$r_\text{circ} = 0.125a$.

This is a property of the *binary* — the mass ratio and the separation —
and deliberately **not** of the accretor's radius: a bigger star does
not make a bigger disk, it just swallows the material that would have
circularised inside it.  So a stream whose $r_\text{circ}$ falls inside
the star leaves only a thin hot ring at the surface, while one that
circularises outside it settles into a disk of radius $r_\text{circ}$.

The angular momentum is taken at `L1` rather than further along the
trajectory because it is *not* conserved in the corotating frame — only
the Jacobi integral is.  The donor's gravity torques the stream, so $j$
about the accretor oscillates by tens of percent along the path, and
sampling it at pericentre would give a value that depends on where the
integration happened to stop.

`AccretionDiskArtist` draws from the accretor's surface out to
$r_\text{circ}$, so pass it the same `source`, `target` and `rate` as
the stream and the two agree.

## How the pieces fit together

The package is organised as a **data pipeline**: you *build* a system,
*evaluate* it, and *render* it.  Each stage is a separate layer, so you
can use the earlier stages without manim.

```
  build                        evaluate                    render
  ─────                        ────────                    ──────
  Quantity / ColorQuantity     System.evaluate(s)          assemble()
  (time-varying values)        -> Frame (positions,         │
       │                            radii, props)           ▼
       ▼                                 │             SystemView
  Body (leaf)  ──►  Group / Switch  ──►  System  ──►    + artists
  (mass, radius,     (tree: OrbitGroup,  (ties tree to       │
   colour, ...)       ConcentricGroup,    TimeMap +          ▼
                       Ring, ...)          placements)   play_progress
```

The render half is three steps, one module each:

| Step | Module | What it does |
| --- | --- | --- |
| 1. Build | `systems`, `nodes`, `placements`, `orbit`, `bodies` | A `System`: pure physics, no manim. |
| 2. Assemble | `render/view.py` | `assemble()` looks each node up in `DEFAULT_KINDS`. |
| 3. Render | `render/view.py` | `SystemView` draws it. |

Step 2 is a plain function, so you can call it on its own to inspect the
artists.  It returns a dict keyed by `(subject, name)`, so
`assemble(system)[(star, "sphere")]` is the star's sphere.  `SystemView`
calls it for you and exposes the same lookup as
`view.find(subject, name)`.

Zooming, panning and tilting are **not** steps here: a `SystemView` is a
plain manim `VGroup`, so those are ordinary manim, done on the scene's
camera.

- **`quantities`** — the foundation.  `Quantity` is a scalar function of
  time; `ColorQuantity` returns RGB.  Everything that varies (mass,
  radius, separation, colour) is a `Quantity`.
- **`bodies`** — `Body` is a leaf: a named bag of `Quantity` properties
  (mass, radius, colour, ...).  `Star`, `Planet` and `Moon` are
  subclasses that get different default looks; `Ring` is a leaf node
  representing a single ring band.
- **`nodes`** — the tree.  `Node`/`Leaf`/`Group`/`Switch`, plus the two
  orbit-shaped groups `OrbitGroup` and `ConcentricGroup`.  A node knows
  its name, its mass and its children; it does **not** know how its
  children move.
- **`placements`** — the strategies.  `Placement` is the interface;
  `TablePlacement`, `OrbitPlacement` and `ConcentricPlacement` are the
  implementations, and `Then` / `Free` compose them in time.  This package
  never imports `nodes`: it only calls
  `group.children()`.  `mass_loss` and `drawn_orbit` live here too,
  because reshaping an orbit is the placement's business.
- **`systems`** — the generic framework.  `System` owns the tree and the
  `TimeMap`, and prepares every `Placement` in the tree.  `tree_str`
  prints the hierarchy, and `speed` holds the visual rate policies.
- **`orbit`** — orbital physics only: `kepler` (the geometry), `massloss`
  (the element update after a mass step) and `diagnostics` (layout and
  motion checks).  No nodes, no placements, so anything can import it.
- **`events`** — process episodes.  `Event` is the shared shape;
  `MassTransfer` and `Supernova` are the two implementations.  An event
  edits nodes and nothing else; what an orbit does about it is a response
  registered with `node.respond_to(event, fn)`.  `Switch` (different
  sub-trees in different eras) composes to any depth.
- **`table`** — loads tabular simulation output (dict or CSV) into
  `Quantity` objects.
- **`scale`** — reusable physical->scene unit maps (`log_scale`,
  `linear_scale`) and `system_extent`, which measures a system's own
  length range so the view can fit it to the frame.
- **`render`** — the manim layer.  `SystemView` owns a progress tracker
  and a list of *artists*; each frame it evaluates the `System`
  once and hands the `Frame` to every artist to draw.

### Choosing artists

A node does not know how it looks.  `DEFAULT_KINDS` in
`render/defaults.py` maps a node class to the artists that draw it, and
`assemble()` builds them:

| Node class | Artists |
| --- | --- |
| `Leaf` | `label` |
| `Body` | `sphere`, `label` |
| `Star` | `sphere` (with a glow), `label` |
| `Ring` | `ring` |
| `OrbitGroup` | `guide`, `barycentre`, `trail_a`, `trail_b` |
| `MassTransfer` | `stream`, `particles`, `disk` |
| `Supernova` | `shockwave` |

The lookup walks the class's MRO, so a subclass inherits the nearest
entry: `Star` gets the `Body` entry plus its own glow, and a new node
type needs one line to be drawn.

Every artist is an ordinary object whose look lives in its own
attributes, and every attribute is a *style* keyword you can set at
construction time.

#### Styling a node

The view is the one place that knows what is currently drawn, so it is
also the place to change it.  There is one selector and four verbs:

```python
view = SystemView(system)
view.find(star, "sphere").set(glow=0.9)
view.find(star, "label").set(font_size=28, stroke_color="#ffd27a")
view.find(planet, "sphere").set(radius_scale=1.5)
view.find(orbit, "guide").set(stroke_color="#4aa3ff")
```

`find(target, name)` accepts a node, an event, or a name, so
`view.find("sun", "sphere")` works too.  The names are the ones in the
table above.  Omit the name to match every artist on that subject, or
omit the target to match everything:

```python
view.find(star)              # every artist on the star
view.find(SphereArtist)      # every sphere, whatever it draws
view.find()                  # everything
```

`find` returns a `Selection`, which is a plain list of artists with a
`set` method, so it can also be iterated or unpacked.

The four verbs:

```python
view.add_artist(star, "halo", Halo)          # draw something new
view.remove_artist(star, "label")            # stop drawing something
view.replace_artist(star, "sphere", Big)     # swap one for another
view.find(star, "sphere").set(glow=0.9)      # restyle what is there
```

The view itself is a subject, so its own furniture is addressed the same
way: `view.add_artist(view, "clock", ClockArtist)` puts a clock on the
view, and `view.find(view, "clock")` finds it again.  Nothing is added
to the view by default.

Do structure edits first.  `find` returns the artists that exist *at
that moment*, so a type-wide `set` cannot reach an artist added after
it.

#### Changing a whole class

To change the look of a class before the view is built, pass `kinds=`:

```python
view = SystemView(system, kinds={MyGroup: {"dot": DotArtist}})
```

A `kinds` entry **replaces** the inherited one outright, so it has to
name everything that class should get.  Types not named keep their
default look.

#### Time-varying style

Any attribute may be a `Quantity` (or any callable `t -> value`), so the
look can follow the physics:

```python
view.find(star, "sphere").set(glow=Quantity.ramp(0.0, 1e6, 0.2, 1.0))
view.find(star, "label").set(visible=Quantity.window(2e5, 8e5, fade=0.2))
```

`visible` is resolved every frame, so an artist can fade in and out.
Each artist declares which of its attributes are `dynamic` -- resolved
per frame -- and which are structural, like `layers` or `n_particles`,
which size the mobject's children and are read once at construction.

#### Trails

An `OrbitGroup` draws one trail per child, so there are two trail
artists on each group: `trail_a` and `trail_b`.

```python
orbit = OrbitGroup(star, planet, sep=1.5e11, name="orbit")
view = SystemView(system)
for name in ("trail_a", "trail_b"):
    view.find(orbit, name).set(
        relative_to=orbit,        # draw relative to the group's barycentre
        orbits=(orbit, 1.0),      # cover the last visual orbit
        stroke_width=3.0,
    )
```

`relative_to` makes a nested orbit close on itself instead of spiralling
across the screen.  `view.remove_artist(orbit, "trail_a")` removes one.

Trails belong to the group rather than to the child because a trail
covers the last few *visual orbits of that group*, which only the group
knows.  A child that is itself a group contributes its own trails in
turn, so nesting needs no special case.

#### Adding an artist the registry does not know about

Write the artist and add it — no subclass of the node, no method to
override:

```python
from astronim.render import Artist, SystemView

class DotArtist(Artist):
    def __init__(self, subject, **style):
        super().__init__(subject, name="dot", **style)
        self.dot = Dot(radius=0.05)
        self.add(self.dot)

    def update_from_frame(self, frame):
        self.dot.move_to(frame.get_node_state(self.subject).pos)

view = SystemView(system)
view.add_artist(my_group, "dot", DotArtist)
```

Every artist takes its subject as the first positional argument and
stores it as `self.subject`, so `update_from_frame` always has one way
to reach what it draws.  An artist added after `view.add_to(scene)` is
pinned to the camera straight away if it is a billboard or HUD artist,
and `view.remove_artist` unpins it again.

An artist stops drawing when its subject stops existing, and the view
does that for you: `update_from_frame` never has to check.  Set
`follows = False` on an artist that draws something *other* than the
subject itself -- a trail keeps the path up to the node's death, and a
shockwave outlives the star it is centred on -- so it is not hidden with
it.

#### Wrapping a plain manim mobject

If you do not need a class, `on_frame` wraps any mobject in an artist
for you:

```python
from manim import Circle, NumberPlane, YELLOW
from astronim.render import on_frame

view.add_artist(star, "halo", on_frame(
    Circle, radius=0.3, color=YELLOW, space="billboard",
    update=lambda m, f, s: m.move_to(f.get_node_state(s).pos)))

view.add_artist(view, "grid", on_frame(NumberPlane, space="hud"))
```

`update` is `(mobject, frame, subject) -> None` and runs once per frame;
omit it for a static mobject.  `space` is `"world"`, `"billboard"` or
`"hud"`, and `visible` may be a `Quantity` like any other style
attribute.  Keywords given to `on_frame` are constructor arguments for
the mobject, and keywords given to `add_artist` win over them.

The result is a `Wrapped` artist, not the bare mobject, so everything
else keeps working: `find(star, "halo")` finds it, `space` pins it to
the camera, and a `deepcopy` drives its own mobject rather than the
original.  Reach for a subclass when you would reuse the shape or want
it to carry its own style attributes.

#### What an artist is given

`update_from_frame(frame)` receives the whole system evaluated at one
progress value.  Ask it about a node with `frame.get_node_state(node)`, which works
whether you hold the node or its name:

```python
def update_from_frame(self, frame):
    st = frame.get_node_state(self.node)
    self.dot.move_to(st.pos)                      # (3,) position
    self.dot.set_fill(opacity=1.0 if st.active else 0.0)
    self.dot.scale_to_fit_width(2 * st.radius)    # bodies only
    self.dot.set_color(st.props["color"])         # bodies only
```

`frame.progress` is the animation progress (0 to 1) and `frame.now` is
the simulation time it maps to, both as plain floats.  `frame.scale` is
the scene units per system unit — the view's `unit`, written onto the
frame before the artists see it — and `frame.to_scene(points)` applies
it, for artists that need to convert a length or a curve.  That is the
whole interface — an artist never touches the `System` directly.

The key idea: **`System` is the only thing that knows about time and
space.**  It owns the `TimeMap` and prepares the `Placement`s (which own
the speed policy and phase accumulation).
Everything else (bodies, groups, quantities) is pure data with no
notion of animation progress.  To query the tree by node type, use
``system.nodes_of(Body)`` (or any node class) rather than a growing
set of type-specific attributes.

## Writing your own visualisation

The Roche-lobe picture in `mass_transfer.py` is built in three layers, and
each one is usable on its own.  Follow it down and you can build any
picture you like without reading the rest of the library.

```
  roche.py            shapes.py              artists/roche.py
  ────────            ─────────              ────────────────
  numbers -> numbers  numbers -> polygons    polygons -> mobjects
  roche_lobe(q)       silhouette(pts)        roche_shape(...)
  roche_curve(...)    union_outline(...)     roche_path(...)
       │                    │                       │
       └── numpy, scipy ────┘                       └── manim
```

The third column is the join: `roche_shape` and `roche_path` are factories
that return a `frame -> ...` callable, which is what an artist takes.  They
are the only place the two halves meet.

**1. The physics is a pure function of numbers.**  `roche_lobe(q)` takes a
mass ratio and returns the lobe's shape as a surface of points; `roche_curve`
takes masses and radii and returns the ballistic trajectory.  Neither knows
about a `System`, a `Frame` or manim, so you can call them in a notebook and
plot the result with anything.

**2. Turning points into shapes is numpy and shapely.**  `silhouette` projects
a 3-D point cloud to the outline you see from the camera; `union_outline`
merges two outlines into one.  Both take and return `(M, 2)` arrays.  Nothing
here imports manim either.

**3. An artist owns a fixed set of polygons.**  It builds them once, in
`__init__`, as offsets from an `anchor`, and re-points them each frame.  It
never adds or removes a submobject, because manim fixes the family at
construction.  `StarArtist` and `StreamArtist` are both this shape:

```python
import numpy as np
from manim import VMobject

from astronim.render import Artist, flat3, to_manim_color, vec3
from astronim.render.shapes import ANCHORS, bezier_points, unit_circle


class HaloArtist(Artist):
    """A ring around a body, sized from its radius."""

    space = "billboard"
    dynamic = ("reach",)
    reach = 1.5

    def __init__(self, subject, **style):
        super().__init__(subject, name="halo", **style)
        self.anchor = np.zeros(3)
        self.poly = VMobject(stroke_width=0)
        self.add(self.poly)

    def update_from_frame(self, frame):
        st, style = frame.get_node_state(self.subject), self.now(frame)
        self.anchor = vec3(st.pos)
        radius = float(st.radius) * float(style["reach"])
        offsets = radius * unit_circle(ANCHORS)
        self.poly.set_points(flat3(bezier_points(offsets)))
        self.poly.set_fill(to_manim_color(st.props["color"]), opacity=0.3)
```

Three things make it work.  The subject is the **first positional argument**
and the base class stores it as `self.subject`.  Every point is placed as
`anchor + (ox, oy, 0)`, because manim's camera adds `project(center) - center`
and the centre must be the anchor itself.  And `dynamic` lists the style
attributes that may be a callable `frame -> value`; read them through
`self.now(frame)`, which has already resolved the callable.

**Registering it.**  Three ways, in increasing order of locality:

| Where | For |
| --- | --- |
| `DEFAULT_KINDS` in `render/defaults.py` | every view should draw it |
| `EVENT_OVERRIDES` in the same file | every view should draw it *for one event type* |
| `view.add_artist(subject, name, make)` | one script, one picture |

`add_artist` takes a class, a factory `subject -> Artist`, or a ready-made
instance — the last is how you add an artist that needs more than one subject,
like a stream that needs a donor, an accretor and a rate.  Use
`replace_artist` to swap a default rather than drawing a second copy of it.

`examples/custom_visualisation.py` is the whole of this in 59 lines: a
`StreamArtist` with a path of its own, and a `StarArtist` whose `fill` is a
`ValueTracker`, so the donor swells over its lobe while the masses stay put.

## Example Scripts

| Script | Demonstrates |
|--------|--------------|
| `basic_binary.py` | Basic stable binary orbit (q = 0.5) |
| `triple_star.py` | Hierarchical triple (inner binary + eccentric outer star) |
| `evolving_planets.py` | Evolving star with a planetary system |
| `inspiralling_binary.py` | Binary spiralling together as the orbit decays |
| `mass_transfer.py` | Roche-lobe overflow: events, `window`/`ramp`/`rate` |
| `ring_planet.py` | Planet with concentric rings (`ConcentricGroup`) |
| `custom_artists.py` | Choosing which artists a view draws |
| `custom_visualisation.py` | A stream and a swelling star, built by hand |
| `scaling.py` | Every scaling option, side by side |

## Development

### Running tests

```bash
uv run pytest
```

## License

MIT License - see LICENSE file for details.

## Author

Tom Reichardt <treichardt@swin.edu.au>

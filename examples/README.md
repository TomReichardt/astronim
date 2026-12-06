# Example Scripts

This directory contains example scripts demonstrating how to use the Astronim library.

## Basic Binary

```bash
uv run python examples/basic_binary.py --disable_caching
```

A basic, stable binary star orbit with mass ratio `q = 0.5`. Two stars
on a circular orbit around their common centre of mass. This is the
simplest possible `OrbitGroup`: two `Body` objects with a fixed
separation and zero eccentricity.

## Triple Star

```bash
uv run python examples/triple_star.py --disable_caching
```

A hierarchical triple: an inner stable binary (two stars on a circular
orbit) with a third, eccentric star orbiting the pair. Demonstrates
nesting an `OrbitGroup` inside another — the inner binary orbits its
own barycentre, and the whole pair orbits the outer star's barycentre.

## Evolving Planets

```bash
uv run python examples/evolving_planets.py --disable_caching
```

An evolving star with three planets of different sizes and colours. The
star evolves from the main sequence to the red-giant branch, growing
large enough to envelope the innermost planet. Demonstrates `Quantity`
timelines for the star's evolving mass, radius and colour, nested
`OrbitGroup`s for the planets, and `TimeMap.adaptive` to spend screen
time where the star changes fastest.

## Ring Planet

```bash
uv run python examples/ring_planet.py --disable_caching
```

A planet with two concentric rings, showing how multiple `Ring`s in a
`ConcentricGroup` can display gaps (like Saturn's Cassini division).

## Inspiralling Binary

```bash
uv run python examples/inspiralling_binary.py --disable_caching
```

Two stars on a circular orbit that slowly spirals together as the orbit
decays. Demonstrates a log-interpolated shrinking separation on a plain
`TimeMap.linear` with a fixed scale, so the inspiral is actually
visible — the scale is measured once over the system's whole life, so
the shrinking orbit really does shrink on screen.

## Mass Transfer

```bash
uv run python examples/mass_transfer.py --disable_caching
```

Roche-lobe overflow: a 2 Msun donor sheds 0.5 Msun onto a 1 Msun
companion, the orbit widens in response, and the donor shrinks and cools
as it is stripped. This is the reference for the **event** API:

- **`MassTransfer`** declares the episode once — name, donor, accretor,
  start, stop, amount — and derives everything from it: the two mass
  histories, the transfer rate, and the separation history. There is no
  second place for the episode to be described, so the stream cannot
  disagree with the masses. The render layer finds the event by name and
  builds its stream, particles and disk from `DEFAULT_KINDS`.
- **`Quantity.ramp`** drives the *cumulative* change — the fraction of
  mass transferred goes 0 → 1 across the episode and then stays at 1.
- **`Quantity.window`** is the *gate* — 1 while the episode is running
  and 0 outside it. Use it for rates and visibility, not for cumulative
  changes (a window returns to 0 afterwards, which would give the mass
  back).
- **`Quantity.rate`** recovers the transfer rate from the donor's mass
  history by central differences, so you never write the rate out by
  hand.
- **`StreamArtist`** draws the material flowing from the donor to the
  accretor as a filled ribbon that leaves the donor as a broad mouth
  and narrows into the accretor, **`StreamParticlesArtist`** overlays
  particles scattered across its width, and **`AccretionDiskArtist`**
  draws the disk the material settles into; all of them are driven by
  the same rate, so they appear and fade together.
- The stream follows a ballistic Roche-lobe trajectory integrated in the
  corotating frame, so its shape is what the potential actually gives.
  The disk is sized by the angular momentum the stream arrives with, so
  a head-on hit leaves a thin ring and a near miss makes a wide disk.
- A small custom `Artist` annotates the live rate and hides itself when
  nothing is being transferred.

## Gravitational Wave

```bash
uv run python examples/gravitational_wave.py --disable_caching
```

Two 1.4 Msun compact objects spiral together and merge, radiating
gravitational waves. This is the reference for a **transient** event, as
opposed to the sustained episode in `mass_transfer.py`:

- The separation follows the Newtonian quadrupole inspiral,
  `a(t) = a0 (1 - t/t_c)**(1/4)`, so the orbit shrinks ever faster and
  the animation naturally speeds up towards the merger.
- **`Switch`** swaps the binary for a single remnant at `T_MERGE`, which
  is how a node disappears from the tree. Every stage is placed at the
  same centre, so the remnant appears exactly where the binary's centre
  of mass was.
- A custom `WavefrontArtist` draws concentric rings radiating from the
  centre of mass. Their amplitude follows the separation, so the waves
  brighten as the pair closes in and then decay through the ringdown.
  It centres on the *root* rather than the binary, because the binary
  stops existing at the merger but the waves must keep travelling.

## Core Collapse

```bash
uv run python examples/core_collapse.py --disable_caching
```

A single 15 Msun star runs from the zero-age main sequence through the
red supergiant phase and collapses to a 1.4 Msun neutron star. This is
the simplest **one-to-one event**, and because nothing about the tree
changes it needs no `Switch` at all: one `Star` whose mass, radius and
colour are stepped quantities says the same thing in one node. A custom
`ShockwaveArtist` fires a flash and three staggered rings at the
collapse, and a `CaptionArtist` names the current phase.

`Switch` is reserved for events that change the *topology* — a merger
(two bodies become one) or a disruption (one becomes none). A 1-to-1
replacement is a property change, and property changes belong in the
properties.

## Core Collapse in a Binary

```bash
uv run python examples/core_collapse_binary.py --disable_caching
```

The same star, now with a 10 Msun companion, so the `Switch` sits
*inside* an `OrbitGroup` rather than at the root. This is the case where
the placement question bites: the orbit divides the separation by
**live mass**, so the bodies slide inward as the star lightens — the
companion moves from 1.64 AU to 0.37 AU — while the group's barycentre
stays exactly where it was.

That is the design decision this example is built around. The
barycentre is the group's placement centre and it does not move when the
masses change; the bodies absorb the whole change. That keeps nested
systems well behaved — a group's centre is always its own barycentre,
whatever its children are doing — and it means the camera never has to
chase anything.

The mass drop is fast but **continuous** rather than instantaneous,
because a true step would teleport both bodies. Over a window of half a
percent of the star's life the slide reads as a jump anyway, so nothing
is lost visually. The orbit's shape is held fixed across the drop (the
eccentricity and semi-major axis are not recomputed from the new
masses), which is not what a real supernova does, but it is simple and
it keeps the animation legible.

## Core Collapse from a Table

```bash
uv run python examples/core_collapse_table.py --disable_caching
```

The same binary, but the positions come from a **table** instead of a
Kepler solve — the shape a stellar-evolution history file actually has.
`Group.from_table` reads each child's offset out of the table, so no new
node type, mechanics or `System` change is needed. `TablePlacement`
lives in the library (`astronim.placements`), not in the example, so an
external N-body dump can use it directly.

Because the positions are tabulated independently of the mass, the mass
can drop in a single row: 12 Msun → 1.4 Msun in 0.07% of the animation,
with neither body moving. What moves instead is the **barycentre**,
which is derived from the positions and masses rather than stored — it
leaps from 0.16 AU to 1.43 AU at the collapse and orbits there
afterwards.

An updater keeps that barycentre at the centre of the screen by panning
the view to follow it. The pan is eased rather than snapped, so when the
barycentre leaps the view glides across instead of cutting. The bodies
keep their true positions throughout — only the view moves.

This is ordinary manim: the view is a plain mobject, so panning it is
`view.move_to(...)`. Nothing in `SystemView` knows about it.

This is the honest version of the event: the mass really does vanish in
an instant, and the visual half handles it with no drama.

## Type Ia Supernova

```bash
uv run python examples/type_ia_supernova.py --disable_caching
```

A white dwarf accretes from a donor until it detonates, and nothing
remains of it. This is the reference for a **change of motion law**, as
opposed to a change of mass:

- **`Placement.then(t, other)`** puts one placement in force until a
  simulation time and another afterwards. Here the orbit runs until the
  blast and a straight-line drift takes over: `orbit.then(boom.t, Free())`.
- **`Free`** is that drift. It knows nothing about the orbit — `Then`
  measures the donor's position and velocity at the handover and passes
  them in through the optional `begin(s0, state)` hook, so the donor
  leaves tangentially from wherever it was.
- **`Supernova(star, t=...)`** with no `mass` means nothing remains: the
  star's mass, radius and opacity all step to zero, so it stops being
  drawn. A radius of exactly 0 draws nothing, while a smaller positive
  radius is drawn at the artist's minimum size.
- The orbit's **window** ends at the blast, so its phase stops
  accumulating and the guide, barycentre and trails stop drawing. The
  shockwave does not: it keeps expanding from where the white dwarf was.

`FixedOrbits("binary", n)` counts `n` orbits *before* the release,
because the window is known when the group is built.

## Figure-Eight from a Table

```bash
uv run python examples/figure_eight_table.py --disable_caching
```

The Chenciner-Montgomery figure-eight: three equal stars chasing each
other around a single closed curve, each a third of a period behind the
one ahead. It is a real solution of the three-body problem, and the
script integrates the published initial conditions with `solve_ivp` and
checks that the orbit closes (to 6e-8 after three periods).

This is the example that shows what a **table** is for. Every other
example here is built from `OrbitGroup`, which knows the Kepler
solution for two bodies — but a figure-eight has no orbital elements at
all. There is no semi-major axis, no eccentricity, no periapsis, and no
pair of bodies orbiting a common centre while ignoring the third, so
there is nothing for `OrbitGroup` to do. Instead the positions are
tabulated, exactly as an N-body dump would give them, and
`Group.from_table` places each star at its own column pair. No new node
type, no new placement, no change to `System`.

That makes it the honest test of `TrailArtist`. With no ellipse to fall
back on, the trail is the only thing that shows the shape of the orbit,
and it has to be real history rather than a fraction of some current
orbit. It is: the trail samples the system over the past range of
progress, so what you see is where the stars actually were. A faint
backdrop of the whole tabulated path shows the figure-eight from the
first frame, and a bright half-period trail sweeps along it.

## Custom Artists

```bash
uv run python examples/custom_artists.py --disable_caching
```

Shows the different ways to choose which artists a `SystemView`
draws, each rendered to its own file:

- **Defaults** — `SystemView(system)` builds every artist from
  `DEFAULT_KINDS` (spheres, labels, orbit guides, barycentre markers,
  trails, rings).
- **Styling nodes** — `view.find(star, "sphere").set(glow=0.9)` and
  `view.find(star, "label").set(font_size=28)`.  Each artist owns its
  look, so they are styled one at a time; `remove_artist` takes one away.
- **Styling guides** — `view.find(orbit, "guide").set(stroke_color=
  "#4aa3ff")` restyles the orbit guide without touching the barycentre
  marker.
- **Parent-frame trails** — `relative_to` draws each trail relative to
  the group's barycentre.
- **A custom artist** — subclass `Artist` and add it with
  `view.add_artist(subject, "name", Artist)`, or register it for a whole
  class with a `kinds={NodeClass: {"name": Artist}}` entry.

## Scaling

```bash
uv run python examples/scaling.py --disable_caching
```

Renders the *same* physical system six ways so the effect of each
scaling option is visible side by side. The system is deliberately wide
(planets from 0.4 AU to 30 AU, with bodies far smaller than the gaps),
which is exactly the case where the choice of scale matters.

- **Linear, automatic** — `SystemView(system)`. The default: a faithful
  linear scale fitted to the frame. The outer planet sets the scale, so
  the inner planets crowd together near the star.
- **Log orbits** — `System(..., log=True)`. The semi-major axis is
  log-compressed before the Kepler solve, so each decade of distance
  gets equal room. This changes the orbits themselves, which is why it
  lives on the geometry rather than the view.
- **Body exaggeration** — `SystemView(system, unit=fit_scale(system,
  body_scale=8.0))`. The orbits are unchanged but every body is drawn
  eight times larger than its true size, so the planets are visible at
  all.
- **Explicit unit** — `SystemView(system, unit=0.06)`. An explicit unit
  is used as-is, with no auto-fit.
- **Margin** — `SystemView(system, unit=fit_scale(system, margin=0.5))`.
  Auto-fit, but only half the frame half-height is used, leaving a wide
  border.
- **Re-fitting** — `view.unit = fit_scale(system, margin=0.9)` part-way
  through. Shows that the unit can be changed at any time without
  touching the physics.

The script also prints a numeric table showing how each option maps the
same physical lengths, which is often clearer than the animation.

## Creating Your Own Script

1. Copy one of the example scripts
2. Modify the `Scene` class to customize your animation
3. Run with: `uv run python your_script.py`

### Example Template

```python
from astronim import (
    Body,
    ColorQuantity,
    OrbitGroup,
    System,
    TimeMap,
    FixedOrbits,
)
from astronim.render import (
    SystemView,
    play_progress,
)
from manim import Scene, config


def build_system():
    star = Body("star", 1.0, radius=1.0, color=ColorQuantity.blackbody(5778))
    planet = Body("planet", 1e-3, radius=0.1, color="#4aa3ff")
    star_planet = OrbitGroup(star, planet, sep=5.0, name="star+planet")
    return System(
        star_planet,
        TimeMap.linear(0, 1e9),
        speed=FixedOrbits("star+planet", 6, gamma=1.0),
    )


class MyCustomScene(Scene):
    def construct(self):
        self.camera.background_color = "#0b0d12"
        system = build_system()
        view = SystemView(system)
        view.add_to(self)
        play_progress(self, view, to=1.0, run_time=20.0)


if __name__ == "__main__":
    config.output_file = "my_scene.mp4"
    MyCustomScene().render()
```

## Output Location

Rendered videos are saved to:
```
media/videos/<quality>/<scene_name>.mp4
```

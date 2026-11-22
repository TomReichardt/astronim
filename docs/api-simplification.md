# Simplifying the API: five changes and what they taught me

This document records a session's worth of work on astronim's public API.
It covers five changes, each in its own commit, plus the reasoning behind
them, the code before and after, the tests added, and the places where
reality turned out to be more interesting than the plan.

The starting point was a list of six friction points, ranked by how much
time they had cost:

1. Mass discontinuities move the bodies
2. `Switch` used for property changes
3. `TablePlacement` lives in an example
4. `centre_of_mass` is in `render/view.py`
5. `Switch` ergonomics (unique names, `Group((), name="gone")` sentinel)
6. `SystemView` has ten keyword arguments

Points 1 and 3 were the high-value ones. Point 1 had cost the most time
of anything in the project; point 3 was the actual external use case (a
REBOUND dump). The rest were tidying.

---

## The problem, stated precisely

An `OrbitGroup` places its two children by dividing the separation
between them in proportion to their **live** masses:

```python
wa = mb / (ma + mb)   # a's displacement = wa * relative vector
wb = ma / (ma + mb)   # b's displacement = -wb * relative vector
```

This is correct physics, and it has a property that is easy to miss: the
group's barycentre stays exactly at the placement centre, no matter what
the masses do. The bodies absorb all of the change.

That is the right default. It is the wrong behaviour for a
discontinuous mass change. When a 12 M☉ star collapses to a 1.4 M☉
neutron star, `wa` jumps from 0.45 to 0.88 in an instant, and both
bodies lurch across the frame. The star's *position* is not supposed to
change at all — it is the same object, in the same place, that just
became much lighter.

The previous session's workaround was to ramp the mass down smoothly
before the collapse, so the split never jumps. That works, but it is a
lie: the envelope really is ejected in an instant, and the animation
never shows it. The user's verdict on that version was blunt — *"that
curve in the mass is much too shallow, it was good how it was before
just the orbits jumped too much."*

So the real requirement is: **keep the honest instantaneous mass drop,
and stop the bodies from jumping.**

---

## Proposal 1: `split` on `OrbitGroup`

### The change

One new parameter. `split` is the fraction of the separation given to
child `a`. `None` (the default) keeps the live-mass behaviour; a number
pins the bodies instead.

```python
# Before: the bodies move when the mass changes.
binary = OrbitGroup(star, companion, sep=3.0)

# After: the bodies hold, and the barycentre moves.
binary = OrbitGroup(star, companion, sep=3.0, split=0.4)
```

The implementation is four lines in `OrbitMechanics.elements()`:

```python
split = getattr(g, "split", None)
wa = np.asarray(mb / M, dtype=float) if split is None else np.asarray(split(t), dtype=float)
return dict(
    a=a,
    e=np.clip(np.asarray(g.ecc(t), dtype=float), 0.0, 0.99),
    wa=wa,          # a's displacement = wa * relative vector
    wb=1.0 - wa,    # b's displacement = -wb * relative vector
    ...
)
```

Note that `wb` is now `1 - wa` rather than `ma / M`. When `split` is
`None` those are identical, so the default path is unchanged; when
`split` is fixed, `wb` has to be the complement or the two bodies would
not stay a fixed distance apart.

`split` goes through `as_quantity`, so it can vary over time — a
separation that starts mass-weighted and becomes fixed, for instance.

### Verification

The clearest check is the mass-weighted barycentre either side of the
collapse, with a 15 M☉ star and a 10 M☉ companion at 3 AU:

| `split` | t = 49 | t = 51 | behaviour |
| --- | --- | --- | --- |
| `None` | (0, 0) | (0, 0) | barycentre pinned, bodies jump |
| `0.4` | (0, 0) | (1.427, −0.111) | bodies pinned, barycentre jumps |

That is exactly the trade, and it is the right one: the barycentre
moving is the *physically meaningful* consequence of the star losing its
envelope, and the bodies staying put is what the eye expects.

### A surprise: `BarycentreArtist` was drawing the wrong thing

`BarycentreArtist` marked `frame.pos[group]` — the group's *placement
centre*. With the default live-mass split, the placement centre and the
mass-weighted barycentre are the same point, so the artist had always
looked correct. With a fixed split they part company, and the marker
stayed pinned at the origin while the real barycentre leapt 1.4 AU away.

The fix was to make the artist compute the mass-weighted centre of the
group's bodies. That needed `centre_of_mass` to be reachable from an
artist, which was friction point 4 — so it moved onto `Frame` in the
same commit:

```python
# src/astronim/systems/base.py
@dataclass
class Frame:
    ...
    def centre_of_mass(self, nodes=None):
        """Mass-weighted mean position of the active bodies."""
```

`render/view.py` keeps a thin wrapper so existing imports still work.

This is a good example of a change that looks like a one-liner and turns
out to expose a latent bug. The artist had been *accidentally* correct
for its whole life.

### The example, rewritten

`core_collapse_binary.py` now uses the honest step:

```python
mass = Quantity.interp(
    [0.0, T_MS_END, T_RSG, T_BOOM],
    [M_PROGENITOR, 14.5, 12.0, 12.0],
    kind="pchip",
).then(T_BOOM, M_REMNANT)

binary = OrbitGroup(star, companion, sep=SEP, split=SPLIT, name="binary")
```

Measured across the collapse at the system's own sample resolution, the
bodies move 0.002 AU per sample — pure orbital motion, no jump. Before
the change the same measurement showed a lurch of over an AU.

### Tests

Six new tests in `tests/test_group.py::TestOrbitSplit`:

- `test_default_split_follows_the_masses` — the default still moves the bodies
- `test_fixed_split_pins_the_bodies` — the radii from the centre are unchanged
- `test_fixed_split_moves_the_barycentre` — the barycentre moves by > 1 AU
- `test_split_sets_the_distance_ratio` — `split=0.4` really is 40/60
- `test_split_accepts_a_quantity` — a time-varying split works

One of these failed first time, and the failure was instructive. I had
written `test_fixed_split_pins_the_bodies` to compare *absolute*
positions either side of the collapse, and it failed with a 0.12 AU
difference. The bodies are still orbiting, so their absolute positions
change all the time; the invariant is the *distance from the group
centre*. The test now compares radii, which is what "pinned" actually
means.

---

## Proposal 2: reserve `Switch` for topology

### The reasoning

`Switch` shows different sub-trees in different eras. It is genuinely
needed for a merger (two bodies become one) and a disruption (one
becomes none), because those really do change the shape of the tree.

A 1-to-1 replacement is not that. A star becoming a neutron star is the
same node, in the same place, with different properties. Using `Switch`
for it means:

- two nodes where one would do,
- a unique-name problem (both stages want to be called `star`),
- a stage-centre problem (every stage is placed at the same `c`, which
  is fine at the origin but wrong inside an orbit),
- and a `Group((), name="gone")` sentinel for the disruption case.

All of that disappears if the properties just change.

### The change

`core_collapse.py` went from two `Star` nodes and a `Switch` to one
`Star`:

```python
# Before
progenitor = Star("progenitor", M_PROGENITOR, radius=radius, color=ColorQuantity.blackbody(teff))
remnant = Star("remnant", M_REMNANT, radius=0.08, color=ColorQuantity.blackbody(5.0e5))
root = Switch([progenitor, remnant], [T_BOOM], name="collapse")

# After
star = Star(
    "star",
    Quantity.step(T_BOOM, M_PROGENITOR, M_REMNANT),
    radius=Quantity.interp(knots, radii, kind="pchip").then(T_BOOM, 0.08),
    color=ColorQuantity.blackbody(teff).then(T_BOOM, "#cfe4ff"),
)
```

### A gap this exposed: `then()`

The radius needs to follow a curve and *then* jump. `Quantity.step` only
does the jump, and `Quantity.interp` only does the curve, so the first
draft was:

```python
radius = Quantity(lambda t: np.where(np.asarray(t) < T_BOOM, curve(t), 0.08))
```

That is a lambda closing over a quantity — it works, but it destroys the
name, it is unreadable, and it is exactly the kind of thing the library
should be doing for you. (It also has a live bug: if you name the lambda
argument the same as the quantity it closes over, you get infinite
recursion. I hit that.)

So `Quantity` gained `then(t0, value)`:

```python
def then(self, t0, value, name: str = ""):
    """Follow this quantity, then jump to ``value`` at ``t0``."""
    value = float(value)

    def fn(t):
        t = np.asarray(t, dtype=float)
        return np.where(t < t0, self(t), value)

    return Quantity(fn, name or self.name)
```

`then` is the composable form of `step`: `Quantity.constant(v0).then(t0, v1)`
is exactly `Quantity.step(t0, v0, v1)`, which is asserted in the tests.

`ColorQuantity` gained the matching pair — `step(t0, c0, c1)` and
`then(t0, color)` — because the colour needs the same treatment and
there was no colour equivalent of `Quantity.step` at all.

### Tests

`tests/test_quantity.py` gained four `then` tests, including
`test_then_matches_step_for_a_constant`, which pins the equivalence.

`tests/test_color.py` is new (94 lines, 15 tests) and covers
`ColorQuantity` generally — it had no dedicated test file before — plus
`step` and `then` specifically.

---

## Proposal 3: promote `TablePlacement`

### The reasoning

`TablePlacement` was the one piece of `core_collapse_table.py` that was
not example-specific. It is the bridge between astronim and any external
N-body code: a `Placement` is just a strategy for positioning a group's
children, so reading offsets out of a table needs no new node type, no
new mechanics, and no `System` change.

It was sitting in `examples/`, which meant the actual use case (a
REBOUND dump) could not use it without copy-paste.

### The change

New module `src/astronim/placements.py`, exported from the package root.
Two improvements over the example version:

- offsets are coerced with `as_quantity`, so plain numbers work as well
  as table columns,
- a child with no offset is placed at the group's centre rather than
  raising `KeyError`, which makes it easy to add a body later.

Plus the convenience constructor for the common case:

```python
binary = Group.from_table(
    tab,
    {"star": ("star_x", "star_y"), "companion": ("companion_x", "companion_y")},
    name="binary",
)
```

`Group.from_table` imports `TablePlacement` lazily, so `nodes/base.py`
does not gain a dependency on `placements.py` at import time.

### Tests

`tests/test_placements.py` is new (103 lines, 9 tests) and covers both
`TablePlacement` and `Group.from_table`, including the nesting case (a
table-driven group inside another group inherits the parent's position)
and the missing-column error.

---

## Proposal 4: the smaller cleanups

Three items, all small.

### `centre_of_mass` onto `Frame`

Done as part of Proposal 1, because `BarycentreArtist` needed it. The
view keeps a wrapper.

### `Switch` accepts `None` stages

A disruption used to need a sentinel:

```python
# Before
Switch([star, Group((), name="gone")], [t])

# After
Switch([star, None], [t])
```

`None` is replaced by an empty placeholder group named
`f"{name}[{i}]"`, so the unique-name validation still passes.

### `anchor` onto `Camera`

The anchor says how the *camera* should behave, not what the view should
draw, so it belongs on the camera:

```python
# Before
SystemView(system, anchor=True, anchor_ease=0.04)

# After
SystemView(system, camera=Camera(anchor=True, ease=0.04))
```

`SystemView` keeps `anchor`/`anchor_ease` as a shim (defaulting to
`None` rather than `False`, so "not passed" is distinguishable from
"passed as False"), and the tests cover both forms.

### Tests

Four `Switch` tests (including `None` as the *first* stage, for a body
that appears partway through) and four camera tests.

---

## Proposal 5: the `Event` API

### The reasoning

This was the original goal of the session, before the JSON detour. The
motivation is visible in `mass_transfer.py` as it was: the same episode
described in five places.

```python
done = Quantity.ramp(T_START, T_STOP, 0.0, 1.0, ease="smooth")
donor_mass = M_DONOR_0 - M_TRANSFERRED * done
accretor_mass = M_ACCRETOR_0 + M_TRANSFERRED * done
sep = SEP_0 + (SEP_1 - SEP_0) * done
mdot = transfer_rate(system)
# ...and then mdot passed to three artists
```

Five places that all have to agree about the same episode. If any one of
them is edited and the others are not, the animation silently lies.

### The change

An event is a plain Python object that owns one process and supplies
everything that process implies:

```python
transfer = MassTransfer(donor, accretor, start=T_START, stop=T_STOP, amount=0.5, sep=(SEP_0, SEP_1))

binary = OrbitGroup(donor, accretor, sep=transfer.sep, name="binary")
for artist in transfer.artists(...):
    view.add_artist(artist)
```

`MassTransfer` supplies:

| Attribute | What it is |
| --- | --- |
| `.done` | cumulative fraction transferred, 0 → 1 |
| `.rate` | transfer rate, recovered from the donor's mass history |
| `.sep` | separation history, if `sep=(initial, final)` was given |
| `.artists()` | stream, particles and disk, all driven by `.rate` |

The base `Event` class provides the shared shape: `start`, `stop`,
`duration`, `done`, `active_at(t)`, and `window()`.

### A design decision worth recording

The first version of `artists()` took `**kwargs` and passed them to all
three artists, so shared settings only had to be written once. That
broke immediately: `StreamArtist` takes `layers`, `StreamParticlesArtist`
does not, and `AccretionDiskArtist` takes neither `width` nor `taper`.

The fix is three separate keyword dicts:

```python
transfer.artists(
    stream_kwargs=dict(width=0.85, taper=0.6, layers=4, opacity=0.85),
    particle_kwargs=dict(n_particles=36, cycles=10.0, particle_size=0.05, width=0.4, taper=0.6),
    disk_kwargs=dict(opacity=0.95),
)
```

Less pretty, but honest: a shared dict would break again the next time
one artist gained an option the others did not have.

### A naming collision

`mass_transfer.py` had a scene class called `MassTransfer`, which
shadowed the imported event class. Renamed to `MassTransferScene`. Worth
noting because it is the kind of thing that only shows up at runtime,
and the error message (`Scene.__init__() got an unexpected keyword
argument 'start'`) does not point at the cause.

### Verification

The printed mass history is byte-identical to the pre-change version:

```
t=     0 kyr  donor=1.500  accretor=1.000  total=2.500  Ṁ=  +0.00×10⁻⁶ M☉/yr
t=   400 kyr  donor=1.422  accretor=1.078  total=2.500  Ṁ=  -1.41×10⁻⁶ M☉/yr
t=   500 kyr  donor=1.250  accretor=1.250  total=2.500  Ṁ=  -1.87×10⁻⁶ M☉/yr
t=   600 kyr  donor=1.078  accretor=1.422  total=2.500  Ṁ=  -1.41×10⁻⁶ M☉/yr
t=   700 kyr  donor=1.000  accretor=1.500  total=2.500  Ṁ=  -0.00×10⁻⁶ M☉/yr
```

### Tests

`tests/test_events.py` is new (127 lines, 19 tests). The interesting ones:

- `test_conserves_total_mass` — total is 2.5 at every sampled time
- `test_rate_integrates_to_the_amount` — `-∫Ṁ dt = 0.5`, which ties the
  derived rate back to the declared amount
- `test_artists_are_driven_by_the_event_rate` — every artist holds the
  *same* rate object, so they cannot drift apart

---

## What I did not do

### The JSON format

Earlier in the session there was a long detour into designing a JSON
format for the visualisation. It was abandoned, correctly, for two
reasons:

1. **`Quantity` arithmetic destroys provenance.** `a + b` returns
   `Quantity(lambda t: a(t) + b(t))` — an anonymous closure with no
   record of what it was built from. A scene-description format would
   need every operation to keep its operands, which is an invasive
   change to the most-used class in the library.
2. **The node-less artists are decisive.** `StarfieldArtist`,
   `ClockArtist`, `CaptionArtist`, `ShockwaveArtist` and the wavefront
   artists draw things that are not nodes and have no position in the
   tree. Any format that describes the *scene* has to describe them, and
   any format that describes the *system* cannot.

The `Event` API gets the same benefit — one declaration, no duplication
— without a schema in the way. Events are ordinary objects with ordinary
constructors, so they compose with the rest of the library and with each
other.

### `SystemView`'s ten keyword arguments

Friction point 6. `zoom`, `frame`, `margin` and `body_scale` could
collapse into a `Fit` object, but that is cosmetic and would churn every
example for no behavioural gain. Left alone.

---

## Results

| | Before | After |
| --- | --- | --- |
| Tests | 160 | 219 |
| New test files | — | `test_color.py`, `test_placements.py`, `test_events.py` |
| New library modules | — | `placements.py`, `events.py` |
| `ruff check` | clean | clean |
| Examples | 12 | 12, all rendering |

Commits, in order:

```
4b233d0  Add split to OrbitGroup so mass changes move the barycentre, not the bodies
a223adb  Reserve Switch for topology changes; add ColorQuantity.step and .then
257de71  Promote TablePlacement into the library and add Group.from_table
baccd6e  Move the anchor onto Camera, let Switch take None stages
5a75004  Add an Event API and collapse mass_transfer.py onto it
015f52e  Document split, the anchored camera, table-driven groups and events
```

---

## Lessons

**Ease the cause, not the effect.** The anchored camera's first
implementation smoothed the *pan curve*. It never settled, because the
barycentre keeps orbiting — a low-pass filter on a moving target is
always behind it. The fix was to smooth the *masses*: since the
barycentre is a mass-weighted mean, smoothing the mass history smooths
the barycentre itself, and the camera can then track it exactly. This
was the single most useful insight of the session, and it generalises:
when a derived quantity misbehaves, look at what it is derived from.

**A default can be correct and still be wrong.** The live-mass split is
the physically right default. It is also the reason the collapse example
was wrong for two sessions. The fix was not to change the default but to
make the alternative expressible in one parameter.

**Latent bugs hide behind coincidences.** `BarycentreArtist` was correct
for its entire life because two different quantities happened to be
equal. The moment they diverged, the bug appeared — in a place nobody
was looking, because the artist had never been wrong before.

**Test the invariant, not the symptom.** My first `split` test compared
absolute positions and failed, because the bodies are still orbiting.
"Pinned" means the distance from the centre is constant, not that the
position is. Getting the invariant right is most of the work of writing
a good test.

**Shared keyword dicts are a trap.** Passing `**kwargs` to several
constructors looks like it saves repetition, and it does — until the
constructors diverge. Three explicit dicts are uglier and correct.

**A lambda is a code smell in a library.** The `then()` method exists
because the alternative was
`Quantity(lambda t: np.where(t < T_BOOM, curve(t), 0.08))`. That is
unreadable, it loses the name, and it silently recurses if you shadow
the closed-over variable. If you find yourself writing the same lambda
shape twice, it wants to be a method.

# Trail performance

Measurements taken on `examples/evolving_planets_tilted.py` (11 nodes,
5 orbit groups, 32 artists: 10 trails, 5 guides, 6 spheres, 6 labels,
5 barycentres).  All timings are per rendered frame, warmed up, on the
development machine.

## Summary

| | ms/frame | 430 frames |
|---|---|---|
| current | 17.3 | 7.4 s |
| with the three fixes below | 11.1 | 4.8 s |

**1.56x faster, 36% less time.**  Nothing about the visual output
changes: the batched evaluation is bit-exact against the separate
calls, and the guide centre is already the value the frame carries.

## Where the time goes

| component | ms/frame | share |
|---|---|---|
| frame itself (`System.evaluate`) | 0.5 | 3% |
| 10 trails | 7.5 | 44% |
| 5 orbit guides | 4.0 | 23% |
| 6 labels | 3.2 | 19% |
| 6 spheres + 5 barycentres | 1.2 | 7% |
| other | 0.9 | 5% |

The frame is not the problem.  The artists are, and they are slow for
three unrelated reasons.

## Root cause 1: every artist evaluates the system separately

One refresh makes **19–22 `System.evaluate` calls** for **1200–1650
progress points**, when the frame itself needs one point.

`System.evaluate` has a large fixed cost and a small per-point cost:

| points | ms |
|---|---|
| 1 | 0.386 |
| 10 | 0.394 |
| 120 | 0.453 |
| 600 | 0.712 |
| 1200 | 0.957 |
| 2400 | 1.454 |

So ten calls of 120 points cost **4.5 ms**, while one call of 1200
points costs **0.96 ms** — 4.7x less for the same work.  The fixed cost
is the tree walk: `_place` recurses through every node, and each
`PlacementContext.at` is a `dataclasses.replace`, and each
`Quantity.__call__` does an `np.broadcast_to`.  None of that depends on
how many points you ask for.

`evaluate` is elementwise-independent — I verified that concatenating
three separate evaluations gives bit-identical results to one batched
call (`max diff 0.0`).  So batching is exact, not an approximation.

### Fix

Collect every trail's sample grid first, evaluate them in one call, and
slice the results back out:

```python
grids = [np.linspace(s0, s, a.n_points) for a in trails]
fr = system.evaluate(np.concatenate(grids), with_props=False)
offset = 0
for a, ss in zip(trails, grids):
    pts = fr.pos[system.resolve(a.node)][offset : offset + len(ss)]
    offset += len(ss)
```

**Saves 3.5 ms/frame.**  This is the single biggest win.

The natural home for this is `SystemView.refresh`: it already owns the
artist list and the frame, so it can ask each artist for its sample
grid, batch them, and hand the results back.  That needs one new hook
on `Artist` — something like `sample_grid(frame)` returning
`(progress, node)` or `None` — and `TrailArtist.update_from_frame`
would then read precomputed points instead of calling `sample_path`.

## Root cause 2: the orbit guide re-evaluates to find a centre it has

`orbit_curve` ends with:

```python
centre = self.system.evaluate(s).pos[g]
```

That is a full system evaluation, per guide, per frame — 0.51 ms of the
0.58 ms `orbit_curve` costs.  The caller already has the centre: it is
`frame.pos[g]`, and I verified algebraically that the two are identical
for all five nested groups.

`OrbitGuideArtist.update_from_frame` also calls `orbit_state(g, s)`
only to read `["e"]`, which runs a Kepler solve it then throws away.
`elements(g, frame.t)["e"]` gives the same number without the solve.

### Fix

Pass the centre in, and read `e` from `elements`:

```python
def orbit_curve(self, g, s, n=200, centre=None):
    ...
    if centre is None:
        centre = self.system.evaluate(s).pos[g]
```

**Saves 2.5 ms/frame** (0.5 ms per guide).

## Root cause 3: the label re-lays-out its text every frame

`LabelArtist.update_from_frame` has:

```python
size = resolve(self.font_size, frame)
if size != self.text.font_size:
    self.text.font_size = size
```

`resolve` returns a Python `int` (20).  `text.font_size` is a
`np.float64` that manim has round-tripped through a scale factor, so it
is `20.000000000000004`.  `20 != 20.000000000000004`, so **the guard
fires on every label, every frame**, and assigning `font_size` makes
manim re-lay-out the glyphs — 0.13 ms each.

This is a bug, not just a slow path: the intent of the guard is clearly
"only re-lay-out when the size actually changes", and it never once
does what it says.

### Fix

Compare with a tolerance, or store the size the artist last applied:

```python
if not np.isclose(size, self.text.font_size):
    self.text.font_size = size
```

**Saves 0.9 ms/frame** on six labels.  Systems with more labels save
proportionally more.

## What does *not* help

I tested these and they are all dead ends.  Recording them so nobody
re-tries them.

| change | effect |
|---|---|
| `n_points` 120 → 24 | 17.0 → 16.0 ms (and visibly worse) |
| `segments` 8 → 1 | 17.2 → 15.8 ms |
| `n_points` 120 → 30 with refinement | 17.5 → **22.4** ms (worse) |
| lower resolution | no effect at all (see below) |
| caching trail samples between frames | no effect (see below) |

**Resolution is irrelevant.**  At 320x180 the render takes exactly as
long as at 640x360.  Time is proportional to frame count, not pixels.

**Caching between frames is not worth it.**  Consecutive trail windows
overlap almost completely (the window is 0.1–0.85 of the whole
animation, and it shifts by 1/430 per frame), so a cache would hit
~99% of the time.  But the batched evaluation already makes the whole
trail sampling cost 1.3 ms/frame, so the cache would save at most that
much while adding invalidation logic for `sep`, `ecc`, `mass`,
`periapsis`, `phase_jump` and `offset`.  Not worth the complexity.

**Fewer points is not free.**  `sample_path` refines adaptively: it
starts at `n_points` and halves segments where the path turns more than
`turn_tol`.  Starting from fewer points triggers *more* refinement
passes, so it can be slower than starting from more.  On this example
`orbit3` needs 4 passes (120 → 162 points) for most of the animation.

## Suggested order

1. **Label guard** — one line, no API change, 0.9 ms.
2. **Guide centre** — one optional argument, 2.5 ms.
3. **Batched trail sampling** — the real fix, 3.5 ms, needs a new
   `Artist` hook.

The first two are safe and independent.  The third is the one that
changes the artist protocol, so it is worth doing on its own.

## A note on the fixed cost

After all three fixes, 11 ms/frame remains, of which ~1.3 ms is trail
sampling and ~1.5 ms is guides.  The rest is manim drawing and the
frame itself.  The next lever would be reducing the *fixed* cost of
`System.evaluate` (0.39 ms even for one point), since every artist that
still evaluates pays it.  That means looking at `PlacementContext.at`
(one `dataclasses.replace` per node per call) and `Quantity.__call__`
(one `np.broadcast_to` per quantity per call).  Both are cheap
individually and add up across a deep tree.

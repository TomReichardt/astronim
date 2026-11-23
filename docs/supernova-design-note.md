# Design note: mass-loss events (supernovae) in a Kepler animation

**Status: not implemented.** This is a record of a design discussion, kept
because the conclusions were non-obvious and would otherwise have to be
rediscovered. Nothing here is in the codebase.

The question was whether astronim should model a supernova properly — the
companion's orbit genuinely changes when the primary loses most of its mass
in an instant. The answer is that it *can*, cheaply, but that doing so
requires giving up the fixed barycentre, and that is a bigger change than it
sounds.

---

## The constraint that decides everything

An `OrbitGroup` places its children at

```
r_a = C + w_a · rel
r_b = C − w_b · rel
```

with `w_a = m_b/M`, `w_b = m_a/M` and `M = m_a + m_b`. The placement centre
`C` is therefore always the barycentre of the subtree, at every level of
nesting. That invariant is what makes nested systems well behaved, and it is
what the reverted `split` parameter broke (see `api-simplification.md`).

Now step the mass. `rel` is continuous — it comes from the Kepler solve, and
the mean anomaly is an integral, so it does not jump. But `w_a` jumps. Both
bodies therefore move by the *same* vector:

```
Δr_a = Δr_b = (w_a − w_a′) · rel
```

That is a pure translation of the pair. It is equal and opposite to the shift
of the barycentre, which moves to `C + (f′ − f) · rel` where `f = m_a/M` is
the changed child's mass fraction.

So the three properties you would like to keep —

1. positions continuous,
2. barycentre fixed,
3. both orbits Keplerian,

— cannot all hold. A mass step forces a choice. Dropping (3) corrupts the
orbit you are trying to show. Dropping (1) gives a visible teleport. Dropping
(2) is both the least damaging and what the physics actually does, since the
ejecta carry momentum away.

**Conclusion: the barycentre must be allowed to move.**

---

## Why this is not a repeat of `split`

`split` held the bodies still and moved the centre, which distorted the
*internal* geometry of the group. The fix here is the opposite: translate the
whole subtree rigidly. The invariant becomes

```
pos[group] = barycentre(subtree) + offset[group]
```

which is still well behaved. A parent sees the child's centre; the child's
internal geometry is untouched. Offsets accumulate down the tree, so nesting
still works.

---

## The element update, without velocities

The usual recipe is: convert to state vectors, change `μ`, convert back. That
works, but it needs velocities, and velocities in astronim are awkward because
the phase is timed by `M = M₀ + k∫n^γ ds` — with `γ ≠ 1` the motion along the
ellipse is warped, so a finite difference of `rel` is not the true Kepler
velocity.

There is a closed form that needs only masses. Angular momentum is conserved
across an instantaneous mass loss with no kick, and the eccentricity vector
changes only by a term along `r̂`:

```python
p      = a * (1 - e**2)                     # semi-latus rectum before
theta  = w + nu                             # current direction
p_new  = p * M / M_new
e_vec  = (M * e * [cos(w), sin(w)] + dM * [cos(theta), sin(theta)]) / M_new
e_new  = hypot(*e_vec)
w_new  = atan2(e_vec[1], e_vec[0])
nu_new = theta - w_new                      # derived, never computed independently
a_new  = p_new / (1 - e_new**2)             # elliptic only
q_new  = p_new / (1 + e_new)                # periapsis, valid for any e_new
```

`k` and `γ` never enter. A kick would break this, because a kick needs `v`.

Verified numerically:

| case | result |
| --- | --- |
| `e=0.5, ν=90°, M=25, ΔM=5` | `r′ = r` exactly; `p′M′ = pM` exactly (h conserved) |
| `e=0, M=25, ΔM=10` | `e′ = ΔM/M′ = 2/3`, `a′ = aM′/(M−2ΔM) = 3a`, `ω′ = θ` |
| `e=0, M=25, ΔM=13.6` | `e′ = 1.19` — unbound, as expected |
| `e=ΔM/M`, loss at apoapsis | `e′ ≈ 3e−17`, `ω′` garbage, `ν′ = θ − ω′` still exact |

The last row is the only singular case: `e′ → 0` requires `M·e_vec = −ΔM·r̂`,
i.e. a loss at apoapsis of an orbit with `e = ΔM/M`, which circularises it.
`ω′` is meaningless there but `ν′ = θ − ω′` keeps the position continuous
regardless, so the singularity is harmless if `ν′` is always derived that way.

### The circular shortcut

For a circular pre-event orbit the whole thing collapses to

```
e′ = ΔM / M′
a′ = a · M′ / (M − 2ΔM)
ω′ = θ_event          # the current point becomes periapsis
```

This is exact, and it is a reasonable 80% shortcut for the common case. It
degrades gracefully as `e → 0` from above: the old `ω` enters weighted by
`M·e`, so it drops out smoothly.

---

## Offset accumulation

Each ancestor `L` on the path from the changed node to the root gets its own
increment `(f′_L − f_L) · rel_L`, where `f_L` is the mass of the child *on the
path* divided by that group's mass. There is no double counting: a leaf's
total displacement is the sum of the offsets of the groups containing it, and
each level's weight change involves a different `rel`.

A single increment at the leaf cannot work — the changed node's subtree, its
sibling, and the ancestors' other subtrees all need different translations.

Rather than deriving the formulas, the code can do it top-down:

1. Snapshot the position of the child *not* on the path, at every level from
   the root down to the changed binary.
2. Apply the mass step.
3. Going from the root downwards, add `snapshot − new position` of that
   reference to each group's offset.

Top-down order matters so each level uses the already-corrected levels above
it. This is equivalent to the closed form and also covers merges and mass
transfer.

One approximation remains: the inner shift is a real displacement of the inner
group's barycentre, and strictly it should also change the parent's `rel`.
That is `O(a_inner/a_outer)`, so ignoring it is fine for hierarchical systems.

---

## Unbound companions

Detection is cheap: `e′ ≥ 1`, or equivalently `M/a − 2ΔM/r ≤ 0`.

The elliptic solver clips `e` to 0.99, so an unbound companion would silently
render as a very eccentric ellipse. Judged by the outgoing direction
(`cos ν∞ = −1/e′`):

- A clipped near-parabola is acceptable up to about `e′ ≈ 1.4`. At `e′ = 1.19`
  it asymptotes at 180° where the truth is 147° — a moderate difference. Keep
  `q′` exact by setting `a = q′/(1 − 0.99)`.
- A straight line from the pre-event velocity is acceptable above about
  `e′ ≈ 1.4` and improves as `e′` grows, but has no bend at all, so it fails
  near 1.
- Around `e′ = √2` both are off by tens of degrees.

The hyperbolic branch is about as short as the fudge, so it is the better
choice. With `a_h = |a′| = p′/(e′² − 1)`:

```python
n = sqrt(mu_new / a_h**3)              # same k-scaling as the elliptic branch
M = M0_new + k * integral(n, ds)       # M0_new = 0 if the event is at periapsis
# solve  e*sinh(H) - H = M  by Newton:  H -= (e*sinh(H) - H - M) / (e*cosh(H) - 1)
# start at H = asinh(M/e); work with |M| and restore the sign
r = a_h * (e * cosh(H) - 1)
nu = 2 * atan(sqrt((e + 1) / (e - 1)) * tanh(H / 2))
```

At the event, `M0_new` comes from `ν′` via
`tanh(H/2) = √((e′−1)/(e′+1)) · tan(ν′/2)`. Everything else — `ω′`, `q′`, the
offsets — is unchanged.

---

## What implementing this would cost

- An event mechanism that performs the element update at `t_SN`.
- Per-group storage for the post-event `a`, `e`, `ω`, `M₀`.
- A per-group translation offset, added to the placement centre.
- A hyperbolic branch in `solve_kepler` (~15 lines).

`orbit_curve` and `BarycentreArtist` would pick the translation up for free,
since both read `pos[g]`.

**Not implemented, and not currently wanted.** astronim is an animation
library, not a simulation code. The existing behaviour — live-mass split, a
fast but continuous mass ramp, orbit shape held fixed — is the honest
animation, and it keeps the barycentre invariant intact. This note exists so
that if the decision is ever revisited, the four non-obvious results above
(the sign convention, the closed form, the `γ`-independence, and the
`ν′ = θ − ω′` trick) do not have to be re-derived.

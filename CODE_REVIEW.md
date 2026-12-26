# Code review: navette-berreman

- **Date:** 2026-12-24
- **Commit reviewed:** `306bcbe` (branch `main`)
- **Method:** source reading, CodeRadar (smells, dead code, clones, callers), Clippy

> **Status (2026-12-25, branch `dev`):** H1 to H7, M1 to M7 and L3 are fixed
> and tested. Section 11 lists the fixes, the checks and what is still
> open. Sections 2 to 10 describe the code as it was at `306bcbe`.

**Confidence**

- **High:** follows directly from the code, or from a short derivation.
- **Medium:** the code path is clear, but impact or intent needs checking.
- **Suspicion:** plausible, not established.

## 1. Summary

For ordinary dielectric layers the core solver looks sound: the reduced matrix,
eigensolver, Redheffer combination and periodic path all read correctly. The
**full** magneto-electric matrix does not: the first version of this review
missed three wrong indices in it (H5). Other problems are in transmitted power
for unusual exits, chirality conversion, type-5 roughness and Phase 11 helpers.

H5-H7, M7 and M8 are described in section 10.

| ID | Finding | Severity | Confidence |
|----|---------|----------|------------|
| H1 | Slice product multiplied in reverse order | High | High |
| H2 | `T` ignores roughness, and loses stability, with `exit_eps` | High | High |
| H3 | `M_trans` / `J_trans_circ` not meaningful with `exit_eps` | High | High |
| H4 | p-polarised `T` wrong for absorbing exits at an angle | High | High |
| H5 | Three wrong indices in the full magneto-electric matrix | High | High |
| H6 | `dbf_beta_to_kappa` gives the opposite handedness | High | High |
| H7 | Type-5 transmission sign is not Nevot-Croce; docs wrong | High | High |
| M1 | `linear_optics` default units contradict the docs | Medium | High |
| M2 | `fields()` does not count non-finite results as failures | Medium | High |
| M3 | Table materials ignore the `k_data` wavelength grid | Medium | High |
| M4 | `chiral_layer` indices wrong as documented when `mu != 1` | Medium | High |
| M5 | `s_combine` substitutes identity for a singular inverse | Medium | High |
| M6 | Slice product accepts a mismatched `n_slices` | Medium | High |
| M7 | Tilted anisotropic exits give NaN past the critical angle | Medium | High |
| M8 | DBF impedance wrong in notes and test reference | Medium | High |
| L1-L8 | Smaller issues (section 4) | Low | Mixed |
| S1-S4 | Suspicions (section 5) | Unknown | Suspicion |

## 2. High severity: plausible wrong numbers, no warning

### H1. Slice product is multiplied in reverse

**Where:** `src/pybind.rs:1839`, `mueller_from_diff_stack_product_py`

The documented result is `M_total = M_{m-1} ... M_0` (light hits slice 0
first). The loop runs `for s in (0..n_slices).rev()` and computes
`acc = m_s * acc`, so it starts from the last slice and returns
`M_0 * M_1 ... M_{m-1}`.

**Impact:** wrong whenever slices do not commute, such as a twisted staircase.
Identical slices are unaffected.

**Why tests miss it:** the two G17d tests in `tests/test_polarizance.py` check
that results converge or stabilise as slices are added. A reversed product also
does that.

**Fix:** iterate `for s in 0..n_slices`, keep `acc = m * acc`, and correct the
comment.

**Check:** two slices with different `b`/`d` vectors; compare with an explicit
NumPy `M1 @ M0`, and assert that `M0 @ M1` differs.

### H2. `T` ignores roughness with an anisotropic exit

**Where:** `src/transfer.rs:697-703` and `:739-773`; used in `finish` (`:640-650`)

With `exit_eps`, `T` comes from amplitudes extracted from a transfer matrix
built without roughness, even when `R` came from a roughness-dressed scattering
solve. `R` and `T` then describe different stacks. The Python wrapper only
rejects roughness for the transfer method, so nothing blocks this.

The same detour discards the scattering method's stability: in thick absorbing
or evanescent layers, growing exponentials cancel badly in the transfer matrix.

**Fix:** the columns of `jones.trans` are already the exit-mode amplitudes:

```rust
let b = [
    [jones.trans[0][0], jones.trans[1][0]],
    [jones.trans[0][1], jones.trans[1][1]],
];
```

Then drop the `tm_full` argument. This also removes one transfer-matrix build
per point, and unneeded work for isotropic periodic scattering solves.

**Check:**

- Rough interface, `n_exit=1.5` versus `exit_eps=2.25*I`: diagonal `T` must agree.
- The same comparison, smooth, with a layer thick enough to challenge the transfer path.

### H3. `M_trans` and `J_trans_circ` with an anisotropic exit

**Where:** `src/transfer.rs:633` (`finish`), `src/pybind.rs:86` (`from_solve`)

For an anisotropic exit, `J_trans` holds amplitudes in the exit eigenmode basis.
Those depend on each eigenvector's normalisation and phase, which are arbitrary.
Treating them as p/s field components makes `J_trans_circ`, `M_trans` and every
metric derived from `M_trans` arbitrary too. `T` is not affected by this issue.

The layout note in `tests/test_aniso_exit.py` already says the amplitudes depend
on normalisation. The README does not warn users.

**Fix, two steps:**

1. Return NaN for both outputs when `power_method == "flux"`, and document it.
2. Optionally add well-defined outputs, such as transmitted `(Ex, Ey)` at the
   exit plane, computed as `W * J_trans` from the exit eigenvectors.

**Check:** compare `M_trans` for `exit_eps = 2.25*I` with a very weakly
birefringent exit (difference around 1e-4). A physical result changes smoothly;
today I expect a jump.

### H4. p-polarised `T` for absorbing exits

**Where:** `src/transfer.rs:596` (`build_head`), applied in `refl_trans_power` (`:332`)

One factor, `Re(kz_exit / kz_entry)`, is used for both polarisations. From this
code's own half-space vectors, the z-flux is:

- s: `Re(n * cos)`
- p: `Re(conj(n) * cos)`

These match for a real index or at normal incidence, and differ for an absorbing
exit at an angle.

**Worked example (by hand):** air to `n = 1+1i` at 60 degrees gives
`Re(n*cos) = 0.8325` and `Re(conj(n)*cos) = 1.2013`, so reported `T_p` is about
31% too low.

**Fix:** use `flux_out[i] / flux_in[k]` per element, with `i` the output and `k`
the input polarisation. The scalar `factor` field may need documenting as s-only.

This is inherited from pyllama (section 10). If parity is intended, record it as a known
deviation instead. The flux bridge test covers only a lossless exit.

**Check:** `n_exit=1+1j` versus `exit_eps=2j*I` at 60 degrees. Expect `T_p` to
differ by a factor of about 1.443 today and to agree after the fix.

## 3. Medium severity

### M1. `linear_optics` units

**Where:** `navette/berreman.py:508-549`, `src/polarizance.rs:83`, README

The default `length_over_c=1.0` is described as giving per-unit-length values.
The code uses `omega = 2*pi*c0/lambda`, so the result is larger than a per-nm
value by `c0` in nm/s (about 3e17). `bulk_differential` returns per-nm values,
so the README's "same per-unit-length differentials" is not true by default.

**Fix:** keep the default for live parity but correct the docs, or add an explicit
per-nm option using `1/c0`.

**Check:** for a diagonal tensor, `linear_optics(..., length_over_c=1/c0)` against
`bulk_differential`, comparing magnitudes and signs.

### M2. `fields()` hides non-finite results

**Where:** `src/pybind.rs`, `fields_sweep`

Only a `None` result counts as failed. `solve()` also checks every value is
finite (`PointOut::from_solve`); `fields_sweep` does not, so NaN or infinity can
be returned with `n_failed == 0`.

**Fix:** treat a non-finite buffer as a failed point, with the same NaN convention.

### M3. Table `k_data` grid is ignored

**Where:** `navette/berreman_materials.py`, `Table` branch: `_, kv = ...`

If `k_data` uses a different wavelength grid of the same length as `n_data`, its
values are silently placed on the wrong wavelengths. Upstream navette 0.7.7 does
the same, so parity tests will not catch it.

**Fix:** raise `ValueError` if the grids differ, or interpolate `k` onto the `n`
grid. Report it upstream too.

### M4. `chiral_layer` with `mu != 1`

**Where:** `src/berreman.rs:482`, `navette/berreman.py:745`

The mapping sets `eps = n^2` and `mu = mu`, giving indices `n*sqrt(mu) +/- kappa`,
not the documented `n +/- kappa`. The singular point also moves to
`kappa^2 = n^2 * mu`, which the warning threshold ignores.

**Fix:** use `eps = n^2 / mu` if `n` should be the refractive index, or document
`n` as `sqrt(eps)`. This is a design decision.

### M5. Singular inverse replaced by identity

**Where:** `src/transfer.rs:251`, `s_combine`

`mat2_inv(&imp).unwrap_or_else(mat2_iden)` turns a singular case into a finite,
incorrect answer. That contradicts the project's policy of returning NaN and
counting the failure. It should be rare, since it needs a near-exact zero.

**Fix:** return `Option<Mat4>` and propagate `None`.

### M6. Mismatched `n_slices` is accepted

**Where:** `navette/berreman.py:647`

The wrapper documents `b` as `(m, n, 3)` but never checks `m == n_slices`. Shape
`(4, 6, 3)` with `n_slices=6` is regrouped silently.

**Fix:** require `b.shape[0] == n_slices`, or derive it from the shape.

## 4. Low severity

- **L1. Absorption density:** `src/fields.rs:197` omits the term from an
  antisymmetric real part of `eps`, which matters for lossy gyrotropic media.
  Its comment claims gyrotropic correctness. CodeRadar finds no callers.
  Magnetic losses are not covered either.
- **L2. Input checks:** thickness and wavelength are not checked for finite,
  sensible values, so negative thickness is accepted.
- **L3. UBF:** `1.0 / eu` runs before the `eu <= 0` check, so `Eu = 0` raises
  `ZeroDivisionError` instead of the intended `ValueError`.
- **L4. Unknown method codes:** the Rust binding maps them to scattering. The
  Python wrapper validates, so only direct callers are affected.
- **L5. Unchecked lengths:** the Rust sweeps check `eps`, but not
  `rho`/`rhop`/`mu` or the index arrays. A direct call could panic.
- **L6. Non-contiguous arrays:** materials bindings use
  `as_slice().unwrap_or(&[])`, turning an error into an empty input.
- **L7. Magneto-optic exits:** these need a layer with `rho`/`rhop`/`mu`. The
  wrapper could switch to the full path itself.
- **L8. Unneeded `unsafe`:** `vc` in `src/materials.rs` reinterprets a type as
  itself, because `C` is `Complex64`. `ArrayView1::from(xs)` is enough.

## 5. Suspicions to investigate

- **S1. Very strong absorption:** `s_to_next` computes a growing exponential and
  then its reciprocal. Past an exponent of about 709 it overflows and probably
  gives NaN. Computing the decaying exponential directly avoids that. `solve()`
  should flag this as a failure, so it is a range limit, not a silent error.
- **S2. Interior mode sorting:** `build_slayers` ignores `clean == false`, while
  the entry and exit reject it. Smooth results should not depend on the split,
  but roughness factors do, so a rough stack could be affected.
- **S3. Forward/backward test (settled, see M7):** modes are classified by `Re(q) + Im(q) > 0`. A
  mode with negative real and positive imaginary part could be misclassified.
  This matters most for an anisotropic absorbing exit.
- **S4. Complex entry index:** `kx` uses the real part of `n_entry`, while other
  terms use the complex value. Results for an absorbing entry medium look
  inconsistent. Consider rejecting or documenting it.

## 6. Refactoring proposals

CodeRadar reported 157 smells, 10 clone groups and 5 dead-code candidates.

**Worth doing**

1. **Remove `tm_full` from `finish`** as part of H2. Best value: less code, less
   work and one bug fixed.
2. **Group `sweep` inputs.** It has 20 parameters, 191 lines and complexity 18.
   A `GridInputs` struct (wavelengths, angles, indices, exit tensors) could be
   shared with `fields_sweep`. Split into validate, solve and pack steps.
3. **Share validation** between `sweep` and `fields_sweep`, which fixes L5 once.
4. **Share a power function** for `mat4_pow` and `s_pow`, which are exact clones
   apart from the product used. Optional.
5. **Move the slice product into `polarizance.rs`.** It is numerical code inside
   the binding layer, so Rust unit tests cannot easily reach it.
6. **Reuse `mat4_mul`** in place of the local `mat4c_mul` in `polarizance.rs`.

**Leave alone**

- `null_space_basis` (complexity 25) and `eig4` (24): delicate numerical code
  with documented history. Add tests before restructuring.
- Clones among PyO3 material bindings: harmless boilerplate.
- Four dead-code candidates in `berreman.py` (`_assemble`, `_flatten`,
  `_flatten_opt`, `_squeeze`): false positives, called by `solve()`/`fields()`.
- `newton_polish`: genuinely unused, kept as documentation. A comment would do.

**Clippy:** no errors. Warnings are mostly style: index loops, assign operators,
argument counts and doc indentation.

## 7. Tests, docs and repository

- **No CI:** there is no `.github` directory. Start with Rust tests, Clippy and
  the Python tests that need no external checkout.
- **Script-style tests:** several files assert at import time, so failures appear
  as collection errors. Convert them to test functions.
- **External dependencies:** some tests need checkouts set through `B44_DIR`,
  `FULL_BERREMAN_DIR` or `SMATRIX_DIR`. Skip cleanly when these are missing.
- **Broken path:** `test_e2e.py` and `test_full.py` import `ref_pyllama` without
  adding `ref/` to the path. They need it set externally.
- **Weak assertions:** prefer an independent expected value over "converges" or
  "stabilises"; see H1.
- **Tracked caches:** `.coderadar/store/coderadar.db` and `.gossamer_cache/` are
  in git. Use `git rm --cached` and ignore `.gossamer_cache/`.
- **Stale docs:** the README heading "One intentional deviation" covers two, its
  list of exposed functions is outdated, and some files cite navette 0.7.0
  instead of 0.7.7.
- **Namespace overlap:** upstream navette's `__init__.py` has been renamed aside
  in the local environment, apparently again after the 0.7.7 upgrade. A separate
  top-level package name would remove that step.

## 8. Suggested order of work

1. Write the H1-H6 checks and confirm that they fail.
2. Fix H1 and H5 (isolated), then H6.
3. Fix H2, then H4, then H3. All three affect the shared solve path, so run the
   full suite after each. Lossless isotropic results should not change.
4. Fix M2, M5, M6, M7 and M8. Decide H7, M1, M3 and M4.
5. Add CI, then the `sweep` refactor.

## 9. Decisions needed

- **H3:** return NaN, or add a well-defined transmitted-field output?
  (Decided: NaN. A field output can follow under a new name if needed.)
- **H4:** correct the physics, or keep pyllama parity and document it?
  (Decided: corrected, and recorded in the README as a deviation.)
- **M3:** reject mismatched grids, or interpolate?
  (Decided: reject.)
- **M4:** is `n` the refractive index, or `sqrt(eps)`?
  (Decided: the refractive index.)
- **H6:** negate inside the adapters, or document the reversed sign?
  (Decided: negated, see section 11.)
- **H7:** adopt the growing factor with a validity warning, or keep and rename?

## 10. Second pass: deeper findings

This pass covered the remaining tests, the reference scripts and the design
notes. Formulas were re-derived from Maxwell's equations and checked with a
small standalone NumPy script. The script imports no project code, so it checks
the formulas as written in the source, not the compiled solver.

### H5. Three wrong indices in the full magneto-electric matrix

**Where:** `src/berreman.rs`, `berreman_full` (lines 97, 101, 111-114) and
`from_psi_full` (lines 213, 217)

With `D = eps E + rho H` and `B = rhop E + mu H`, eliminating `Ez` and `Hz` gives:

| Place | Code uses | Should be |
|-------|-----------|-----------|
| `a3`, first term | `m[2][1]` | `m[2][0]` |
| `a7`, first term | `r[2][1]` | `r[2][0]` |
| `b[1][0..3]`, last term | `rp[0][2]` | `r[0][2]` |

`a3` and `a7` multiply `Hx`, so they need column 0. Row 1 is `Dx`, whose `Hz`
term comes from `rho`, not `rhop`.

**Evidence:** over 200 random tensor sets, the largest difference from Maxwell's
equations is 0.38 as coded and 4e-16 with the three changes. For a lossless
chiral tensor tilted in the xz plane, the coded matrix breaks flux conservation
by 0.044; the corrected one holds to 2e-18.

**Affected:** layers with an xz component in `rho`/`rhop`, or with `rho[2][2]`
or `rhop[2][2]` combined with unequal zx and zy terms. Tilted anisotropic chiral
or magneto-electric media are the main case.

**Not affected:** ordinary dielectric layers, `chiral_layer`, `twisted_stack`
and `cholesteric_stack`.

**Why tests miss it:** `fb()` in `tests/test_full.py` contains the same three
indices, so solver and reference agree on the same error. Its fixture also has
zeros in every affected slot. The original `full_berreman.py` was not found
locally, so whether the error is inherited is unknown.

**Fix:** change the indices in both functions and in `fb()`. Share one helper for
`a1..a8`. Add a random-tensor test against a direct 2x2 solve for `Ez`, `Hz`.

### H6. `dbf_beta_to_kappa` returns the opposite handedness

**Where:** `navette/berreman.py` (`dbf_beta_to_kappa`, `kappa_to_dbf_beta`),
`CHIRAL_BRIDGE.md` sections 2, 4 and 6

The docstring defines DBF with `exp(-i w t)`. For positive `beta`, those
equations give the larger index to the wave with `Ey/Ex = +i`. The engine's
positive `kappa` gives it to `Ey/Ex = -i`. The magnitude is right, but optical
rotation and circular dichroism get the wrong sign.

**Evidence** (`n = 1.5`, `x = 0.05`): DBF gives 1.5789 for `(1, +i)`; the
engine's mapping gives 1.5752 for `(1, -i)`.

**Why tests miss it:** G16a assumes that engine channel 0 is the DBF `n+` wave.

**Root cause:** the docs say the engine behaves "as if `exp(+i w t)`". It does
not: `Im(n) > 0` absorbs and phases advance as `exp(+i k z)`, so it uses
`exp(-i w t)`. The Task-0 sign flip came from two naming conventions. `(1, -i)`
is right-circular in the optics convention and left-circular in the IEEE one.
`kappa` values from IEEE-convention sources therefore also need a sign change.

**Fix:** negate in both adapters, or state the reversal clearly. Correct the time
convention in the README, `CHIRAL_BRIDGE.md`, the plan and `berreman.rs`. This
relies on the project's own statement of Cho's convention; check the paper.

### H7. Type-5 transmission has the opposite sign to Nevot-Croce

**Where:** `src/roughness.rs:229-240`, `NAVETTE_UPSTREAM_REVIEW.md` F1

The code uses `exp(-(dkz*sigma)^2/2)` and calls it both Nevot-Croce theory and
energy-conserving. Averaging the interface transfer matrix over a Gaussian
height distribution gives `r*exp(-2*k1*k2*sigma^2)` and
`t*exp(+(dkz*sigma)^2/2)`. The transmission exponent is positive, as in upstream.

**Evidence:** energy missing (`1 - R - T`) at one lossless 1.0/2.0 interface, 550 nm:

| Sigma | Current (decaying) | Upstream (growing) |
|-------|--------------------|--------------------|
| 1 nm | +2.3e-4 | -6.8e-8 |
| 5 nm | +5.8e-3 | -4.2e-5 |
| 10 nm | +2.3e-2 | -6.6e-4 |

The growing form conserves energy to first order. The current form does not: it
pairs Nevot-Croce reflection with a Debye-Waller style transmission loss.
Upstream's form has a real limit too, since it creates energy at large sigma or
high contrast. "R + T <= 1" is a sensible preference, but not evidence that F1
is an upstream bug.

**Fix (decision needed):** match upstream and warn outside its valid range, or
keep the current hybrid and stop calling it Nevot-Croce or energy-conserving.
I recommend withdrawing or rewriting F1 before anything is sent upstream.

### F3 report: right mechanism, wrong upstream factor

`F3_RESOLUTION.md` says upstream applies the reflection factor `f` to
transmission. The pinned 0.7.7 crate applies the growing `ga`; `f` on
transmission was the older behaviour. A two-interface model shows the difference:

| Case | Reported | Model: growing `ga` | Model: `f` |
|------|----------|---------------------|------------|
| 632.8 nm, 400 nm film | 6.284e-8 | 6.284e-8 | 1.346e-7 |
| 632.8 nm, 800 nm film | 5.153e-13 | 5.151e-13 | 7.933e-13 |
| 550 nm, 400 nm film | 2.55e-9 | 2.550e-9 | 3.284e-8 |

This removes the report's unexplained factor of about 2, which it put down to
admittance normalisation. Reverberation remains the right explanation. The same
wrong statement appears in the `roughness.rs` header, `tests/test_roughness.py`
and plan section 8.

### M7. Tilted anisotropic exits fail beyond the critical angle

**Where:** `src/berreman.rs:306`. This settles S3.

The `Re(q) + Im(q) > 0` test fails when the optic axis is tilted in the plane of
incidence. For `no=1.5, ne=1.7` tilted 45 degrees, only one mode is classed as
forward at `kx` = 1.595, 1.60 and 1.61. The exit is then rejected, so the point
returns NaN even where `R` is well defined. It is counted in `n_failed`, and needs
an entry index above about 1.59.

**Fix:** classify by the sign of `Im(q)` when it is significant, otherwise by the
sign of the z-flux `Re(Ex*conj(Hy) - Ey*conj(Hx))`.

### M8. DBF impedance is wrong in the notes; an exact mapping exists

**Where:** `CHIRAL_BRIDGE.md` section 4, `tests/test_chiral_models.py` (G16a2)

The notes give the DBF impedance a factor `(1 - x^2)`. The factors cancel, and it
is exactly `sqrt(mu/eps)`. The G16a2 reference uses the wrong value, and its loose
`O(x^2)` tolerance hides it.

A DBF medium is exactly a Pasteur medium with `eps/(1-x^2)`, `mu/(1-x^2)` and
`|kappa| = n*x/(1-x^2)`. Both indices and the impedance then match to rounding,
so the adapter could be exact and G16a2 could use a tight tolerance.

Also, section 5 lists the `kappa_plus` error in index difference as `O(x^3)`. It
is `O(x^2)`, as G16a3 itself shows.

### Updates to earlier findings

- **H4** is inherited: `ref/ref_pyllama.py` uses the same single factor. Its flux
  ratio (1.443) is reconfirmed. No reference case has an absorbing exit.
- **S3** is now M7.

### Test gaps

- **Energy test reports nothing:** in `tests/test_roughness_energy.py`, the
  printed per-code deficit is `tot - min(tot, 1)`, which is about zero whenever the
  test passes. It should be `1 - tot`. The expected deficits are only in comments.
- **Claimed coverage missing:** the "FB-metal" case in `tests/test_materials.py`
  uses `CASES[...] and {...}`, which evaluates to the constant-index material.
- **Hard-coded paths:** `ref/diff_check.py` reads from `/home/claude/ref/`, so the
  Rust-versus-reference comparison cannot run here unmodified.
- **Exact zero:** the F3 test requires `== 0.0` at 1600 nm, which may break on
  another compiler or CPU. Use a small bound.
- **Shared pattern:** H1, H5, H6 and M8 all passed because the expected value
  repeated the code's own assumption. Conservation laws and direct solves of the
  original equations would have caught H5.

### Smaller observations

- `M_trans` has no power factor for isotropic exits either, so `M00` is not `T`
  unless entry and exit match. Worth documenting.
- `mueller_from_diff`, `diff_mueller_matrix` and `polarizance_decompose` document
  `(..., 3)` input but accept only `(3,)` or `(n, 3)`.
- `eig4` checks residuals for clustered eigenvectors but not for single ones.
- `cholesteric_stack` truncates the slice count for non-integer periods.
- `BerremanStack` reads layer roughness at construction, so later edits to a
  layer are ignored.

## 11. Fixes on branch `dev` (2026-12-25)

All failure cases (28, plus 12 for H6 and 13 for H3, H4, M3 and M4) in `tests/test_review_regressions.py`
were run on the unfixed build first and failed, which confirms the findings on the compiled
solver. They pass after the fixes.

| ID | Change |
|----|--------|
| H1 | Slices are multiplied in the documented order |
| H2 | `T` with `exit_eps` uses the solve's own amplitudes; roughness and stability kept |
| H3 | `J_trans_circ` and `M_trans` are NaN with `exit_eps`; not counted in `n_failed` |
| H4 | `T` uses the flux ratio of each polarisation; lossless stacks give R + T = 1 into any exit |
| H5 | Three indices corrected; `a1..a8` now shared by both users |
| H6 | Both converters negated: positive `beta` gives negative `kappa` |
| H7 | Type 5 averages the interface transfer matrix; warning when R + T > 1.01 |
| M1 | Default kept for BerreMueller parity; README gives units, sign and conversion |
| M2 | Non-finite fields count as failed points |
| M3 | `Table` raises `ValueError` if the `n_data` and `k_data` grids differ |
| M4 | `chiral_layer` uses `eps = n^2/mu`, so indices are `n +/- kappa` for any `mu` |
| M5 | A singular Redheffer inverse fails the point |
| M6 | `n_slices` must match the leading axis |
| M7 | Evanescent modes are split by the sign of `Im(q)` |
| L3 | `Eu = 0` raises the intended `ValueError` |

### Found while fixing

- **H5, second error:** `from_psi_full` also had the wrong sign on both `Hx`
  terms, so `Ez` and `Hz` from `fields()` were wrong in media with zx coupling
  even where the matrix was right. Fixed and tested.
- **H5 is inherited:** BerreMueller's `full_berreman.py` has the same three
  indices, plus the known determinant error. It cannot serve as the reference
  for magneto-electric layers; the tests use Maxwell's equations instead.
- **H6, convention check:** the solver was run first. It is `exp(i(kz - wt))` and
  gives `Ey/Ex = -i` the larger index for `kappa > 0`. The reference slab is
  solved numerically from Cho's equations (2), (3) and (6), with no `kappa` or
  index formula. The old converters matched it in size and had the wrong sign.
  Results computed with them have rotation and circular dichroism reversed;
  `kappa` passed directly to `chiral_layer` is unaffected.
- **H7, mode pairing:** the old anisotropic reflection factor paired modes by
  position, so it depended on how modes happened to be sorted. The averaged
  transfer matrix does not. On a tilted biaxial interface at normal incidence its
  energy error scales as sigma^4, against sigma^2 for element-wise factors.
- **M9 (documented, not changed):** `linear_optics` returns `b` and `d` with the
  opposite sign to `mueller_from_diff` and `bulk_differential`, because it keeps
  BerreMueller's `expm(-L D)` convention. Chaining them without negating swaps
  the absorbed polarisation.
- **Scalar wavelength:** `linear_optics(eps, wavelengths_nm=600.0)` raised a
  `TypeError`. Fixed.

### Upstream navette 0.13

Upgraded from 0.7.7 to 0.13.1 on 2026-12-25, and to 0.13.2 on 2026-12-26
(F6/F7 fixed upstream; `cauchy_urbach_nk` and `sellmeier_urbach_nk` now call
`urbach_energy_check` in `src/materials.rs` and return `Result`).

- Roughness codes 0-5 agree on R and T to 1.6e-15 on lossless films, and code 5
  to 1.4e-15 on lossy ones.
- 0.13 limits sigma to half the adjacent film thickness by default. This solver
  does not, so films thinner than 2 sigma give different results.
- **Results changed** for `TaucLorentz`, `CodyLorentz` and `UBF`: 0.13.0 corrects
  their Kramers-Kronig transform. In three examples n moved by up to 0.015 and k
  by up to 0.009. All 23 models match the 0.13.1 wheel to 4.4e-16. Parameters
  fitted with 0.12.3 or earlier need `navette.fit.convert_kk` or a refit.
- **Correction:** an earlier version of this note said `src/materials.rs` needed
  porting because of 22 compile errors. All 22 came from `ndarray` 0.15 against
  navette's 0.16; changing that version was enough.
- The minimum Rust version is now 1.88, as navette requires.

### Still open

M8, L1, L2 and L4 to L8, the refactors, and the CI and test-hygiene items in
section 7. The M3 grid problem was also in navette and is fixed in
0.13.1 (`NAVETTE_UPSTREAM_REVIEW.md`, F5).

- **Upstream `navette` 0.14 check:** when upgrading to `navette` 0.14, re-check
  our implementation in `navette_berreman` (in particular `src/materials.rs`,
  `src/pybind.rs`, and parity pins) against upstream breaking changes — notably
  deferred change B1 (returning `Result` directly from `cauchy_urbach_nk` and
  `sellmeier_urbach_nk`, which allows dropping the manual `urbach_energy_check`
  calls).

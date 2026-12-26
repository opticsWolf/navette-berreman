# Upstream review: `navette` 0.7.0 roughness code paths

Auditor's context: we maintain `navette-berreman`, an independent 4×4
Berreman/Müller solver validated against this crate's `smatrix` engine
(codes 0–4 agree at 2.2e-14 on identical stacks). These findings come from
that validation work. Offered upstream in good faith; severity is judged by
physics impact, not by code quality (the codebase is, notably, honest about
F1 in its own docstrings). **F1 has since been withdrawn: the error was ours.**

- **Scope:** `navette` 0.7.0 from crates.io (source audit) + the PyPI wheel
  0.7.0 (live probing). Re-audited against 0.7.7 (2026-09-18): crate source
  diffed (NC path unchanged), parity tests re-run green, wheel re-probed —
  F1 still present, F2 still present (`SQRT3 = 1.73205080757` confirmed in
  0.7.7's `optics_core.rs:18`); F3 resolved, see its section. Paths below
  are `src/smatrix/…` in the crate and `navette/…` in the wheel.
- **Method:** source read of the `.crate`, direct Rust linkage tests against
  `w_function_inner` / `nevot_croce_factors` (`tests/navette_parity.rs` in
  our repo), and stack-level probing through the wheel (`tests/test_roughness.py`).
- **Out of scope:** the `1/d` determinant typo in `andrewsalij/BerreMueller`
  `full_berreman.py` is a different project, not filed here.
- **Living document (standing rule):** this file is updated as validation
  proceeds — every suspected upstream defect gets an F-numbered entry with
  location, measured evidence, severity, and a suggested fix, plus a line in
  the Changelog below. Findings live here, never only in chat; spec impact
  (if any) is cross-referenced from `IMPLEMENTATION_PLAN.md`, never mixed in.

---

## F1 — WITHDRAWN (2026-12-25): upstream's type-5 transmission factor is right

**Do not file this upstream.** F1 claimed that `ga = exp(+((kz1−kz2)·σ)²/2)`
has the wrong sign. It does not:

- Averaging the interface transfer matrix over Gaussian heights multiplies its
  element `1/t` by `exp(−(Δkz)²σ²/2)`, so `t` itself is multiplied by the
  reciprocal, `exp(+(Δkz)²σ²/2)`. The reflection factor follows from the same
  average as `exp(−2·kz1·kz2·σ²)`.
- Published forms agree: Esashi et al., *OSA Continuum* **4**, 1497 (2021),
  Eq. (1), as quoted in the refloxide theory notes; Sajti & Deák,
  arXiv:2603.06074, Eqs. (61)–(70), for the averaged-matrix derivation.
- F1's decaying factor loses energy at first order in σ² (2.3 % at σ = 10 nm on
  a 1.0/2.0 interface). It is the Debye–Waller factor of types 1–4.

What remains true, and upstream documents it: the model creates energy at large
σ or index contrast. This solver now uses the same factor and warns.
Re-checked against 0.13.0: `nevot_croce_factors` is unchanged.

---

## F2 — Truncated `SQRT3` literal caps code-1 precision (trivial fix)

**FIXED in 0.13.1:** https://github.com/opticsWolf/Navette/pull/15 (2026-12-25).

**Location:** `optics_core.rs:18`: `pub const SQRT3: f64 = 1.73205080757;`
(11 digits; true value 1.7320508075688772…, relative error 7e-13).

**Measured impact:** type-1 form factor differs from full-precision
`sin(q√3)/(q√3)` at ~6e-14 (q = 0.3i; error scales as |q|·|W′|·δs, verified
to 2.5e-12 at q = 3.7+1.2i). This dominates stack-level code-1 parity floor
(~2e-14 on our G5 fixture — the other codes sit at 1e-16–1e-15).

**Suggested fix:** spell the full literal. Zero behavioral risk (monotone
accuracy gain; golden values shift by ≤ 1e-12, inside every published
tolerance in `validation/`).

**Severity: low.** Below all gate thresholds, but it is a free digit of
accuracy and a standing source of confusing parity reports for downstream
validators (like us).

---

## F3 — CLOSED: the lossy type-5 reflection residual

Caused by our own F1 "fix": the wrong transmission factor leaked into R through
reverberation in the film. With F1 withdrawn, R and T agree with upstream to
1.7e-15 on lossy films (`tests/test_roughness.py`). See `F3_RESOLUTION.md`.

---

## Changelog

- 2026-09-16 (P8): file created with F1 (NC transmission sign), F2
  (truncated SQRT3), F3 (open lossy-reflection residual). Repro pins:
  `tests/navette_parity.rs`, `tests/test_roughness.py`,
  `tests/test_roughness_energy.py`.
- 2026-09-16 (P9): F4 (`table_nk` asserts → `PanicException` on malformed
  input; ours raises `ValueError`). Repro: `src/materials.rs` unit test +
  wheel probe in session notes.
- 2026-09-18 (F3): **F3 RESOLVED** — the lossy type-5 reflection residual
  is the F1 transmission fork (our ga vs upstream f-on-t) leaking back into
  R through internal reverberation; proven by the front/exit asymmetry
  (exit-only agrees at 0.0 exactly), the σ² law, and the reverberation kill
  (6.28e-8 → 5.15e-13 → 0.0 at 400/800/1600 nm). Wheel 0.7.7 re-audited:
  crate source still bit-identical to our NC formula (parity tests re-run
  green); wheel bare-interface f exact at 1.7e-16; locally built 0.5.0
  engine reproduces the residual (1.28e-7) — mechanism version-stable.
  Regression pin added (`_f3_thickness_pin` in `tests/test_roughness.py`).
- 2026-09-16 (P10): reviewed, nothing new. The det-typo's chiral consequence
  (live `full_berreman` scales every a_i by det² = (εμ−κ²)² with κ ≠ 0, so it
  can never oracle a chiral stack) is already covered by the §0.5/F1-adjacent
  record and IMPLEMENTATION_PLAN.md §10.1; no new upstream defect filed.

## F4 — `table_nk` panics across PyO3 on malformed input (low, robustness)

**FIXED in 0.13.1:** https://github.com/opticsWolf/Navette/pull/14 (2026-12-25).

**Location:** crate `src/materials/table.rs` (`assert!(grid >= 2)`,
`assert_eq!(grid/n)`, `assert_eq!(grid/k)`); wheel `materials/__init__.py`
passes `n_data`/`k_data` through without length validation.

**Measured:** 1-point grid → `PanicException: table_nk needs at least 2
grid points, got 1`; mismatched k length → `PanicException: assertion
left == right failed: grid/k length mismatch`. A Rust panic crossing the
Python boundary (PyO3 converts to `PanicException`, but the unwinding is
still a library panic on user input — callers catching `ValueError` miss
it, and `except Exception` hygiene varies). Our adapter validates first and
raises `ValueError` (proven in `src/materials.rs::table_validates_instead_of_panicking`).

**Suggested fix:** `Result<Array1, String>` return (like the KK-trio
kernels already use) + Python-side length check in `evaluate`. Zero physics
impact; pure API hygiene.

**Severity: low.** Only reachable with malformed caller input, but panics
in libraries are never correct handling of user error.

## F5 — `Table` ignores the `k_data` wavelength grid (medium, silent)

**FIXED in 0.13.1:** https://github.com/opticsWolf/Navette/pull/14 (2026-12-25). Upstream's docs do say the values are
"paired positionally", so this is documented, but the grid is dropped silently.

`navette.materials.evaluate` unpacks `k_data` as `_, kv` and passes only the
values on, so `k` is evaluated on the `n_data` grid. If the two grids have the
same length but different wavelengths, `k` lands on the wrong wavelengths with
no error. Present in 0.7.7 and 0.13.0 (`materials/__init__.py`).

Example: `n_data` at 400/600/800 nm and `k_data` = 0.3/0.2/0.1 at 500/700/900 nm
gives `k(600) = 0.2`; interpolating on its own grid gives 0.25.

**Suggested fix:** raise `ValueError` when the grids differ, as this package now
does, or interpolate `k` on its own grid.

## F6 — `UBF` with `Eu = 0` raises `ZeroDivisionError` (low)

**FIXED in 0.13.2:** https://github.com/opticsWolf/Navette/pull/17 (2026-12-25).

`_ubf_array` in `materials/__init__.py` computed `1.0 / eu` before the
`eu <= 0` check, so `Eu = 0` missed the intended `ValueError`. Present in 0.13.1;
the Rust evaluator checked first. No wrong numbers.

## F7 — Urbach models accept a negative `Eu` (medium)

**FIXED in 0.13.2:** https://github.com/opticsWolf/Navette/pull/18 (2026-12-25).

`CauchyUrbach`, `SellmeierUrbach` and `CodyLorentz` returned a tail that grew
exponentially below the gap when `Eu < 0`, with no error. In 0.13.1, `CauchyUrbach`
with `Eu = -0.1` and a 400 nm gap gave k = 2156 at 900 nm. Upstream 0.13.2 raises
`ValueError`; `Eu = 0` still means no tail.

**Closed here as well (2026-12-26).** Upgraded to `navette` 0.13.2 (which fixes
`cody_lorentz_nk` directly), and updated `src/materials.rs` so
`cauchy_urbach_nk` and `sellmeier_urbach_nk` call
`navette::materials::common::urbach_energy_check(eu)?` and return
`Result<Vec<C>, String>` (mapped to `ValueError` in `src/pybind.rs`). This also
pre-matches upstream's deferred breaking change B1 for `navette` 0.14.

> **Follow-up for `navette` 0.14:** re-check our implementation in
> `navette_berreman` (especially `src/materials.rs`, `src/pybind.rs`, and
> `tests/navette_parity.rs`) against upstream changes in `navette` 0.14 —
> including deferred breaking change B1 (switching `cauchy_urbach_nk` /
> `sellmeier_urbach_nk` to return `Result` directly and dropping the separate
> `urbach_energy_check` calls).

## Reproducibility

- Crate source: `navette` 0.7.0 from crates.io (static CDN), rustc 1.98.1.
- Wheel: PyPI `navette` 0.7.0 + `scipy`, CPython 3.13 / win_amd64.
- Our pins: `tests/navette_parity.rs` (crate-level, `navette = "0.7"`
  dev-dependency), `tests/test_roughness.py` (wheel-level, codes 0–4 at
  2.2e-14 + code-5 split arms), `tests/test_roughness_energy.py` (R+T ≤ 1).
- 2026-12-25: **F1 WITHDRAWN**, F3 closed with it. Our transmission sign was
  wrong, not upstream's. Audited 0.13.0: Névot–Croce factors and codes 0–4
  unchanged. New there: `roughness_cap` (default 2.0) limits σ to half the
  adjacent film thickness, which this solver does not do.
- 2026-12-25: F2, F4 and F5 are fixed in navette 0.13.1 (PRs #14 and #15),
  checked against the PyPI wheel.
- 2026-12-25: F6 added. It was fixed here as L3 (`CODE_REVIEW.md`) but had not
  been checked upstream, so an earlier "no open finding" entry was wrong.
- 2026-12-25: F7 added (PR #18). Not fixed here yet; two of the three models
  need a change in `src/materials.rs` as well as the upgrade.
- 2026-12-26: F6 and F7 are fixed in navette 0.13.2 (PRs #17 and #18). Upgraded
  `navette` to 0.13.2 and guarded `cauchy_urbach_nk`/`sellmeier_urbach_nk` with
  `urbach_energy_check`; regression tests added in `src/materials.rs` and
  `tests/test_review_regressions.py`.

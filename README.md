# navette-berreman — 4×4 Berreman / Müller solver (Rust + PyO3)

A Rust port of the `pyllama` / `berreman_mueller` 4×4 Berreman–Müller algorithm
for optical birefringent multilayer systems, styled after the existing
`navette-smatrix` crate. The physics core is pure Rust (only `num-complex`, with
a self-contained complex eigensolver — no LAPACK); an optional `python` feature
builds a PyO3 extension module (`navette._berreman`) for use from NumPy.

## Architecture (same split as upstream `navette`)

Every numeric kernel lives in Rust; the Python layer owns only validation,
marshalling and result shaping — the same contract as upstream `navette`'s
`smatrix.py` ("owns no physics"):

| kernel | Rust home | Python role |
|---|---|---|
| Berreman matrices, eigensolver, partial waves | `berreman.rs`, `cmatrix.rs` | — |
| Redheffer SM / TM / EM propagation, periodic power | `transfer.rs`, `expm.rs` | — |
| Route-1 roughness form factors, Route-2 graded profile (erf) | `roughness.rs` | `_norm_rough` validation only |
| internal fields E(z)/H(z), absorption | `fields.rs` | z-array marshalling |
| rotations (Rodrigues/Euler/quat), twist schedule | `rotations.rs` | arg validation |
| materials (23 models + 7 EMA), ε↔n̂ | `materials.rs` (upstream crate) | spec dispatch/defaults (upstream-idiomatic) |
| Mueller suite (DI/D/P/CD/Cloude) | `mueller.rs` | broadcasting loop over flat-16 rows |
| Pasteur mapping κ→(ρ,ρ′) | `berreman::pasteur_tensors` | warning regime + Layer build |
| Rayon (λ, θ) sweeps, NaN policy | `pybind.rs` | dict assembly, squeezing |

Stack *construction* helpers (`twisted_stack`, `grade_interface`,
`graded_stack`, `cholesteric_stack`, `chiral_layer`) stay in Python as
`Layer`-list builders, but their math (rotation schedule, Gaussian-CDF mixing,
Pasteur tensor mapping) is called from Rust — pinned exact by G13f (0.0 vs the
numpy reference).

## What it computes

For a stack of (generally anisotropic, optionally magneto-optic) layers between
two isotropic half-spaces, over a grid of wavelengths × incidence angles:

* complex Jones reflection / transmission matrices in the linear (p, s) basis
  and the circular (L, R) basis (pyllama convention),
* power reflectance / transmittance `R`, `T`,
* 4×4 Müller matrices for reflection and transmission,

via the **scattering-matrix** (Redheffer), **transfer-matrix**, or direct
**exponential-matrix** (`method="exponential"`/`"em"`, == pyllama EM) method —
both validated to agree to machine precision.

## Build

```bash
# pure-Rust core + standalone validation (no Python needed)
cargo test --release
cargo run --release --example validate          # prints JSON for all 5 cases

# the Python extension module (via maturin, using pyproject.toml)
maturin develop --release          # build + install into the active venv
# or build a wheel:
maturin build --release            # -> target/wheels/navette_berreman-*.whl
```

The compiled extension is injected into the `navette` namespace as
`navette._berreman`; `navette/berreman.py` is the thin hand-written wrapper.
After install: `from navette import berreman as bl`.

### Toolchain / version pins

Built and validated with **rustc 1.100.1**, `navette` **0.13.2**, PyO3 **0.29.2**, numpy crate **0.29**,
NumPy 2.x, maturin 1.14 (pinned `>=1.5,<2.0` like upstream), edition 2024,
`abi3-py312` (forward-compatible wheels from 3.12 up). Policy mirrors upstream
`navette`, with one addition:

* **No rust-toolchain.toml, no rustc ceiling** — the crate rides stable, same
  as upstream's release CI (`dtolnay/rust-toolchain@stable`). Latest stable is
  validated by every run of the gate suite. On Windows, avoid rustc 1.101.0: it
  crashes on release builds of the numpy crate 0.28, and 0.29 (used here) is
  untested with it.
* **MSRV floor declared** (`rust-version = "1.88"` in Cargo.toml): set by
  `navette` 0.13, above edition 2024 (1.85) and pyo3/numpy 0.29 (1.83).
* **`Cargo.lock` is committed** — for a cdylib shipped as wheels the lock is
  part of the build contract (upstream commits theirs in the workspace root);
  the full gate suite is the re-audit tripwire when it changes.
* Dependency policy: only `num-complex` (core), the upstream `navette` crate
  + `ndarray` 0.16 (materials adapters; must match the version `navette` uses), and pyo3/numpy/rayon under the
  `python` feature. caret-pinned minors, exact resolution by lock.

## Python API

```python
import numpy as np
from navette import berreman as bl

# a 250 nm rotated-uniaxial slab on glass, swept over wavelengths & angles
eps = bl.rot_z(np.diag([2.25, 2.89, 2.25]).astype(complex), np.radians(35))
stack = bl.BerremanStack(
    layers=[bl.Layer(eps, thickness_nm=250.0)],
    wavelengths_nm=[450, 550, 650],
    angles=[0, 15, 30, 45],            # degrees (angles_in_radians=True to override)
    n_entry=1.0, n_exit=1.5,
    method="scattering",                # or "transfer"
)
out = stack.solve()
# out["R"], out["T"]                 -> [n_wl, n_angle, 2, 2] real (p,s)
# out["J_refl"], out["J_trans"]      -> [n_wl, n_angle, 2, 2] complex
# out["J_refl_circ"], out["J_trans_circ"]
# out["M_refl"], out["M_trans"]      -> [n_wl, n_angle, 4, 4] real
# singleton wavelength / angle axes are squeezed away
```

### Magneto-optic (full Berreman) layers

Supply per-layer magneto-electric (`rho`, `rhop`) and magnetic (`mu`) tensors to
switch the whole stack onto the full Berreman matrix:

```python
bl.Layer(eps, 240.0, rho=rho, rhop=rhop, mu=mu)   # 3×3 complex tensors
```

Helpers: `bl.mueller_from_jones(jones2x2)`, `bl.rot_z(tensor, angle_rad)`
(now Rust-backed), `bl.rot_axis(axis, theta, eps)` (== pyllama `rot_mat`),
`bl.rot_euler(rx, ry, rz, eps)`, `bl.rot_quat(w, x, y, z, eps)`
(scalar-first quat; live parity ~1e-15 in `tests/test_rotations.py`).

### Anisotropic exit half-space

Pass `exit_eps` (a `(3,3)` or `(n_wl,3,3)` tensor, + optional
`exit_rho`/`exit_rhop`/`exit_mu` for magneto-optic exits) to radiate into a
birefringent substrate — ahead of pyllama (scalar exits only), at parity
with Berreman4x4 (whose Jones reflection matches to 7e-16). Amplitude Jones
works in all three methods; transmitted *power* uses Poynting-flux ratios
over the exit eigenmodes (`power_method` reports `"flux"` vs
`"jones_factor"`, and transmitted `T` is diagonal-only: no (p,s)-projected
cross power in a mode-resolved basis). `J_trans` holds exit-eigenmode
amplitudes, whose phase and normalisation are arbitrary, so `J_trans_circ` and
`M_trans` (and any metric derived from it) are **NaN** when `power_method` is
`"flux"`. These NaNs do not count in `n_failed`. For an isotropic exit, use
`n_exit`: it gives every output. `exit_eps` and non-unity `n_exit` are
mutually exclusive. Like B44, there is no scalar power-correction factor for
anisotropic backs — `factor` stays informational.

```python
stack = bl.BerremanStack([bl.Layer(eps_lc, 500.0)], [550.0], [30.0],
                         n_entry=1.0, exit_eps=eps_substrate)
res = stack.solve()  # res["power_method"] == "flux"
```

### Periodic stacks (Bragg fast path)

Pass `periods=N` to repeat the layer list N times without expansion:
identical to `layers * N` (including roughness dressings), with L instead
of N·L eigendecompositions and O(log N) matrix combines. A 40-period DBR
sweep runs ~10× faster at 7e-14 agreement.

```python
dbr = bl.BerremanStack([bl.Layer(epsH, 70.0), bl.Layer(epsL, 90.0)],
                       wavelengths, angles, periods=40)
```

### Internal fields E(z)/H(z)

Full 6-vector per input polarization at arbitrary depths (0 = entry plane,
negatives = entry side). Propagation is always transfer-based (same P/Q as
TM); `periods` expands the cell; roughness needs graded expansion first.
Longitudinal note: Ez/Hz follow the local medium (normal-D continuity ⇒
Ez jumps across interfaces); z == total thickness returns exit-side values,
so absorption integrals must use interior-side limits.

```python
f = stack.fields(np.linspace(-100, 800, 901))
Ep, Hp = f["E_p"], f["H_p"]  # complex [n_wl, n_th, n_z, 3]
```

### Chiral media (Pasteur–Tellegen)

SI definition (e^{−iωt}): `D = εE + iξH`, `B = −iξE + μH` with `ξ = κ/c₀`
(κ dimensionless). Code units carry impedance-scaled H. The engine is
e^{−iωt} as well, but uses the opposite sign of κ: the mapping is
`rho = −iκI₃`, `rhop = +iκI₃`, with eigen-indices `n ± κ` and `n + κ` on the
RCP channel (`Ey/Ex = −i`). `n` is the refractive index: `chiral_layer` sets
`ε = n²/μ`.
Warns for `|κ| ≥ 0.2n`; `κ² = n²` is singular (NaN + `n_failed`).
Normal-incidence Pasteur slab: transmission keeps the one-way chiral phase
(`t_R/L = t₀·e^{±ik₀κd}`), reflection is κ-independent (round-trip
cancellation) and flips helicity — validated analytically to ~1e-14 plus an
independent scipy-expm replication. Cholesteric Bragg stacks via
`cholesteric_stack` match live B44 essentially exactly. Live pyllama can
never oracle chiral stacks (its det typo scales every a_i by det² with
κ ≠ 0) — validation is analytic + B44-structural by design.

```python
slab = bl.chiral_layer(1.5, 0.05, 500.0)
chol = bl.cholesteric_stack(1.5, 1.7, 350.0, 5)  # 48 slices/pitch
```

**Coming from DBF/β or ORD literature?** Bridges (see `CHIRAL_BRIDGE.md`
for the derivations and gate values):

- `dbf_beta_to_kappa(beta, n, wavelength_nm)` — Drude–Born–Fedorov β
  (`D = ε(E+β∇×E)`, e^{−iωt}) → our κ, reproducing the DBF circular
  birefringence `|Δn| = 2|β|k₀n²/(1−β²k₀²n²)` and its handedness exactly.
  **Positive β gives negative κ** (`κ ≈ −βk₀n²`): DBF raises the index of
  `Ey/Ex = +i`, our κ that of `Ey/Ex = −i`. (The sign was wrong before the
  H6 fix, see `CODE_REVIEW.md`.) Off-resonance use only; the mean index
  differs by O(β²). `kappa_to_dbf_beta` inverts.
- `condon_kappa(wavelengths_nm, R, lambda0_nm, gamma)` — Condon's
  single-oscillator chirality dispersion `κ(ω) = ωR/(ω₀²−ω²−iωΓ)`
  (Condon–Altar–Eyring 1937; Lindell 1994 form), returned in our
  normalization (`n± = n±κ`); feeds `kappa_table`/Table interpolation,
  γ>0 gives complex κ for the tensor path.

### Differential Mueller calculus (Brown / POLARIZANCE v2)

Material-level forward model (Phase 11): the *differential Mueller-matrix
formalism* — `dM/dz = H·M`, `M = exp(−absorbance·L)·expm(H·L)` for a
homogeneous element — plus Brown's (1999, DOI 10.1117/12.366361) polarizance
parameters, matched to live BerreMueller's POLARIZANCE model (the SI of
arXiv:2208.14461). Two routes produce the differentials. They use **different
units and signs**: `linear_optics` keeps BerreMueller's raw numbers (per second
by default, for `M = expm(−L·D)`), while `bulk_differential` returns per-nm
values with the sign `mueller_from_diff` expects. For per-nm differentials, use
`bulk_differential`. To convert `linear_optics`, pass `length_over_c=1/299792458e9`
and negate `lb`, `lbp`, `ld` and `ldp`.

```python
lo = bl.linear_optics(eps, wavelengths_nm=WL)   # Route A: live-compatible
     # -> dict(ld, ldp, lb, lbp, absorbance_1, absorbance_2)
     # (live's max-of-two-orientations absorbance hack is NOT applied;
     #  both orientation sums are returned)

bd = bl.bulk_differential(eps, rho, rhop, mu, wavelengths_nm, thickness_nm)
     # Route B: general eigenpath at kx = 0 (chirality/MO/non-diagonal —
     # what live's elementwise sqrt(eps) cannot express)
     # -> dict(b=(n,3), d=(n,3), absorbance=(n,), jones=(n,2,2))

M = bl.mueller_from_diff(bd["b"], bd["d"], bd["absorbance"], L)   # expm path
h = bl.diff_mueller_matrix(b, d)                                 # generator
a = bl.brown_params(r_p, i_p, n_p, L)               # Brown a0..a3 (live forms)
M = bl.mueller_from_diff_stack_product(b, d, abs_, t, n_slices)  # z-resolved
```

Gates G17 (`tests/test_polarizance.py`): Route B expm vs the Jones group
path 1.7e-15; vs the full solver with the per-axis Airy interface correction
9.8e-16; Route A vs live exact to ~2e-16 (transcription-identical formulas);
Brown small-L Taylor structure (SI S10–S11) 1e-15-class; twisted-staircase
Trotter convergence ×4.0 per halving (O(1/n²) midpoint rate).

### Mueller-matrix post-processing

Elementwise over the solved `M_refl`/`M_trans` grids (`(...,4,4)` in,
metrics out; unphysical M00 ≤ 0 maps to NaN):

```python
res = stack.solve()
DI = bl.depolarization_index(res["M_trans"])  # 1 == non-depolarizing
D, P = bl.diattenuation(res["M_trans"]), bl.polarizance(res["M_trans"])
CD = bl.circular_dichroism(res["M_trans"])    # M03/M00, dimensionless
cc = bl.cloude(res["M_trans"])                 # {"lambda": (...,4), "entropy": (...)}
```

The compiled module exposes `solve_grid_simple`, `solve_grid_full`, and
`mueller_from_jones`; the wrapper marshals tensors into the flat `[n_wl ·
n_layers · 18]` (re, im)-pair layout these expect.

### Surface roughness

Two models, both ported from the `smatrix` engine, with the **same integer
codes**:

| code | model                        |
|------|------------------------------|
| 0    | none                         |
| 1    | uniform / box                |
| 2    | two-delta                    |
| 3    | Lorentzian / exponential     |
| 4    | Gaussian (Debye–Waller)      |
| 5    | Névot–Croce: `r·exp(−2·ka·kb·σ²)`, `t·exp(+(Δkz)²σ²/2)`, as in navette |

**Route 1 — specular attenuation (Névot–Croce / W dressing).** A direct
generalization of the smatrix dressing to anisotropic partial waves. For
types 1–4 each element of the interface scattering matrix coupling modes with z-wavevectors
`kz = k₀·q` is multiplied by the height-distribution form factor evaluated at
the wavevector transfer. In the isotropic limit the forward/backward modes are
degenerate, the factor is constant within each reflection/transmission block,
and it reduces **exactly** to the smatrix scalar dressing (`r₁₂·W(2kz₁σ)`,
`r₂₁·W(2kz₂σ)`, `t·W((kz₁−kz₂)σ)`).

**Type 5** instead averages the interface *transfer* matrix over a Gaussian
height distribution, mode by mode
([Sajti & Deák, arXiv:2603.06074](https://arxiv.org/abs/2603.06074), Eq. 62).
For isotropic media this is exactly upstream's Névot–Croce pair of factors.
The transmission factor grows with σ, so R + T exceeds 1 outside the model's
validity range (keep σ below roughly 0.016·λ/Δn for a 1 % error); `solve()`
warns when that happens. Roughness is a
property of an interface; `roughness=(type, σ_nm)` on a `Layer` dresses the
interface at its **front**, and `exit_roughness` dresses the final interface.
Route 1 is a coherent/specular model and is **scattering-method only**.

```python
stack = bl.BerremanStack(
    layers=[bl.Layer(eps1, 120.0, roughness=(bl.ROUGH_NEVOT_CROCE, 8.0)),  # entry|l0
            bl.Layer(eps2,  90.0, roughness=(bl.ROUGH_GAUSSIAN,     5.0))], # l0|l1
    wavelengths_nm=[550.0], angles=[0, 20, 40, 60],
    n_entry=1.0, n_exit=1.5, method="scattering",
    exit_roughness=(bl.ROUGH_GAUSSIAN, 12.0),                               # l1|exit
)
```

Codes are also exposed as `bl.ROUGH_NONE`, `…_UNIFORM`, `…_TWODELTA`,
`…_LORENTZIAN`, `…_GAUSSIAN`, `…_NEVOT_CROCE` (0–5).

> **Anisotropic limits of Route 1.** Codes 0–5 reduce exactly to smatrix for
> isotropic media, and all codes reduce to the smooth result as σ→0. For
> anisotropic media the per-mode factors of types 1–4 are an ansatz with no
> external reference; type 5 follows the published derivation above. Treat
> large-σ results as model-dependent and cross-check against Route 2 (graded
> sublayers, G13e).

> **Difference from navette ≥ 0.12:** upstream caps σ at half the thickness of
> the adjacent films by default (`roughness_cap=2.0`). This solver uses σ as
> given, so results differ for films thinner than 2σ.

**Route 2 — graded effective-medium sublayers.** Replaces a rough interface by
thin homogeneous sublayers whose permittivity **tensor** interpolates between
the two media along the Gaussian volume-fraction profile
`f(z)=½(1+erf(z/(σ√2)))`. It makes no perturbative assumption, handles tensors
directly, and works in **both** methods (each sublayer is an ordinary layer).

```python
graded = bl.graded_stack(base_layers, interface_sigma_nm=[8, 5, 12],
                         n_entry=1.0, n_exit=1.5, n_sublayers=9)
out = bl.BerremanStack(graded, [550.0], [30.0],
                       n_entry=1.0, n_exit=1.5, method="transfer").solve()
# or build a single transition region directly:
subs = bl.grade_interface(eps_a, eps_b, sigma_nm=8.0, n_sublayers=7)
```

Route-2 limitations (each surfaced, none silent):

* Transition sublayers are **non-magnetic** — `rho`/`rhop`/`mu` are dropped
  inside the graded region (`UserWarning` naming the affected layers).
* **Dispersive** `(n_wl,3,3)` eps + roughness is unsupported — `grade_interface`
  raises `ValueError`; build sublayers per wavelength instead.
* Layers thinner than the 3σ shave are **clamped** to 1e-9 nm (`UserWarning`;
  thicken the layer or reduce σ).

### Materials (dispersion → tensors)

`navette.berreman_materials` evaluates 23 of upstream's 26 dispersion models
(Konstant … Roughness, including the Cody/Tauc/UBF KK trio; not the free-form
`PointWise`, `Spline` and `BSplineEps`) through the
`navette` crates.io kernels — same spec vocabulary as upstream
`navette.materials.evaluate`, live parity to rounding
(≤ 4.4e-16) on all of them (`tests/test_materials.py`, needs the navette 0.13
wheel). Named `berreman_materials` (not `materials`)
because the upstream wheel already owns `navette.materials` in the merged
namespace. `evaluate_tensor` builds birefringent `diag(n̂²)` stacks
(isotropic / uniaxial / biaxial + optional `R eps Rᵀ` rotation) for
`bl.Layer`; EMA mixes per axis. As upstream since 0.13.1, malformed `Table`
input and `n_data`/`k_data` on different wavelength grids raise `ValueError`;
as upstream since 0.13.2, `CauchyUrbach`, `SellmeierUrbach` and `CodyLorentz`
reject negative or `NaN` `Eu` with `ValueError` (`Eu = 0` disables the tail).

> **Results changed with navette 0.13:** `TaucLorentz`, `CodyLorentz` and `UBF`
> had a Kramers-Kronig error in every earlier navette release, and so here while
> 0.7.7 was used. n moved by up to 0.015 and k by up to 0.009 in our examples.
> Literature parameters need no change. Parameters **fitted** with navette
> 0.12.3 or earlier absorbed the error: convert them with
> `navette.fit.convert_kk`, or refit.

```python
from navette import berreman_materials as mm
bk7 = {"model": "Sellmeier", "params": {"B1": 1.03961212, ...}}
eps_wl = mm.evaluate_tensor(bk7, wavelengths)  # (n_wl,3,3) diag eps = n̂²
lyr = bl.Layer(eps_wl, 500.0)                  # dispersive Layer: (n_wl,3,3)
out = bl.BerremanStack([lyr], wavelengths, angles).solve()
```


## Conventions (faithful to pyllama)

* Field 4-vector ψ = [Eₓ, H_y, E_y, −Hₓ]; eigenvectors form the columns of `P`,
  propagation `Q = diag(exp(i·k₀·q·d))`.
* `Kx = n_entry·sin θ_in`; `R = |J_refl|²`, `T[i,k] = (F_exit[i]/F_entry[k])·|J_trans[i,k]|²`
  with `F` the z-flux of a unit p or s wave (see the deviations below).
* Circular basis: `J_refl_c = B⁻¹·J_refl·F`, `J_trans_c = F⁻¹·J_trans·F` with
  `F = [[1,1],[−i,i]]`, `B = [[1,1],[i,−i]]`.
* Isotropic layers are routed through the analytic half-space basis to avoid the
  degenerate-eigenvector instability a numerical eig would hit there.

## Intentional deviations from the literal source

`full_berreman.py` writes

```python
d = 1/(eps[2,2]*mu[2,2] - rho[2,2]*rhop[2,2])
a_i = numerator / d          # == numerator * (eps22·mu22 − rho22·rhop22)
```

Taken literally this multiplies by the determinant, and the resulting matrix
does **not** reduce to the reduced ("simple") Berreman matrix when `mu = I`,
`rho = rhop = 0` — contradicting the file's own docstring and the cited
Mazur / Azzam–Bashara derivation. The intended operation is **division by the
determinant**. This port divides by the determinant (`a_i = numerator / det`),
which reproduces the simple matrix exactly in that limit (verified to 1e-16) and
matches the corrected reference for genuine gyrotropic cases (worst error
1.7e-15); see the comment in `src/berreman.rs`.

The same file has three wrong indices, also corrected here: `a3` and `a7`
multiply `Hₓ`, so their first terms need `mu[2,0]` and `rho[2,0]` (the source
has `mu[2,1]`, `rho[2,1]`), and row 1 is `Dₓ`, which couples to `H_z` through
`rho[0,2]` (the source has `rhop[0,2]`). They matter for tilted anisotropic
chiral or magneto-electric layers. `tests/test_review_regressions.py` checks
the result against Maxwell's equations.

**Transmitted power into an absorbing exit.** pyllama scales both polarisations
by `Re(Kz_exit/Kz_entry)`. That is right for s, but p-polarised flux goes as
`Re(n*·cos θ)`, not `Re(n·cos θ)`. This port uses the flux ratio of each
polarisation, so a lossless stack gives `R + T = 1` for any exit index and
`n_exit` agrees with `exit_eps`. Example: into `n_exit = 1+1i` at 60°, pyllama's
`T_p` is 31% too low. Lossless exits and normal incidence are unaffected.

## Validation

* `examples/validate.rs` + `ref/diff_check.py` (against the first-principles
  Maxwell oracle in `tests/_maxwell_oracle.py`): 5 cases (isotropic, uniaxial,
  rotated-uniaxial oblique, two-layer, absorbing) × both methods — worst abs
  error **3.4e-14**; lossless `R+T = 1`.
* `test_e2e.py`: extension + wrapper over a wavelength×angle grid vs the
  Maxwell oracle — worst **8.3e-14**; `Mueller(I) = I`.
* `test_full.py`: full magneto-optic path — exact reduction to the simple path,
  and a gyrotropic case vs the first-principles Maxwell oracle at **1.8e-14**.
* `test_roughness.py`: Route-1 roughness vs the `smatrix` engine on an identical
  isotropic stack — codes 0–5 × four angles, R and T (s and p), worst
  **1.6e-15**, plus code 5 on a lossy film (**1.4e-15**). Measured with navette 0.13.2.
* `test_roughness_energy.py` (G13a): specular energy conservation, all codes ×
  sigmas × angles on lossless stacks (R+T ≤ 1 for codes 0–4; |R+T−1| < 0.5 %
  for code 5 at σ ≤ 2 nm) plus an absorbing arm.
* `test_review_regressions.py`: slice order, full matrix, Névot–Croce and other
  review findings, each against an independent calculation.
* `test_berremueller_oracle.py`: random dielectric stacks against
  [BerreMueller](https://github.com/andrewsalij/BerreMueller) (Jones, R, T,
  circular, Mueller; all three methods). Set `BERREMUELLER_DIR` to its `src`.
* `test_graded.py` (G13b–e): Route-2 σ=0 identity (exact), SM≡TM agreement,
  sublayer convergence (monotone), and Route-1 vs Route-2 cross-check.
  Route 1 reduces to smooth exactly at σ=0 on anisotropic layers.

## License

`navette-berreman` is licensed under the [Mozilla Public License 2.0](LICENSE) (MPL-2.0).

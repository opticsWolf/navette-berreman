// SPDX-License-Identifier: LGPL-3.0-or-later
//! Rust-level parity vs the upstream `navette` crate (crates.io, 0.7.0).
//! Python-level companion: tests/test_roughness.py (G5), tests/test_graded.py.
//!
//! Audit findings pinned here (Phase 8; verified against the 0.7.0 sources in
//! the pre-downloaded .crate, NOT assumed):
//!  * `w_function_inner` (codes 0-4) is formula-identical to ours — asserted.
//!  * `nevot_croce_factors` returns `(f, ga)` with `f = exp(−2·kz1·kz2·σ²)` and
//!    `ga = exp(+(Δkz)²σ²/2)`, applied as `(r·f, t·ga)`. That is the
//!    Névot–Croce result, and the solver's type-5 interface reproduces it for
//!    isotropic media (asserted at stack level below). Unchanged in 0.13.0.

use _berreman::berreman::diag_eps;
use _berreman::cmatrix::{c, C};
use _berreman::roughness::w_function;
use _berreman::transfer::{solve_stack, Geometry, LayerSpec, Method};
use navette::smatrix::optics_core::{nevot_croce_factors, w_function_inner};

fn close(a: C, b: C, tol: f64) -> bool {
    (a - b).norm() <= tol
}

/// §8.12 claim, now executable: our W(q) == upstream `w_function_inner` for
/// codes 0-4, over real, imaginary, complex, tiny (gate-straddling) and
/// large q. The type-1 `|·|<1e-9` gate spelling differs (`abs` vs `norm`)
/// but both are the modulus — straddling values prove it.
#[test]
fn w_parity_with_upstream() {
    let qs = [
        c(0.0, 0.0),
        c(1e-12, 0.0),
        c(5e-10, 0.0), // straddles 1e-9/sqrt(3) type-1 gate
        c(2e-9, 0.0),
        c(0.0, 0.3),
        c(0.46, -0.21),
        c(3.7, 1.2),
        c(20.0, -15.0),
    ];
    for t in 0..5 {
        // Code 1 is constant-limited: upstream hardcodes SQRT3 = 1.73205080757
        // (11 digits; optics_core.rs:18), so its W_1 differs from full-precision
        // evaluation at ~1e-13. Ours uses the full literal (more precise); the
        // Python-level G5 gate (<=1e-9) is unaffected — code 1 dominates its
        // 2.2e-14 worst row for exactly this reason.
        for q in qs {
            let a = w_function(q, t);
            let b = w_function_inner(q, t);
            // Truncation error propagates as |q|·|W'|·δs (δs=1.23e-12);
            // the bound below tracks it with ~5x margin over the grid.
            let tol = if t == 1 {
                2e-12 * (1.0 + q.norm() * (1.0 + b.norm()))
            } else {
                1e-15
            };
            assert!(
                close(a, b, tol),
                "W mismatch code {t} q={q:?}: ours={a:?} upstream={b:?}"
            );
        }
    }
}

/// Type 5 on air | lossy film: the interface amplitudes must equal the smooth
/// ones times upstream's `(f, ga)`. The exit is index-matched to the film, so
/// the only interface is the rough one.
#[test]
fn type5_matches_upstream_nevot_croce() {
    let (wl, sigma) = (550.0, 8.0);
    let k0 = 2.0 * std::f64::consts::PI / wl;
    let n2 = c(2.0, 1.5);
    let e = n2 * n2;
    for theta in [0.0_f64, 0.5, 1.1] {
        let geom = Geometry::isotropic(wl, theta, c(1.0, 0.0), n2, (0, 0.0));
        let solve = |rough: (i32, f64)| {
            let layer = LayerSpec {
                eps: diag_eps(e, e, e),
                thickness_nm: 40.0,
                full: None,
                front_roughness: rough,
            };
            solve_stack(&geom, &[layer], Method::Scattering).unwrap().jones
        };
        let (smooth, rough) = (solve((0, 0.0)), solve((5, sigma)));
        let kx = theta.sin();
        let kz1 = c(k0 * theta.cos(), 0.0);
        let kz2 = (e - c(kx * kx, 0.0)).sqrt() * k0;
        let (f, ga) = nevot_croce_factors(kz1, kz2, sigma);
        for i in 0..2 {
            assert!(close(rough.refl[i][i], smooth.refl[i][i] * f, 1e-15), "r, theta={theta}");
            assert!(close(rough.trans[i][i], smooth.trans[i][i] * ga, 1e-15), "t, theta={theta}");
        }
    }
}

# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MPL-2.0
"""Compare Rust `validate` JSON against the first-principles Maxwell oracle.

Reads the Rust JSON from an optional file path argument or stdin, solves the
same 5 canonical stacks with tests/_maxwell_oracle.py, and compares R, T,
J_refl, J_trans and J_refl_c for both methods (SM + TM).  Jones matrices are
compared up to a global phase per matrix (physically irrelevant); R and T are
compared directly.  Reports max abs error per field and an overall PASS/FAIL.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "tests")))
from _maxwell_oracle import canonical_cases, reference_solve  # noqa: E402

ATOL = 1e-6
RTOL = 1e-5


def to_c(m):
    return np.array([[complex(v[0], v[1]) for v in row] for row in m])


def to_r(m):
    return np.array(m, dtype=float)


def cmp_complex_upto_phase(a, b):
    """Max abs diff allowing one global phase between the two 2x2 matrices."""
    a = a.flatten()
    b = b.flatten()
    # pick the largest-magnitude reference entry to fix the phase
    k = int(np.argmax(np.abs(b)))
    if np.abs(b[k]) < 1e-12 or np.abs(a[k]) < 1e-12:
        # near-zero matrix; just compare directly and via -1
        d1 = np.max(np.abs(a - b))
        d2 = np.max(np.abs(a + b))
        return min(d1, d2)
    phase = (b[k] / a[k])
    phase = phase / abs(phase)
    return np.max(np.abs(a * phase - b))


if len(sys.argv) > 1:
    with open(sys.argv[1], encoding="utf-8") as fh:
        rust = json.load(fh)
else:
    rust = json.load(sys.stdin)

ref_cases = canonical_cases()
ref_out = {}
for name, layers, n_entry, n_exit, wl, theta in ref_cases:
    r = reference_solve(layers, n_entry, n_exit, wl, theta)
    ref_out[name] = {method: r for method in ("SM", "TM")}

worst = 0.0
worst_by_field = {}
fails = []
for name, *_ in ref_cases:
    if name not in rust:
        fails.append(f"{name}: missing from Rust JSON")
        continue
    for method in ("SM", "TM"):
        r = ref_out[name][method]
        try:
            u = rust[name][method]
        except KeyError:
            fails.append(f"{name}/{method}: missing from Rust JSON")
            continue
        # R, T compared directly
        for fld in ("R", "T"):
            d = float(np.max(np.abs(to_r(u[fld]) - np.asarray(r[fld], float))))
            tol = ATOL + RTOL * float(np.max(np.abs(np.asarray(r[fld], float))))
            worst = max(worst, d)
            worst_by_field[fld] = max(worst_by_field.get(fld, 0.0), d)
            if d > tol:
                fails.append(f"{name}/{method}/{fld}: max|Δ|={d:.3e} (tol {tol:.1e})")
        # Jones (refl/trans/refl_c) up to global phase
        for rust_fld, ref_fld in (("J_refl", "J_refl"),
                                  ("J_trans", "J_trans"),
                                  ("J_refl_c", "J_refl_circ")):
            rc = np.asarray(r[ref_fld], complex)
            d = float(cmp_complex_upto_phase(to_c(u[rust_fld]), rc))
            tol = ATOL + RTOL * float(np.max(np.abs(rc)))
            worst = max(worst, d)
            worst_by_field[rust_fld] = max(worst_by_field.get(rust_fld, 0.0), d)
            if d > tol:
                fails.append(f"{name}/{method}/{rust_fld}: max|Δ|={d:.3e} (tol {tol:.1e})")

print(f"worst abs error across all fields: {worst:.3e}")
print("worst by field: " + ", ".join(
    f"{k}={worst_by_field.get(k, 0.0):.3e}"
    for k in ("R", "T", "J_refl", "J_trans", "J_refl_c")))
if fails:
    print(f"\n{len(fails)} FIELD(S) FAILED:")
    for f in fails:
        print("  " + f)
    sys.exit(1)
else:
    print("\nALL CASES PASS (SM + TM): J_refl, J_trans, J_refl_c, R, T")

# physical sanity: R+T per input polarization for lossless cases
print("\nphysical check (sum of R column + T column per input pol, lossless cases):")
for name, *_ in ref_cases:
    if "absorbing" in name:
        continue
    R = np.asarray(ref_out[name]["SM"]["R"], float)
    T = np.asarray(ref_out[name]["SM"]["T"], float)
    tot = (R + T).sum(axis=0)  # per input polarization column
    print(f"  {name:24s} R+T per in-pol = [{tot[0]:.6f}, {tot[1]:.6f}]")

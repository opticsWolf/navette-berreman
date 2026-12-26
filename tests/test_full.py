# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MPL-2.0
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # tests dir
"""Validate the FULL magneto-optic Berreman path.

(1) Reduction: with rho = rho' = 0 and mu = I the full path must equal the
    reduced ("simple") path.
(2) Correctness: compare the full solve against the first-principles Maxwell
    oracle in tests/_maxwell_oracle.py (no third-party reference needed).
"""
import numpy as np

from navette import berreman as bl
import _maxwell_oracle as oracle


# ── (1) reduction check ─────────────────────────────────────────────────────
eps = bl.rot_z(np.diag([2.25, 2.89, 2.4]).astype(complex), np.radians(30.0))
I3 = np.eye(3, dtype=complex)
Z3 = np.zeros((3, 3), dtype=complex)

simple = bl.BerremanStack([bl.Layer(eps, 240.0)], [550.0], [25.0],
                          n_entry=1.0, n_exit=1.0, method="scattering").solve()
full_red = bl.BerremanStack([bl.Layer(eps, 240.0, rho=Z3, rhop=Z3, mu=I3)],
                            [550.0], [25.0], n_entry=1.0, n_exit=1.0,
                            method="scattering").solve()
red_err = max(np.max(np.abs(simple["R"] - full_red["R"])),
              np.max(np.abs(simple["T"] - full_red["T"])))
print(f"(1) full(rho=0,mu=I) vs simple, max|dR,dT| = {red_err:.3e}")

# ── (2) genuine magneto-optic correctness ───────────────────────────────────
# gyrotropic antisymmetric magneto-electric coupling + anisotropic mu
g = 0.03
rho = np.array([[0, 1j * g, 0], [-1j * g, 0, 0.5j * g], [0, -0.5j * g, 0]], dtype=complex)
rhop = -rho.conj().T * 0.8
mu = np.diag([1.05, 1.0, 0.98]).astype(complex)

worst = 0.0
ref = oracle.reference_solve([(eps, rho, rhop, mu, 240.0)], 1.0, 1.3,
                             600.0, np.radians(35.0))
for method in ("scattering", "transfer"):
    res = bl.BerremanStack([bl.Layer(eps, 240.0, rho=rho, rhop=rhop, mu=mu)],
                           [600.0], [35.0], n_entry=1.0, n_exit=1.3,
                           method=method).solve()
    worst = max(worst, np.max(np.abs(res["R"] - ref["R"])),
                np.max(np.abs(res["T"] - ref["T"])))
    for fld in ("J_refl", "J_trans"):
        a = res[fld].flatten()
        b = ref[fld].flatten()
        k = int(np.argmax(np.abs(b))); ph = b[k] / a[k]; ph /= abs(ph)
        worst = max(worst, np.max(np.abs(a * ph - b)))

print(f"(2) full magneto-optic vs Maxwell oracle, worst abs error = {worst:.3e}")
assert red_err < 1e-12 and worst < 1e-6
print("\nFULL-PATH PASS")

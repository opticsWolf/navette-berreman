# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MPL-2.0
"""Gate G13a: specular energy for Route-1 roughness (no smatrix needed).

Lossless stack, codes 0-4: R+T <= 1 for every sigma and angle (the deficit is
unmodelled diffuse scatter). Code 5 (Nevot-Croce) conserves R+T only to first
order in sigma^2 and creates energy beyond that, so it is held to a tight bound
inside its validity range (small sigma) instead.
"""
import numpy as np

from navette import berreman as bl

n_entry, n_exit, n1, n2 = 1.0, 1.5, 2.0, 1.8
t1, t2, wl = 120.0, 90.0, 550.0
SIGMAS = [0.0, 1.0, 2.0, 5.0, 10.0, 20.0]
ANGLES = [0.0, 20.0, 40.0, 60.0]


def col_totals(R, T):
    R, T = np.asarray(R), np.asarray(T)
    return np.array([R[0, j] + R[1, j] + T[0, j] + T[1, j] for j in (0, 1)])


NC_SIGMA_MAX, NC_TOL = 2.0, 5e-3

deficit = {}
for rtype in range(6):
    lo, hi = np.inf, -np.inf
    for sig in SIGMAS:
        if rtype == 5 and sig > NC_SIGMA_MAX:
            continue
        layers = [bl.Layer(np.diag([n1**2]*3).astype(complex), t1, roughness=(rtype, sig)),
                  bl.Layer(np.diag([n2**2]*3).astype(complex), t2, roughness=(rtype, sig))]
        for ang in ANGLES:
            r = bl.BerremanStack(layers, [wl], [ang], n_entry=n_entry, n_exit=n_exit,
                                 method="scattering",
                                 exit_roughness=(rtype, sig)).solve()
            assert r["n_failed"] == 0
            tot = col_totals(r["R"], r["T"])
            lo, hi = min(lo, tot.min()), max(hi, tot.max())
            if rtype == 5:
                assert np.all(np.abs(tot - 1) < NC_TOL), \
                    f"code 5 sigma={sig} ang={ang}: R+T={tot}"
            else:
                assert np.all(tot >= -1e-9) and np.all(tot <= 1 + 1e-9), \
                    f"code {rtype} sigma={sig} ang={ang}: R+T={tot} violates energy"
    deficit[rtype] = 1 - lo
    print(f"code {rtype}: R+T in [{lo:.6f}, {hi:.6f}]")
assert abs(deficit[0]) < 1e-12
assert all(deficit[k] > 1e-3 for k in (1, 2, 3, 4)), deficit  # dressing is active
print("ENERGY PASS (lossless arm)")


# --- absorbing arm (same file, second half) ---
print("--- absorbing arm ---")
eps_abs = bl.rot_z(np.diag([2.25 + 0.1j, 2.89 + 0.05j, 2.25 + 0.1j]).astype(complex),
                   np.radians(30.0))
for ang in [0.0, 30.0, 60.0]:
    layers = [bl.Layer(eps_abs, 250.0, roughness=(4, 10.0))]
    r = bl.BerremanStack(layers, [wl], [ang], n_entry=n_entry, n_exit=n_exit,
                         method="scattering",
                         exit_roughness=(4, 10.0)).solve()
    assert r["n_failed"] == 0
    tot = col_totals(r["R"], r["T"])
    # absorption only removes energy; roughness must never create it
    assert np.all(tot <= 1 + 1e-9), f"absorbing code-4 ang={ang}: R+T={tot} > 1"
    print(f"absorbing code-4 ang={ang}: R+T={tot} OK")
print("ENERGY PASS (absorbing arm)")

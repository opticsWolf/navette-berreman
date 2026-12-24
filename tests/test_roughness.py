# SPDX-License-Identifier: LGPL-3.0-or-later
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # ref_pyllama.py
# NOTE: requires the smatrix extension (_smatrix.so + smatrix.py) importable.
sys.path.insert(0, os.environ.get("SMATRIX_DIR", "."))
"""Validate Route-1 roughness against the smatrix engine in the isotropic limit.

Identical isotropic stack (air / film1 / film2 / glass) is solved by both the
4x4 loom_berreman solver (with isotropic layers + Route-1 roughness dressing)
and the smatrix scattering engine.

All codes 0-5 must agree on R and T (s and p) at every angle, on a lossless
two-film stack and on a lossy film. Code 5 (Nevot-Croce) used to diverge on
transmission by design; that was a sign error on our side (CODE_REVIEW.md, H7).

navette >= 0.12 caps sigma at half the thickness of the adjacent films
(`roughness_cap`). This solver does not, so the cap is turned off here.

Interface mapping (loom interface k  <->  smatrix index k+1):
  entry|l0 = smatrix[1], l0|l1 = smatrix[2], l1|exit = smatrix[3]; smatrix[0]
  (ambient) is unused.
"""
import inspect
import sys
import numpy as np

from navette import berreman as bl
import navette as _nv_top
# Guard: the local `navette` directory must win the top-level name (it is a
# namespace portion merged with the upstream wheel — see note below). If a
# reinstall of the upstream wheel restores its __init__.py, the wheel shadows
# us and this fails loudly instead of testing the wrong code.
assert any("navette_berreman" in p for p in _nv_top.__path__), \
    f"local navette shadowed by {_nv_top.__path__}: re-apply the G5 note"
try:
    import smatrix as sm  # legacy standalone layout (SMATRIX_DIR checkout)
except ImportError:  # PyPI navette>=0.7: engine lives at navette.smatrix.
    # NOTE (namespace merge): the upstream wheel (site-packages/navette, WITH
    # __init__.py) would shadow this repo's namespace-only navette/ dir, so
    # its __init__.py is renamed to __init__.py.disabled_by_navette_berreman_*
    # (reversible; re-apply after any wheel reinstall/upgrade). Both portions
    # then merge: navette.berreman (local) + navette.smatrix/.materials (wheel).
    from navette.smatrix import smatrix as sm


def scatter_matrix(idx, thick, wavelength, angle, rtypes, rvals):
    """ScatterMatrix across the upstream API change (angles -> angles_deg)."""
    par = inspect.signature(sm.ScatterMatrix.__init__).parameters
    kw = {"angles_deg" if "angles_deg" in par else "angles": [angle]}
    if "roughness_cap" in par:
        kw["roughness_cap"] = 0.0
    return sm.ScatterMatrix(idx, thick, wavelengths=[wavelength],
                            roughness_types=rtypes, roughness_values=rvals, **kw)

# stack
n_entry, n_exit = 1.0, 1.5
n1, n2 = 2.0, 1.8
t1, t2 = 120.0, 90.0
wl = 550.0
sig = [8.0, 5.0, 12.0]   # sigma_nm for [entry|l0, l0|l1, l1|exit], all >= 5 nm
angles = [0.0, 20.0, 40.0, 60.0]

ROUGH = {0: "none", 1: "uniform", 2: "two-delta", 3: "Lorentzian",
         4: "Gaussian", 5: "Nevot-Croce"}


def loom_RT(rtype, ang):
    eps1 = np.diag([n1 ** 2] * 3).astype(complex)
    eps2 = np.diag([n2 ** 2] * 3).astype(complex)
    layers = [
        bl.Layer(eps1, t1, roughness=(rtype, sig[0])),   # front = entry|l0
        bl.Layer(eps2, t2, roughness=(rtype, sig[1])),   # front = l0|l1
    ]
    stack = bl.BerremanStack(layers, [wl], [ang], n_entry=n_entry, n_exit=n_exit,
                             method="scattering", exit_roughness=(rtype, sig[2]))
    r = stack.solve()
    # R[p,s] diagonal: [0,0]=pp, [1,1]=ss
    return (r["R"][0, 0].real, r["R"][1, 1].real,
            r["T"][0, 0].real, r["T"][1, 1].real)


def smatrix_RT(rtype, ang):
    idx = np.array([n_entry, n1, n2, n_exit], dtype=complex)
    thick = [0.0, t1, t2, 0.0]
    rtypes = [0, rtype, rtype, rtype]            # [ambient, entry|l0, l0|l1, l1|exit]
    rvals = [0.0, sig[0], sig[1], sig[2]]
    S = scatter_matrix(idx, thick, wl, ang, rtypes, rvals)
    o = S.reflectance_transmittance("u")
    f = lambda x: float(np.asarray(x).ravel()[0])
    return f(o["Rp"]), f(o["Rs"]), f(o["Tp"]), f(o["Ts"])


print(f"{'type':<12}{'angle':>6}   {'max|dR|':>10} {'max|dT|':>10}")
worst_overall = 0.0
for rtype in range(6):
    worst_t = 0.0
    for ang in angles:
        lp, ls, ltp, lts = loom_RT(rtype, ang)
        sp, ss, stp, sts = smatrix_RT(rtype, ang)
        dR = max(abs(lp - sp), abs(ls - ss))
        dT = max(abs(ltp - stp), abs(lts - sts))
        worst_t = max(worst_t, dR, dT)
        worst_overall = max(worst_overall, dR, dT)
        print(f"{ROUGH[rtype]:<12}{ang:>6.0f}   {dR:>10.2e} {dT:>10.2e}")
    print(f"  -> {ROUGH[rtype]} worst = {worst_t:.2e}")

print(f"\nWORST (all codes and angles): {worst_overall:.3e}")
assert worst_overall < 1e-9, "roughness mismatch vs smatrix"

# Lossy film: complex kz, and reverberation feeds transmission back into R.
# Any error in the type-5 transmission factor shows up here in R as well.
worst_lossy = 0.0
for d in (30.0, 400.0):
    for ang in angles:
        eps_loss = np.diag([(2.0 + 0.3j) ** 2] * 3).astype(complex)
        r = bl.BerremanStack([bl.Layer(eps_loss, d, roughness=(5, 8.0))], [wl], [ang],
                             n_entry=1.0, n_exit=1.5, method="scattering",
                             exit_roughness=(5, 12.0)).solve()
        S = scatter_matrix(np.array([1.0, 2.0 + 0.3j, 1.5], dtype=complex),
                           [0.0, d, 0.0], wl, ang, [0, 5, 5], [0.0, 8.0, 12.0])
        o = S.reflectance_transmittance("u")
        for key, k in (("R", 0), ("T", 0), ("R", 1), ("T", 1)):
            theirs = float(np.asarray(o[key + "ps"[k]]).ravel()[0])
            worst_lossy = max(worst_lossy, abs(r[key][k, k].real - theirs))
print(f"CODE 5 LOSSY FILM WORST: {worst_lossy:.3e}")
assert worst_lossy < 1e-12, "code-5 mismatch vs smatrix on a lossy film"
print("ROUTE-1 ROUGHNESS CODES 0-5 MATCH SMATRIX")

# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MPL-2.0
"""First-principles Maxwell oracle for 4x4 Berreman solves.

Every quantity here is derived directly from Maxwell's equations (solving the
longitudinal D_z / B_z equations numerically and using a matrix exponential),
with no copied reference-solver code. Shared by the regression tests,
the full magneto-optic check, the EM gate, and ref/diff_check.py.
"""
import numpy as np

I3 = np.eye(3, dtype=complex)
Z3 = np.zeros((3, 3), dtype=complex)

# Linear -> circular basis matrices used throughout the suite.
F_CIRC = np.array([[1, 1], [-1j, 1j]], dtype=complex)
B_CIRC = np.array([[1, 1], [1j, -1j]], dtype=complex)


def expm(a):
    """Scaling-and-squaring Taylor exponential (small matrices only)."""
    a = np.asarray(a, dtype=complex)
    s = max(0, int(np.ceil(np.log2(max(np.abs(a).sum(axis=1).max(), 1e-16)))) + 4)
    x = a / 2.0**s
    out = term = np.eye(a.shape[0], dtype=complex)
    for k in range(1, 20):
        term = term @ x / k
        out = out + term
    for _ in range(s):
        out = out @ out
    return out


def maxwell_delta(eps, rho, rhop, mu, kx):
    """d(psi)/d(i k0 z) = Delta psi, psi = (Ex, Hy, Ey, -Hx), from

        curl E = i k0 B,  curl H = -i k0 D,  D = eps E + rho H,  B = rhop E + mu H

    by solving the two longitudinal equations (Dz = -kx Hy, Bz = kx Ey)
    numerically for each unit tangential field, instead of expanding them."""
    out = np.zeros((4, 4), complex)
    lhs = np.array([[eps[2, 2], rho[2, 2]], [rhop[2, 2], mu[2, 2]]])
    for col in range(4):
        psi = np.zeros(4, complex)
        psi[col] = 1.0
        e = np.array([psi[0], psi[2], 0.0], complex)
        h = np.array([-psi[3], psi[1], 0.0], complex)
        e[2], h[2] = np.linalg.solve(lhs, [
            -kx * h[1] - eps[2] @ e - rho[2] @ h,
            kx * e[1] - rhop[2] @ e - mu[2] @ h,
        ])
        d, b = eps @ e + rho @ h, rhop @ e + mu @ h
        out[:, col] = [b[1] + kx * e[2], d[0], -b[0], d[1] - kx * h[2]]
    return out


def half_space(n, kx):
    """Columns: p-forward, s-forward, p-backward, s-backward."""
    cos = np.sqrt(1 - (kx / n) ** 2 + 0j)
    return np.array([[cos, 0, cos, 0], [n, 0, -n, 0],
                     [0, 1, 0, 1], [0, n * cos, 0, -n * cos]], complex)


def reference_jones(layers, wl, kx, n_in, n_out):
    """(J_refl, J_trans) for [(eps, rho, rhop, mu, d), ...] via expm(Delta)."""
    k0 = 2 * np.pi / wl
    m = half_space(n_in, kx)
    for eps, rho, rhop, mu, d in layers:
        m = expm(1j * k0 * d * maxwell_delta(eps, rho, rhop, mu, kx)) @ m
    m = np.linalg.solve(half_space(n_out, kx), m)
    refl = -np.linalg.solve(m[2:, 2:], m[2:, :2])
    return refl, m[:2, :2] + m[:2, 2:] @ refl


def _full_layers(layers):
    """Normalize (eps, d) / (eps, rho, rhop, mu, d) / Layer inputs."""
    out = []
    for layer in layers:
        if hasattr(layer, "eps") and hasattr(layer, "thickness_nm"):
            eps = layer.eps
            rho = getattr(layer, "rho", None)
            rhop = getattr(layer, "rhop", None)
            mu = getattr(layer, "mu", None)
            d = layer.thickness_nm
        else:
            layer = tuple(layer)
            if len(layer) == 2:
                (eps, d) = layer
                rho = rhop = mu = None
            elif len(layer) == 5:
                eps, rho, rhop, mu, d = layer
            else:
                raise ValueError(f"layer spec must be (eps, d) or "
                                 f"(eps, rho, rhop, mu, d), got len {len(layer)}")
        eps = np.asarray(eps, dtype=complex)
        rho = Z3 if rho is None else np.asarray(rho, dtype=complex)
        rhop = Z3 if rhop is None else np.asarray(rhop, dtype=complex)
        mu = I3 if mu is None else np.asarray(mu, dtype=complex)
        out.append((eps, rho, rhop, mu, float(d)))
    return out


def _fluxes(n, kx):
    """Forward z-Poynting factors for the (p, s) modes in a medium of index n.

    For psi = (Ex, Hy, Ey, -Hx): p carries Re(Ex Hy*) = Re(conj(n) cos),
    s carries Re(Ey (-Hx)*) = Re(n cos)."""
    cos = np.sqrt(1 - (kx / n) ** 2 + 0j)
    return np.array([np.real(np.conj(n) * cos), np.real(n * cos)])


def reference_solve(layers, n_entry, n_exit, wl_nm, theta_rad):
    """Solve a stack against the first-principles Maxwell oracle.

    Returns J_refl, J_trans (complex 2x2, p/s basis), R and T (2x2 real power
    coefficients, exact p/s flux ratios), and the circular-basis Jones
    matrices J_refl_circ = inv(B) J_refl F, J_trans_circ = inv(F) J_trans F.
    """
    n_entry = complex(n_entry)
    n_exit = complex(n_exit)
    full = _full_layers(layers)
    kx = n_entry * np.sin(theta_rad)
    J_refl, J_trans = reference_jones(full, wl_nm, kx, n_entry, n_exit)

    entry_flux = _fluxes(n_entry, kx)
    exit_flux = _fluxes(n_exit, kx)
    R = np.abs(J_refl) ** 2 * (entry_flux[:, None] / entry_flux[None, :])
    T = np.abs(J_trans) ** 2 * (exit_flux[:, None] / entry_flux[None, :])

    J_refl_circ = np.linalg.inv(B_CIRC) @ J_refl @ F_CIRC
    J_trans_circ = np.linalg.inv(F_CIRC) @ J_trans @ F_CIRC
    return {
        "J_refl": J_refl,
        "J_trans": J_trans,
        "R": R,
        "T": T,
        "J_refl_circ": J_refl_circ,
        "J_trans_circ": J_trans_circ,
    }


def _rot_z(eps, angle):
    cphi, sphi = np.cos(angle), np.sin(angle)
    rz = np.array([[cphi, -sphi, 0], [sphi, cphi, 0], [0, 0, 1]])
    return rz @ eps @ rz.T


def canonical_cases():
    """The 5 canonical validation stacks, matching examples/validate.rs.

    Each entry is (name, layers, n_entry, n_exit, wl_nm, theta_rad) with
    layers as [(eps, thickness_nm), ...].  (validate.rs expresses the
    half-spaces as eps_entry/eps_exit; n is their square root.)
    """
    cases = []
    # 1: single isotropic layer, normal incidence
    cases.append(("iso_normal",
                  [(np.diag([2.25, 2.25, 2.25]).astype(complex), 200.0)],
                  1.0, 1.0, 550.0, 0.0))
    # 2: uniaxial layer, normal incidence
    cases.append(("uniaxial_normal",
                  [(np.diag([2.25, 2.56, 2.25]).astype(complex), 300.0)],
                  1.0, 1.0, 550.0, 0.0))
    # 3: rotated uniaxial, oblique 30 deg
    e = np.diag([2.25, 2.89, 2.25]).astype(complex)
    cases.append(("rot_uniaxial_oblique",
                  [(_rot_z(e, np.radians(35.0)), 250.0)],
                  1.0, 1.0, 633.0, np.radians(30.0)))
    # 4: two-layer stack, oblique 20 deg, asymmetric media
    cases.append(("two_layer_oblique",
                  [(np.diag([2.56, 2.56, 2.56]).astype(complex), 120.0),
                   (_rot_z(np.diag([2.1, 2.7, 2.1]).astype(complex),
                           np.radians(50.0)), 180.0)],
                  1.0, 1.5, 500.0, np.radians(20.0)))
    # 5: absorbing rotated uniaxial, oblique
    ea = np.diag([2.25 + 0.05j, 3.0 + 0.2j, 2.25 + 0.05j]).astype(complex)
    cases.append(("absorbing_rot_oblique",
                  [(_rot_z(ea, np.radians(25.0)), 220.0)],
                  1.0, 1.0, 600.0, np.radians(40.0)))
    return cases

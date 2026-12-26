# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MPL-2.0
"""Compare against the original Python package, github.com/andrewsalij/BerreMueller.

Set BERREMUELLER_DIR to the checkout's `src` directory, or install the package.
Skipped when it is not importable.

The package's `full_berreman.py` has errors that this port corrects, so for
magneto-electric layers the comparison is made on a medium where they cancel,
and a separate test records that they are still there.
"""
import os
import sys

import numpy as np
import pytest

if os.environ.get("BERREMUELLER_DIR"):
    sys.path.insert(0, os.environ["BERREMUELLER_DIR"])
mpl = pytest.importorskip("matplotlib")
import matplotlib.cm  # noqa: E402

if not hasattr(mpl.cm, "get_cmap"):  # removed in matplotlib 3.9; used at import
    mpl.cm.get_cmap = mpl.colormaps.get_cmap
pytest.importorskip("berremueller", exc_type=ImportError)

from berremueller import (berreman_mueller, dielectric_tensor,  # noqa: E402
                          full_berreman, mueller, pyllama)
from navette import berreman as bl  # noqa: E402
from test_review_regressions import I3, lossless_bianisotropic, maxwell_delta  # noqa: E402

WL = 550.0


def rand_eps(rng, loss):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    n = rng.uniform(1.4, 2.3, 3) + 1j * loss * rng.uniform(0, 0.2, 3)
    return q @ np.diag(n**2) @ q.T


@pytest.mark.parametrize("ours, theirs", [("scattering", "SM"), ("transfer", "TM"),
                                          ("exponential", "EM")])
@pytest.mark.parametrize("ang", [0.0, 25.0, 60.0])
@pytest.mark.parametrize("periods", [1, 3])
def test_dielectric_stacks(ours, theirs, ang, periods):
    """Random tilted biaxial stacks, lossless and absorbing."""
    rng = np.random.default_rng(42)
    for loss in (0.0, 1.0):
        eps = [rand_eps(rng, loss) for _ in range(3)]
        d = [80.0, 130.0, 60.0]
        mine = bl.BerremanStack([bl.Layer(e, t) for e, t in zip(eps, d)], [WL], [ang],
                                n_entry=1.0, n_exit=1.5, method=ours,
                                periods=periods).solve()
        model = pyllama.StackModel(WL, eps, d, n_entry=1.0, n_exit=1.5,
                                   theta_in_rad=np.radians(ang), N_per=periods)
        jr, jt = model.structure.get_fresnel(method=theirs)
        r, t = model.get_refl_trans(method=theirs)
        np.testing.assert_allclose(mine["J_refl"], jr, atol=1e-10)
        np.testing.assert_allclose(mine["J_trans"], jt, atol=1e-10)
        np.testing.assert_allclose(mine["R"], np.real(r), atol=1e-10)
        np.testing.assert_allclose(mine["T"], np.real(t), atol=1e-10)
        jrc, jtc = pyllama.Structure.fresnel_to_fresnel_circ(jr, jt)
        np.testing.assert_allclose(mine["J_refl_circ"], jrc, atol=1e-10)
        np.testing.assert_allclose(mine["J_trans_circ"], jtc, atol=1e-10)
        for key, j in (("M_refl", jr), ("M_trans", jt)):
            m = berreman_mueller.mueller_from_jones_matrix(np.asarray(j)[..., None])
            np.testing.assert_allclose(np.real(mine[key]).reshape(4, 4),
                                       np.real(np.squeeze(m)), atol=1e-10)


def test_differential_mueller_and_slice_order():
    """Slices composed with the package's own matrices, slice 0 first."""
    b = np.array([[0.6, 0.1, 0.1], [0.0, 0.5, -0.2]])
    d = np.array([[0.0, 0.3, 0.0], [0.25, 0.0, 0.1]])
    ab, t = np.array([0.1, 0.2]), np.array([1.0, 0.7])
    slices = []
    for j in range(2):
        p = mueller.POLARIZANCE(b[j][:, None], d[j][:, None], (b + 1j * d)[j][:, None], ab[j])
        h = np.squeeze(p.diff_matrix())
        np.testing.assert_allclose(bl.diff_mueller_matrix(b[j], d[j]).reshape(4, 4), h,
                                   atol=1e-15)
        # The package composes M = expm(-z * diff_matrix); this port uses
        # expm(+z * H). Negating the matrix maps one onto the other.
        slices.append(np.exp(-ab[j] * t[j])
                      * mueller.MUELLER_MATRIX(-h).macroscopic_matrix(t[j]))
    got = bl.mueller_from_diff_stack_product(
        b[:, None], d[:, None], ab[:, None], t[:, None], 2)[0]
    np.testing.assert_allclose(got, slices[1] @ slices[0], atol=1e-13)


def test_linear_optics_keeps_the_package_sign_convention():
    """linear_optics() matches the package, so its b and d are the NEGATIVE of
    what mueller_from_diff() / bulk_differential() use."""
    eps = bl.rot_z(np.diag(np.array([1.52 + 0.004j, 1.50 + 0.001j, 1.5]) ** 2), 0.35)
    per_nm = 1 / 299792458e9
    lo = bl.linear_optics(eps, wavelengths_nm=600.0, length_over_c=per_nm)
    ref = dielectric_tensor.linear_optics_from_dielectric_tensor(
        eps[:, :, None], np.array([2 * np.pi / 600.0 / per_nm]), length_over_c=per_nm)
    zeros, eye = np.zeros((1, 3, 3), complex), np.eye(3, dtype=complex)[None]
    bulk = bl.bulk_differential(eps[None], zeros, zeros, eye, np.array([600.0]), np.ones(1))
    for k, (key, axis) in {"lb": ("b", 0), "lbp": ("b", 1),
                           "ld": ("d", 0), "ldp": ("d", 1)}.items():
        np.testing.assert_allclose(lo[k], getattr(ref, k), atol=1e-15)
        # elementwise sqrt(eps) is only approximate off the principal axes
        np.testing.assert_allclose(lo[k], -bulk[key][:, axis], rtol=5e-3)


def test_full_berreman_errors_are_upstream():
    """`calc_berreman_matrix` matches Maxwell's equations when det = 1 and the
    three mis-indexed terms coincide, and does not in general. If the second
    half starts failing, the package has been fixed: drop the caveats here, in
    README.md and in src/berreman.rs."""
    kx = 0.5
    eps = np.diag([2.25, 2.89, 1.0]).astype(complex)
    eps[0, 1] = eps[1, 0] = 0.2
    rho = np.diag([0.03j, 0.02j, 0.0])
    ref = full_berreman.calc_berreman_matrix(eps, rho, -rho, I3, kx)
    np.testing.assert_allclose(ref, maxwell_delta(eps, rho, -rho, I3, kx), atol=1e-14)

    eps, rho, rhop, mu = lossless_bianisotropic(np.random.default_rng(1))
    # rescale so the determinant error (a separate bug) cannot contribute
    det = eps[2, 2] * mu[2, 2] - rho[2, 2] * rhop[2, 2]
    s = 1 / np.sqrt(det)
    eps, rho, rhop, mu = eps * s, rho * s, rhop * s, mu * s
    ref = full_berreman.calc_berreman_matrix(eps, rho, rhop, mu, kx)
    diff = np.abs(ref - maxwell_delta(eps, rho, rhop, mu, kx)).max(axis=1)
    assert diff.max() > 1e-3

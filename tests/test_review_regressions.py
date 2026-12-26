# SPDX-License-Identifier: LGPL-3.0-or-later
"""Regression tests for the CODE_REVIEW.md findings (H1-H7, M1-M4, M6, M7).

Every expected value is derived here from first principles (Maxwell's
equations, conservation laws, an explicit matrix product) and never from the
solver's own formulas. No external checkout is needed.
"""
import warnings

import numpy as np
import pytest

from navette import berreman as bl

I3 = np.eye(3, dtype=complex)
Z3 = np.zeros((3, 3), dtype=complex)


# -- independent helpers ------------------------------------------------------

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


def rand_rot(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.diag(r))


def lossless_bianisotropic(rng):
    """Random energy-conserving medium: eps, mu Hermitian; rhop = rho^H."""
    def hermitian(scale):
        a = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
        return scale * (a + a.conj().T) / 2
    eps = 2.6 * I3 + hermitian(0.2)
    mu = I3 + hermitian(0.05)
    rho = 0.1 * (rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))
    return eps, rho, rho.conj().T, mu


def totals(res):
    return np.asarray(res["R"]).sum(axis=0) + np.asarray(res["T"]).sum(axis=0)


# -- H1: slice product order --------------------------------------------------

def test_h1_slice_product_applies_slice_0_first():
    b = np.array([[[0.6, 0.0, 0.1]], [[0.0, 0.5, -0.2]], [[0.2, -0.3, 0.4]]])
    d = np.array([[[0.0, 0.3, 0.0]], [[0.25, 0.0, 0.1]], [[0.1, 0.1, -0.2]]])
    ab = np.array([[0.1], [0.2], [0.3]])
    t = np.array([[1.0], [0.7], [1.3]])
    slices = [bl.mueller_from_diff(b[j], d[j], ab[j], t[j]).reshape(4, 4)
              for j in range(3)]
    got = bl.mueller_from_diff_stack_product(b, d, ab, t, 3)[0]
    np.testing.assert_allclose(got, slices[2] @ slices[1] @ slices[0], atol=1e-14)
    assert np.abs(got - slices[0] @ slices[1] @ slices[2]).max() > 1e-2


def test_h1_twisted_staircase_converges_to_solver():
    """With an index-matched, weakly birefringent twisted film the interfaces
    are negligible, so the slice product must equal the solver's M_trans."""
    n, wl, total = 24, 600.0, 24000.0
    n0, dn = 1.5, 0.02
    phi = (np.arange(n) + 0.5) / n * np.radians(75.0)
    eps = np.array([bl.rot_z(np.diag([(n0 + dn) ** 2, n0**2, n0**2]).astype(complex), p)
                    for p in phi])
    t = np.full(n, total / n)
    bd = bl.bulk_differential(eps, np.tile(Z3, (n, 1, 1)), np.tile(Z3, (n, 1, 1)),
                              np.tile(I3, (n, 1, 1)), np.full(n, wl), t)
    m = bl.mueller_from_diff_stack_product(bd["b"], bd["d"], bd["absorbance"], t, n)
    m = np.asarray(m).reshape(4, 4)
    solver = np.asarray(bl.BerremanStack(
        [bl.Layer(e, tt) for e, tt in zip(eps, t)], [wl], [0.0],
        n_entry=n0, n_exit=n0).solve()["M_trans"]).real.reshape(4, 4)
    assert np.abs(m / m[0, 0] - solver / solver[0, 0]).max() < 0.03


# -- H5: full magneto-electric matrix -----------------------------------------

@pytest.mark.parametrize("method", ["scattering", "transfer", "exponential"])
def test_h5_bianisotropic_layer_matches_maxwell(method):
    rng = np.random.default_rng(20261225)
    for _ in range(12):
        eps, rho, rhop, mu = lossless_bianisotropic(rng)
        th = np.radians(35.0)
        res = bl.BerremanStack([bl.Layer(eps, 240.0, rho=rho, rhop=rhop, mu=mu)],
                               [600.0], [35.0], n_entry=1.0, n_exit=1.3,
                               method=method).solve()
        refl, trans = reference_jones([(eps, rho, rhop, mu, 240.0)], 600.0,
                                      np.sin(th), 1.0, 1.3)
        np.testing.assert_allclose(res["J_refl"], refl, atol=1e-11)
        np.testing.assert_allclose(res["J_trans"], trans, atol=1e-11)
        np.testing.assert_allclose(totals(res), 1.0, atol=1e-11)


def test_h5_tilted_uniaxial_chiral_layer_conserves_energy():
    rng = np.random.default_rng(5)
    rot = rand_rot(rng)
    eps = rot @ np.diag([2.25, 2.25, 2.9]).astype(complex) @ rot.T
    xi = rot @ np.diag([0.05, 0.05, 0.3]).astype(complex) @ rot.T
    res = bl.BerremanStack([bl.Layer(eps, 700.0, rho=-1j * xi, rhop=1j * xi, mu=I3)],
                           [550.0], [50.0], n_entry=1.0, n_exit=1.5).solve()
    np.testing.assert_allclose(totals(res), 1.0, atol=1e-11)


def test_h5_longitudinal_fields_obey_dz_and_bz():
    """Dz = -kx Hy and Bz = kx Ey inside the layer (pins from_psi_full)."""
    eps, rho, rhop, mu = lossless_bianisotropic(np.random.default_rng(11))
    kx = np.sin(np.radians(40.0))
    f = bl.BerremanStack([bl.Layer(eps, 300.0, rho=rho, rhop=rhop, mu=mu)],
                         [600.0], [40.0], method="transfer").fields([80.0, 170.0])
    for pol in "ps":
        for e, h in zip(f[f"E_{pol}"], f[f"H_{pol}"]):
            assert abs(eps[2] @ e + rho[2] @ h + kx * h[1]) < 1e-12
            assert abs(rhop[2] @ e + mu[2] @ h - kx * e[1]) < 1e-12


# -- H7: Nevot-Croce ----------------------------------------------------------

def nc_reference(eps_a, eps_b, kx, k0, sigma, back=False):
    """Single rough interface: Gaussian-averaged interface matrix.

    The local interface sits at height z, so N(z) = exp(-i A z) N exp(i B z).
    Averaging with Gauss-Hermite quadrature checks the closed-form factors
    without reusing them. A, B are the two media's Delta matrices."""
    da, db = (maxwell_delta(e, Z3, Z3, I3, kx) for e in (eps_a, eps_b))
    x, w = np.polynomial.hermite_e.hermegauss(40)
    w = w / w.sum()
    return sum(wi * expm(-1j * k0 * sigma * xi * da) @ expm(1j * k0 * sigma * xi * db)
               for xi, wi in zip(x, w))


@pytest.mark.parametrize("ang", [0.0, 30.0, 60.0])
def test_h7_isotropic_factors_are_nevot_croce(ang):
    """r' = r exp(-2 k1 k2 s^2), t' = t exp(+(k1-k2)^2 s^2 / 2). The two media
    are the entry (1.0) and a layer index-matched to the exit (2.0)."""
    s, wl, n2 = 12.0, 550.0, 2.0
    layer = lambda r: [bl.Layer(n2**2 * I3, 100.0, roughness=r)]
    args = dict(n_entry=1.0, n_exit=n2)
    smooth = bl.BerremanStack(layer(None), [wl], [ang], **args).solve()
    rough = bl.BerremanStack(layer((5, s)), [wl], [ang], **args).solve()
    k0, kx = 2 * np.pi / wl, np.sin(np.radians(ang))
    k1, k2 = k0 * np.sqrt(1 - kx**2), k0 * np.sqrt(n2**2 - kx**2)
    f, g = np.exp(-2 * k1 * k2 * s * s), np.exp(+((k1 - k2) * s) ** 2 / 2)
    np.testing.assert_allclose(rough["J_refl"], f * smooth["J_refl"], atol=1e-14)
    np.testing.assert_allclose(rough["J_trans"], g * smooth["J_trans"], atol=1e-14)


@pytest.mark.parametrize("ang", [1e-6, 35.0])
def test_h7_anisotropic_interface_is_averaged_interface_matrix(ang):
    """Entry | tilted biaxial exit equals the averaged-interface result."""
    s, wl, n1 = 9.0, 550.0, 1.5
    rot = rand_rot(np.random.default_rng(3))
    eps = rot @ np.diag([2.25, 3.6, 4.8]).astype(complex) @ rot.T
    k0, kx = 2 * np.pi / wl, n1 * np.sin(np.radians(ang))
    ours = bl.BerremanStack([bl.Layer(n1**2 * I3, 50.0)], [wl], [ang],
                            n_entry=n1, exit_eps=eps, exit_roughness=(5, s)).solve()

    q, p = np.linalg.eig(maxwell_delta(eps, Z3, Z3, I3, kx))
    fwd = p[:, np.argsort(-q.real)[:2]]
    a = np.linalg.solve(half_space(n1, kx),
                        nc_reference(n1**2 * I3, eps, kx, k0, s) @ fwd)
    phase = np.exp(1j * k0 * 50.0 * np.sqrt(n1**2 - kx**2))
    np.testing.assert_allclose(ours["J_refl"],
                               a[2:] @ np.linalg.inv(a[:2]) * phase**2, atol=1e-10)
    psi = fwd @ np.linalg.inv(a[:2])
    flux = lambda v: (v[0] * v[1].conj() + v[2] * v[3].conj()).real
    want = flux(psi) / flux(half_space(n1, kx)[:, :2])
    np.testing.assert_allclose(np.diag(ours["T"]), want, atol=1e-10)


def test_h7_energy_error_is_fourth_order_at_normal_incidence():
    """Nevot-Croce conserves R+T to first order in sigma^2."""
    rot = rand_rot(np.random.default_rng(3))
    eps = rot @ np.diag([2.25, 3.6, 4.8]).astype(complex) @ rot.T

    def err(s):
        r = bl.BerremanStack([bl.Layer(2.25 * I3, 50.0)], [550.0], [0.0], n_entry=1.5,
                             exit_eps=eps, exit_roughness=(5, s)).solve()
        return np.abs(totals(r) - 1).max()

    assert 14.0 < err(6.0) / err(3.0) < 18.0


def test_h7_warns_when_energy_is_created():
    stack = lambda s: bl.BerremanStack(
        [bl.Layer(2.35**2 * I3, 120.0, roughness=(5, s))], [550.0], [0.0],
        n_entry=1.0, n_exit=1.52, exit_roughness=(5, s))
    with pytest.warns(UserWarning, match="Névot"):
        stack(40.0).solve()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        stack(3.0).solve()


# -- H2: T with an anisotropic exit -------------------------------------------

@pytest.mark.parametrize("code", [0, 1, 2, 3, 4, 5])
@pytest.mark.parametrize("periods", [1, 3])
def test_h2_exit_eps_matches_n_exit_with_roughness(code, periods):
    r = (code, 10.0) if code else None
    layers = [bl.Layer(4.0 * I3, 120.0, roughness=r), bl.Layer(3.2 * I3, 90.0, roughness=r)]
    args = dict(exit_roughness=r, periods=periods)
    a = bl.BerremanStack(layers, [550.0], [40.0], n_exit=1.5, **args).solve()
    b = bl.BerremanStack(layers, [550.0], [40.0], exit_eps=2.25 * I3, **args).solve()
    np.testing.assert_allclose(np.diag(b["T"]), np.diag(a["T"]), atol=1e-13)


def test_h2_thick_absorber_keeps_scattering_stability():
    layers = [bl.Layer((2.0 + 1.0j) ** 2 * I3, 3000.0)]
    a = bl.BerremanStack(layers, [550.0], [20.0], n_exit=1.5).solve()
    b = bl.BerremanStack(layers, [550.0], [20.0], exit_eps=2.25 * I3).solve()
    assert 0 < a["T"][0, 0] < 1e-25
    np.testing.assert_allclose(np.diag(b["T"]), np.diag(a["T"]), rtol=1e-9)


# -- M7: tilted anisotropic exits past the critical angle ---------------------

def test_m7_tilted_uniaxial_exit_past_critical_angle():
    c = np.array([1.0, 0.0, 1.0]) / np.sqrt(2)
    eps = 1.5**2 * I3 + (1.7**2 - 1.5**2) * np.outer(c, c)
    n_in = 2.0
    kx = np.array([1.40, 1.58, 1.595, 1.60, 1.61, 1.62, 1.75])
    res = bl.BerremanStack([bl.Layer(4.0 * I3, 80.0)], [550.0],
                           np.degrees(np.arcsin(kx / n_in)), n_entry=n_in,
                           exit_eps=eps).solve()
    assert res["n_failed"] == 0
    tot = np.asarray(res["R"]).sum(axis=1) + np.asarray(res["T"]).sum(axis=1)
    np.testing.assert_allclose(tot, 1.0, atol=1e-9)


# -- M2, M6: silent failures --------------------------------------------------

def test_m2_non_finite_fields_are_counted():
    s = bl.BerremanStack([bl.Layer((1.0 + 60.0j) ** 2 * I3, 5000.0)],
                         [300.0, 1e9], [0.0], method="transfer")
    f = s.fields([10.0, 4900.0])
    bad = [not all(np.isfinite(f[k][w]).all() for k in ("E_p", "H_p", "E_s", "H_s"))
           for w in range(2)]
    assert bad == [True, False]
    assert f["n_failed"] == 1
    assert np.isnan(f["E_p"][0]).all()


def test_m6_slice_count_must_match_leading_axis():
    v, w = np.zeros((4, 6, 3)), np.zeros((4, 6))
    with pytest.raises(ValueError, match="n_slices"):
        bl.mueller_from_diff_stack_product(v, v, w, w, 6)
    assert bl.mueller_from_diff_stack_product(v, v, w, w, 4).shape == (6, 4, 4)


# -- H6: Drude-Born-Fedorov beta <-> Pasteur kappa ----------------------------

RIGHT, LEFT = np.array([1, -1j]), np.array([1, 1j])  # Ey/Ex = -i, +i


def dbf_jones(n, beta, d, wl, n_in=1.0, n_out=1.0, mu=1.0):
    """(J_refl, J_trans) of a DBF slab at normal incidence, from the equations
    themselves (Cho, arXiv:1501.01078, eqs (2), (3) and (6), exp(-i w t)):

        D = eps (E + beta curl E),    curl E = +i k0 B,
        B = mu (H + beta curl H),     curl H = -i k0 D.

    The curls are solved for numerically. No kappa, no eigen-index formula."""
    k0, eps = 2 * np.pi / wl, n * n / mu
    curls = np.linalg.solve(
        np.array([[1, -1j * k0 * mu * beta], [1j * k0 * eps * beta, 1]]),
        np.array([[0, 1j * k0 * mu], [-1j * k0 * eps, 0]]))
    # curl F = (-dFy/dz, dFx/dz, 0) for fields that depend on z only.
    rot = np.array([[0, 1], [-1, 0]])            # (curl_x, curl_y) -> dF/dz
    prop = expm(d * np.kron(curls, rot))         # on (Ex, Ey, Hx, Hy)
    to_psi = np.zeros((4, 4))                    # -> (Ex, Hy, Ey, -Hx)
    to_psi[0, 0] = to_psi[1, 3] = to_psi[2, 1] = 1.0
    to_psi[3, 2] = -1.0
    prop = to_psi @ prop @ to_psi.T
    m = np.linalg.solve(half_space(n_out, 0.0), prop @ half_space(n_in, 0.0))
    refl = -np.linalg.solve(m[2:, 2:], m[2:, :2])
    return refl, m[:2, :2] + m[:2, 2:] @ refl


def circular_phase(j):
    """arg(t for Ey/Ex = +i) - arg(t for Ey/Ex = -i); both must be pure."""
    t = []
    for state in (LEFT, RIGHT):
        out = j @ state
        np.testing.assert_allclose(out, out[0] * state, atol=1e-12)
        t.append(out[0])
    return np.angle(t[0] / t[1])


def test_h6_solver_convention():
    """exp(i(kz - wt)): phase grows with depth and Im(n) > 0 absorbs. For
    kappa > 0 the state Ey/Ex = -i sees n + kappa, Ey/Ex = +i sees n - kappa."""
    wl, d, n = 600.0, 100.0, 1.5
    k0 = 2 * np.pi / wl

    def trans(layer):
        return np.asarray(bl.BerremanStack([layer], [wl], [0.0], n_entry=n, n_exit=n)
                          .solve()["J_trans"])

    np.testing.assert_allclose(trans(bl.Layer(n * n * I3, d)),
                               np.exp(1j * k0 * n * d) * np.eye(2), atol=1e-12)
    assert abs(trans(bl.Layer((n + 0.1j) ** 2 * I3, d))[0, 0]) < 0.95
    kappa = 0.05
    j = trans(bl.chiral_layer(n, kappa, d))
    np.testing.assert_allclose(j @ RIGHT, np.exp(1j * k0 * (n + kappa) * d) * RIGHT,
                               atol=1e-12)
    np.testing.assert_allclose(j @ LEFT, np.exp(1j * k0 * (n - kappa) * d) * LEFT,
                               atol=1e-12)


@pytest.mark.parametrize("x", [-0.1, -0.01, 0.01, 0.1])
@pytest.mark.parametrize("n", [1.0, 1.5])
def test_h6_adapter_has_the_dbf_handedness(n, x):
    wl, d = 600.0, 500.0
    beta = x * wl / (2 * np.pi * n)
    want = circular_phase(dbf_jones(n, beta, d, wl)[1])
    assert np.sign(want) == np.sign(beta)  # beta > 0: larger index for +i
    kappa = bl.dbf_beta_to_kappa(beta, n, wl)
    res = bl.BerremanStack([bl.chiral_layer(n, kappa, d)], [wl], [0.0]).solve()
    got = circular_phase(np.asarray(res["J_trans"]))
    np.testing.assert_allclose(got, want, atol=1e-12)
    np.testing.assert_allclose(bl.kappa_to_dbf_beta(kappa, n, wl), beta, rtol=1e-13)


@pytest.mark.parametrize("x", [-0.1, 0.1])
@pytest.mark.parametrize("mu", [1.0, 1.3])
def test_h6_exact_pasteur_equivalent_of_a_dbf_slab(x, mu):
    """With eps and mu both divided by 1 - x^2, the adapter's kappa gives the
    whole DBF slab (reflection and transmission), not only its rotation."""
    n, wl, d, n_out = 1.5, 600.0, 500.0, 1.45
    beta = x * wl / (2 * np.pi * n)
    kappa = bl.dbf_beta_to_kappa(beta, n, wl)
    s = 1 - x * x
    layer = bl.Layer(n * n / mu / s * I3, d, rho=-1j * kappa * I3,
                     rhop=1j * kappa * I3, mu=mu / s * I3)
    res = bl.BerremanStack([layer], [wl], [0.0], n_exit=n_out).solve()
    refl, trans = dbf_jones(n, beta, d, wl, n_out=n_out, mu=mu)
    np.testing.assert_allclose(res["J_trans"], trans, atol=1e-12)
    np.testing.assert_allclose(res["J_refl"], refl, atol=1e-12)


# -- H3: transmitted polarisation outputs with an anisotropic exit ------------

@pytest.mark.parametrize("method", ["scattering", "transfer", "exponential"])
def test_h3_exit_eps_has_no_transmitted_mueller_matrix(method):
    eps = bl.rot_z(np.diag([2.1, 2.7, 2.1]).astype(complex), 0.6)
    res = bl.BerremanStack([bl.Layer(2.25 * I3, 100.0)], [500.0, 600.0], [0.0, 30.0],
                           exit_eps=eps, method=method).solve()
    assert res["n_failed"] == 0
    assert np.all(res["power_method"] == "flux")
    assert np.isnan(res["M_trans"]).all()
    assert np.isnan(res["J_trans_circ"].real).all()
    assert np.isnan(res["J_trans_circ"].imag).all()
    for key in ("R", "T", "J_refl", "J_trans", "J_refl_circ", "M_refl"):
        assert np.isfinite(res[key]).all(), key
    # Metrics derived from M_trans must not turn NaN into a number.
    for metric in (bl.depolarization_index, bl.diattenuation, bl.polarizance,
                   bl.circular_dichroism):
        assert np.isnan(metric(res["M_trans"])).all(), metric.__name__
    cloude = bl.cloude(res["M_trans"])
    assert np.isnan(cloude["lambda"]).all() and np.isnan(cloude["entropy"]).all()


def test_h3_scalar_exit_keeps_the_transmitted_mueller_matrix():
    res = bl.BerremanStack([bl.Layer(2.25 * I3, 100.0)], [500.0], [30.0],
                           n_exit=1.5).solve()
    assert np.isfinite(res["M_trans"]).all()
    assert np.isfinite(res["J_trans_circ"]).all()


# -- H4: transmitted power into an absorbing exit -----------------------------

@pytest.mark.parametrize("method", ["scattering", "transfer", "exponential"])
@pytest.mark.parametrize("n_exit", [1.0 + 1.0j, 0.2 + 3.0j, 1.5])
def test_h4_absorbing_exit_conserves_energy(n_exit, method):
    """The stack is lossless, so all light that is not reflected crosses the
    last interface: R + T = 1 for each input, however absorbing the exit is."""
    eps = bl.rot_axis([1.0, 2.0, 0.5], 0.7, np.diag([2.2, 2.9, 2.5]).astype(complex))
    args = dict(wavelengths_nm=[550.0], angles=[0.0, 40.0, 60.0, 80.0], method=method)
    res = bl.BerremanStack([bl.Layer(eps, 180.0)], n_exit=n_exit, **args).solve()
    np.testing.assert_allclose(totals_per_input(res), 1.0, atol=1e-11)
    aniso = bl.BerremanStack([bl.Layer(eps, 180.0)], exit_eps=n_exit**2 * I3,
                             **args).solve()
    np.testing.assert_allclose(res["T"].sum(axis=-2),
                               np.diagonal(aniso["T"], axis1=-2, axis2=-1), atol=1e-11)


def totals_per_input(res):
    return np.asarray(res["R"]).sum(axis=-2) + np.asarray(res["T"]).sum(axis=-2)


# -- M1: linear_optics units and sign -----------------------------------------

def test_m1_linear_optics_matches_bulk_differential_after_conversion():
    eps = np.diag([(1.5 + 0.02j) ** 2, (1.6 + 0.05j) ** 2, 2.25])
    wl = 600.0
    lo = bl.linear_optics(eps, [wl], length_over_c=1 / 299792458e9)
    bd = bl.bulk_differential(eps[None], Z3[None], Z3[None], I3[None],
                              np.array([wl]), np.array([10.0]))
    assert abs(lo["lb"][0]) > 1e-4 and abs(lo["ld"][0]) > 1e-4
    np.testing.assert_allclose([-lo["lb"][0], -lo["lbp"][0]], bd["b"][0, :2], atol=1e-12)
    np.testing.assert_allclose([-lo["ld"][0], -lo["ldp"][0]], bd["d"][0, :2], atol=1e-12)
    raw = bl.linear_optics(eps, [wl])
    np.testing.assert_allclose(raw["ld"], lo["ld"] * 299792458e9, rtol=1e-12)


# -- M3: Table grids must match -----------------------------------------------

def test_m3_table_rejects_mismatched_grids():
    from navette import berreman_materials as mm

    def table(k_grid):
        return mm.evaluate({"model": "Table", "params": {
            "n_data": ([400.0, 600.0, 800.0], [1.6, 1.5, 1.4]),
            "k_data": (k_grid, [0.3, 0.2, 0.1])}}, np.array([600.0]))

    np.testing.assert_allclose(table([400.0, 600.0, 800.0]), 1.5 + 0.2j)
    np.testing.assert_allclose(table(np.float32([400.0, 600.0, 800.0])), 1.5 + 0.2j)
    with pytest.raises(ValueError, match="k_data"):
        table([500.0, 700.0, 900.0])
    with pytest.raises(ValueError, match="k_data"):
        table([400.0, 800.0])


# -- M4: n is the refractive index of a magnetic chiral layer -----------------

@pytest.mark.parametrize("mu", [0.8, 1.0, 1.7])
def test_m4_chiral_layer_indices_are_n_plus_minus_kappa(mu):
    n, kappa, d, wl = 1.5, 0.05, 400.0, 600.0
    lay = bl.chiral_layer(n, kappa, d, mu=mu)
    q = np.linalg.eigvals(maxwell_delta(lay.eps, lay.rho, lay.rhop, lay.mu, 0.0))
    np.testing.assert_allclose(np.sort(q.real), [-n - kappa, -n + kappa,
                                                 n - kappa, n + kappa], atol=1e-12)
    # Same through the solver: a matched, reflection-free slab only adds phase.
    refl, trans = reference_jones([(n * n / mu * I3, -1j * kappa * I3,
                                    1j * kappa * I3, mu * I3, d)], wl, 0.0, 1.0, 1.0)
    res = bl.BerremanStack([lay], [wl], [0.0]).solve()
    np.testing.assert_allclose(res["J_refl"], refl, atol=1e-12)
    np.testing.assert_allclose(res["J_trans"], trans, atol=1e-12)


@pytest.mark.filterwarnings("ignore:chiral_layer")
def test_m4_singular_point_is_kappa_equal_n():
    lay = bl.chiral_layer(1.5, 1.5, 400.0, mu=2.0)
    assert abs(lay.eps[2, 2] * lay.mu[2, 2] - lay.rho[2, 2] * lay.rhop[2, 2]) < 1e-14


# -- F7 / L3: Urbach energy validation ----------------------------------------

_URBACH_SPECS = {
    "CauchyUrbach": dict(A=1.5, B=0.01, C=0.0, alpha0=1e3, lambda_g=400.0),
    "SellmeierUrbach": dict(B1=1.4, C1=0.01, B2=0.6, C2=0.02, B3=0.0, C3=0.0,
                            alpha0=1e3, lambda_g=400.0),
    "CodyLorentz": dict(Eg=1.64, Et=1.8, osc=[[3.4, 60.0, 2.4, 1.0]]),
}


@pytest.mark.parametrize("model", _URBACH_SPECS)
def test_f7_urbach_rejects_negative_or_nan_eu(model):
    from navette import berreman_materials as mm

    wl = np.array([900.0, 1200.0])

    def eval_eu(eu):
        return mm.evaluate({"model": model, "params": dict(_URBACH_SPECS[model], Eu=eu)}, wl)

    for bad in (-0.1, -0.0, float("-inf"), float("nan")):
        with pytest.raises(ValueError, match="Eu must be >= 0"):
            eval_eu(bad)

    zero = eval_eu(0.0)
    assert np.isfinite(zero).all()
    assert np.all(zero.imag == 0.0)

    pos = eval_eu(0.05)
    assert pos[0].imag > pos[1].imag > 0.0


@pytest.mark.parametrize("bad", (0.0, -0.0, -0.1, float("nan")))
def test_l3_ubf_rejects_non_positive_or_nan_eu(bad):
    from navette import berreman_materials as mm

    spec = {
        "model": "UBF",
        "params": {"osc": [{"Eg": 2.0, "Ec": 5.0, "Eu": bad, "A": 50.0,
                            "Gamma": 1.0, "gamma": 1.0}]},
    }
    with pytest.raises(ValueError, match="Eu must be > 0"):
        mm.evaluate(spec, np.array([500.0]))

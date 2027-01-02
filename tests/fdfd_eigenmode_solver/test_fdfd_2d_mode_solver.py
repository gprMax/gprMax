# Copyright (C) 2015-2026: The University of Edinburgh, United Kingdom
#
# This file is part of the gprMax source code base.
#
# gprMax is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# gprMax is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with gprMax. If not, see <https://www.gnu.org/licenses/>.

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import diags

import gprMax.config as config
from gprMax.fdfd_eigenmode_solver.fdfd_2d_mode_solver import FDFD_2D_mode_solver


@pytest.fixture(autouse=True)
def _solver_constants(monkeypatch):
    monkeypatch.setattr(
        config,
        "sim_config",
        SimpleNamespace(
            em_consts={
                "e0": 8.8541878128e-12,
                "m0": 1.25663706212e-6,
                "c": 299792458.0,
                "z0": 376.73031366686166,
            }
        ),
    )


@pytest.mark.parametrize("epsilon", (2.0, 2.0 - 0.2j))
def test_independent_yee_pec_sample_preserves_faraday_equation(monkeypatch, epsilon):
    """An E clamp is not an H clamp when its longitudinal neighbours are live."""
    nu, nv = 8, 6
    eu = np.full((nu, nv + 1), epsilon, dtype=complex)
    ev = np.full((nu + 1, nv), epsilon, dtype=complex)
    ew = np.full((nu + 1, nv + 1), epsilon, dtype=complex)
    eu[:, [0, -1]] = np.inf
    ev[[0, -1], :] = np.inf
    ew[:, [0, -1]] = np.inf
    ew[[0, -1], :] = np.inf
    eu[3, 3] = np.inf
    solver = FDFD_2D_mode_solver(
        20e9, 1e-3, 1e-3, 1, eu, ev, ew,
        np.ones_like(ev), np.ones_like(eu), np.ones((nu, nv)),
    )
    captured = {}
    reduce = solver._reduce_transverse_operators

    def capture(P, Q):
        captured.update(P=P, Q=Q)
        return reduce(P, Q)

    monkeypatch.setattr(solver, "_reduce_transverse_operators", capture)
    solver.calculate_diagnostics = True
    solver.retain_tracking_operator = True
    solver.solve()
    e = np.concatenate((solver.Eu.reshape(-1, 2, order="F"), solver.Ev.reshape(-1, 2, order="F")))
    h = -1j * solver.eta0 * np.concatenate((
        solver.Hu.reshape(-1, 2, order="F"), solver.Hv.reshape(-1, 2, order="F")
    ))
    roots = 1j * solver.operator_neff
    # Faraday holds even on PEC electric rows; Ampere only on live E updates.
    np.testing.assert_allclose(captured["P"] @ h, e * roots, atol=1e-8, rtol=1e-10)
    active_h = ~np.concatenate((solver.pec_v_mask.ravel(order="F"), solver.pec_u_mask.ravel(order="F")))
    np.testing.assert_allclose((captured["Q"] @ e)[active_h], (h * roots)[active_h], atol=1e-8, rtol=1e-10)
    assert np.max(abs(solver.Hv[3, 3])) > 1e-4
    assert np.max(solver.eigenpair_residuals) < 1e-10
    assert np.max(solver.field_residuals) < 1e-10


def test_lossy_pec_waveguide_mode_uses_same_passive_branch_for_neff_and_h():
    nu, nv = 8, 6
    spacing = 5e-3
    frequency = 5e9
    epsilon = 9 - 1j * 2 / (2 * np.pi * frequency * 8.8541878128e-12)

    eps_uu = np.full((nu, nv + 1), epsilon)
    eps_vv = np.full((nu + 1, nv), epsilon)
    eps_ww = np.full((nu + 1, nv + 1), epsilon)
    mu_uu = np.ones((nu + 1, nv))
    mu_vv = np.ones((nu, nv + 1))
    mu_ww = np.ones((nu, nv))

    pec_u = np.zeros_like(eps_uu, dtype=bool)
    pec_v = np.zeros_like(eps_vv, dtype=bool)
    pec_w = np.zeros_like(eps_ww, dtype=bool)
    pec_u[:, [0, -1]] = True
    pec_v[[0, -1], :] = True
    pec_w[[0, -1], :] = True
    pec_w[:, [0, -1]] = True

    solver = FDFD_2D_mode_solver(
        frequency=frequency,
        du=spacing,
        dv=spacing,
        mode_index=0,
        eps_r_uu=eps_uu,
        eps_r_vv=eps_vv,
        eps_r_ww=eps_ww,
        mu_r_uu=mu_uu,
        mu_r_vv=mu_vv,
        mu_r_ww=mu_ww,
        pec_u_mask=pec_u,
        pec_v_mask=pec_v,
        pec_w_mask=pec_w,
    )
    solver.solve()

    width = nu * spacing
    expected = np.sqrt(epsilon - (np.pi / (solver.k0 * width)) ** 2)
    forward_factor = np.exp(-1j * solver.k0 * solver.modal_complex_neff * 0.5e-3)

    assert solver.modal_complex_neff == pytest.approx(expected, rel=1e-3)
    assert np.real(solver.modal_complex_neff) > 0
    assert np.imag(solver.modal_complex_neff) < 0
    assert abs(forward_factor) < 1
    assert solver.modal_power_valid
    assert solver.modal_forward_power_metric > solver.FORWARD_POWER_METRIC_TOLERANCE
    assert np.real(solver.modal_raw_power) > 0
    assert solver.modal_power == pytest.approx(1.0, rel=1e-12)
    np.testing.assert_allclose(
        np.square(1j * solver.complex_neff),
        solver.eigenvalues,
        rtol=1e-12,
        atol=1e-12,
    )


def test_backward_wave_uses_passive_forward_power_branch():
    nu, nv = 8, 6
    spacing = 5e-3
    frequency = 5e9
    material = -2 - 0.05j
    eps_uu = np.full((nu, nv + 1), material)
    eps_vv = np.full((nu + 1, nv), material)
    eps_ww = np.full((nu + 1, nv + 1), material)
    mu_uu = np.full((nu + 1, nv), material)
    mu_vv = np.full((nu, nv + 1), material)
    mu_ww = np.full((nu, nv), material)
    pec_u = np.zeros_like(eps_uu, dtype=bool)
    pec_v = np.zeros_like(eps_vv, dtype=bool)
    pec_w = np.zeros_like(eps_ww, dtype=bool)
    pec_u[:, [0, -1]] = True
    pec_v[[0, -1], :] = True
    pec_w[[0, -1], :] = True
    pec_w[:, [0, -1]] = True
    solver = FDFD_2D_mode_solver(
        frequency=frequency,
        du=spacing,
        dv=spacing,
        mode_index=0,
        eps_r_uu=eps_uu,
        eps_r_vv=eps_vv,
        eps_r_ww=eps_ww,
        mu_r_uu=mu_uu,
        mu_r_vv=mu_vv,
        mu_r_ww=mu_ww,
        pec_u_mask=pec_u,
        pec_v_mask=pec_v,
        pec_w_mask=pec_w,
    )

    solver.solve()

    forward_factor = np.exp(-1j * solver.k0 * solver.modal_complex_neff * 0.5e-3)
    assert np.real(solver.modal_complex_neff) < 0
    assert np.imag(solver.modal_complex_neff) < 0
    assert abs(forward_factor) < 1
    assert solver.modal_power_valid
    assert solver.modal_forward_power_metric > solver.FORWARD_POWER_METRIC_TOLERANCE
    assert np.real(solver.modal_raw_power) > 0
    assert solver.modal_power == pytest.approx(1.0, rel=1e-12)
    np.testing.assert_allclose(
        np.square(1j * solver.complex_neff),
        solver.eigenvalues,
        rtol=1e-12,
        atol=1e-12,
    )


def test_below_cutoff_mode_is_kept_with_finite_balanced_normalization():
    nu, nv = 12, 8
    spacing = 1e-3
    frequency = 10e9
    eps_uu = np.ones((nu, nv + 1))
    eps_vv = np.ones((nu + 1, nv))
    eps_ww = np.ones((nu + 1, nv + 1))
    mu_uu = np.ones((nu + 1, nv))
    mu_vv = np.ones((nu, nv + 1))
    mu_ww = np.ones((nu, nv))
    pec_u = np.zeros_like(eps_uu, dtype=bool)
    pec_v = np.zeros_like(eps_vv, dtype=bool)
    pec_w = np.zeros_like(eps_ww, dtype=bool)
    pec_u[:, [0, -1]] = True
    pec_v[[0, -1], :] = True
    pec_w[[0, -1], :] = True
    pec_w[:, [0, -1]] = True
    cutoff = config.sim_config.em_consts["c"] / (2 * nu * spacing)
    expected_neff = -1j * np.sqrt((cutoff / frequency) ** 2 - 1)
    solver = FDFD_2D_mode_solver(
        frequency=frequency,
        du=spacing,
        dv=spacing,
        mode_index=0,
        eps_r_uu=eps_uu,
        eps_r_vv=eps_vv,
        eps_r_ww=eps_ww,
        mu_r_uu=mu_uu,
        mu_r_vv=mu_vv,
        mu_r_ww=mu_ww,
        pec_u_mask=pec_u,
        pec_v_mask=pec_v,
        pec_w_mask=pec_w,
        guess=-(expected_neff**2),
    )

    solver.solve()

    assert solver.modal_complex_neff.real == 0
    assert solver.modal_complex_neff.imag < 0
    assert not solver.modal_power_valid
    assert abs(solver.modal_forward_power_metric) < solver.FORWARD_POWER_METRIC_TOLERANCE
    assert abs(solver.modal_raw_power.imag) > abs(solver.modal_raw_power.real)
    assert solver._calculate_mode_balanced_power(0) == pytest.approx(1.0, rel=1e-12)
    assert solver.modal_power == pytest.approx(solver.modal_forward_power_metric, abs=1e-14)
    for field in (
        solver.modal_Eu,
        solver.modal_Ev,
        solver.modal_Ew,
        solver.modal_Hu,
        solver.modal_Hv,
        solver.modal_Hw,
    ):
        assert np.all(np.isfinite(field))


def test_rectangular_te10_enforces_pec_normal_h_and_wave_impedance():
    nu, nv = 60, 40
    spacing = 0.1e-3
    frequency = 55e9

    eps_uu = np.ones((nu, nv + 1))
    eps_vv = np.ones((nu + 1, nv))
    eps_ww = np.ones((nu + 1, nv + 1))
    mu_uu = np.ones((nu + 1, nv))
    mu_vv = np.ones((nu, nv + 1))
    mu_ww = np.ones((nu, nv))

    pec_u = np.zeros_like(eps_uu, dtype=bool)
    pec_v = np.zeros_like(eps_vv, dtype=bool)
    pec_w = np.zeros_like(eps_ww, dtype=bool)
    pec_u[:, [0, -1]] = True
    pec_v[[0, -1], :] = True
    pec_w[[0, -1], :] = True
    pec_w[:, [0, -1]] = True

    width = nu * spacing
    expected_neff = np.sqrt(1 - (config.sim_config.em_consts["c"] / (2 * width * frequency)) ** 2)
    solver = FDFD_2D_mode_solver(
        frequency=frequency,
        du=spacing,
        dv=spacing,
        mode_index=0,
        eps_r_uu=eps_uu,
        eps_r_vv=eps_vv,
        eps_r_ww=eps_ww,
        mu_r_uu=mu_uu,
        mu_r_vv=mu_vv,
        mu_r_ww=mu_ww,
        pec_u_mask=pec_u,
        pec_v_mask=pec_v,
        pec_w_mask=pec_w,
        guess=-(expected_neff**2),
    )
    solver.solve()

    assert not np.any(solver.hu_constraint_mask)
    assert not np.any(solver.hv_constraint_mask)
    np.testing.assert_array_equal(solver.modal_Hu[pec_v], 0.0)
    np.testing.assert_array_equal(solver.modal_Hv[pec_u], 0.0)

    cell_hu = 0.5 * (solver.modal_Hu[:-1, :] + solver.modal_Hu[1:, :])
    cell_ev = 0.5 * (solver.modal_Ev[:-1, :] + solver.modal_Ev[1:, :])
    fitted_impedance = abs(np.vdot(cell_hu, cell_ev) / np.vdot(cell_hu, cell_hu))
    expected_impedance = solver.eta0 / solver.modal_real_neff
    assert fitted_impedance == pytest.approx(expected_impedance, rel=1e-3)


def test_rectangular_pmc_tm10_enforces_normal_e_and_matches_theory():
    nu, nv = 61, 41
    spacing = 0.1e-3
    frequency = 55e9

    eps_uu = np.ones((nu, nv + 1))
    eps_vv = np.ones((nu + 1, nv))
    eps_ww = np.ones((nu + 1, nv + 1))
    mu_uu = np.ones((nu + 1, nv))
    mu_vv = np.ones((nu, nv + 1))
    mu_ww = np.ones((nu, nv))

    pmc_u = np.zeros_like(mu_uu, dtype=bool)
    pmc_v = np.zeros_like(mu_vv, dtype=bool)
    pmc_w = np.zeros_like(mu_ww, dtype=bool)
    pmc_u[:, [0, -1]] = True
    pmc_v[[0, -1], :] = True
    pmc_w[[0, -1], :] = True
    pmc_w[:, [0, -1]] = True

    # Transverse PMC samples lie at cell centres, so their plane separation
    # is one cell smaller than the corresponding array extent.
    width = (nu - 1) * spacing
    expected_neff = np.sqrt(1 - (config.sim_config.em_consts["c"] / (2 * width * frequency)) ** 2)
    solver = FDFD_2D_mode_solver(
        frequency=frequency,
        du=spacing,
        dv=spacing,
        mode_index=0,
        eps_r_uu=eps_uu,
        eps_r_vv=eps_vv,
        eps_r_ww=eps_ww,
        mu_r_uu=mu_uu,
        mu_r_vv=mu_vv,
        mu_r_ww=mu_ww,
        pmc_u_mask=pmc_u,
        pmc_v_mask=pmc_v,
        pmc_w_mask=pmc_w,
        guess=-(expected_neff**2),
    )
    solver.solve()

    np.testing.assert_array_equal(solver.eu_constraint_mask, pmc_v)
    np.testing.assert_array_equal(solver.ev_constraint_mask, pmc_u)
    np.testing.assert_array_equal(solver.modal_Eu[pmc_v], 0.0)
    np.testing.assert_array_equal(solver.modal_Ev[pmc_u], 0.0)
    assert solver.modal_real_neff == pytest.approx(expected_neff, rel=1e-4)

    cell_eu = 0.5 * (solver.modal_Eu[:, :-1] + solver.modal_Eu[:, 1:])
    cell_hv = 0.5 * (solver.modal_Hv[:, :-1] + solver.modal_Hv[:, 1:])
    fitted_impedance = abs(np.vdot(cell_eu, cell_eu) / np.vdot(cell_eu, cell_hv))
    expected_impedance = solver.eta0 * solver.modal_real_neff
    assert fitted_impedance == pytest.approx(expected_impedance, rel=1e-3)


def test_default_guess_targets_magnetic_medium_fundamental():
    nu, nv = 30, 25
    epsilon = 4.0
    permeability = 4.0
    solver = FDFD_2D_mode_solver(
        frequency=10e9,
        du=0.5e-3,
        dv=0.5e-3,
        mode_index=0,
        eps_r_uu=np.full((nu, nv + 1), epsilon),
        eps_r_vv=np.full((nu + 1, nv), epsilon),
        eps_r_ww=np.full((nu + 1, nv + 1), epsilon),
        mu_r_uu=np.full((nu + 1, nv), permeability),
        mu_r_vv=np.full((nu, nv + 1), permeability),
        mu_r_ww=np.full((nu, nv), permeability),
    )

    assert solver.guess == pytest.approx(-(epsilon * permeability))
    solver.solve()

    assert solver.modal_real_neff == pytest.approx(
        np.sqrt(epsilon * permeability),
        rel=4e-2,
    )


def test_real_profile_alignment_canonicalizes_global_mode_sign():
    phase = np.exp(0.37j)
    aligned_fields = []
    for sign in (1.0, -1.0):
        solver = object.__new__(FDFD_2D_mode_solver)
        solver.num_modes = 1
        solver.Nu = 2
        solver.Nv = 2
        solver.du = 1.0
        solver.dv = 1.0
        solver.Eu = sign * phase * np.ones((2, 3, 1), dtype=np.complex128)
        solver.Ev = np.zeros((3, 2, 1), dtype=np.complex128)
        solver.Ew = np.zeros((3, 3, 1), dtype=np.complex128)
        solver.Hu = np.zeros((3, 2, 1), dtype=np.complex128)
        solver.Hv = sign * phase * np.ones((2, 3, 1), dtype=np.complex128)
        solver.Hw = np.zeros((2, 2, 1), dtype=np.complex128)

        solver._align_modes_for_real_profile_power()
        aligned_fields.append(
            tuple(
                field.copy()
                for field in (solver.Eu, solver.Ev, solver.Ew, solver.Hu, solver.Hv, solver.Hw)
            )
        )

    for positive, negative in zip(*aligned_fields):
        np.testing.assert_allclose(positive, negative, rtol=0, atol=1e-14)

    pivot_vector = np.concatenate((aligned_fields[0][0].ravel(), aligned_fields[0][1].ravel()))
    pivot = pivot_vector[np.argmax(np.abs(pivot_vector))]
    assert np.real(pivot) > 0


def test_small_reduced_system_uses_dense_eigensolve():
    solver = object.__new__(FDFD_2D_mode_solver)
    solver.num_modes = 2
    solver.guess = -4.0
    matrix = diags((-9.0, -4.0, -1.0), format="csr")

    eigenvalues, eigenvectors = solver._solve_reduced(matrix)

    np.testing.assert_allclose(eigenvalues, (-4.0, -1.0), rtol=0, atol=1e-12)
    assert eigenvectors.shape == (3, 2)


def test_sparse_eigensolve_retries_perturbed_singular_shift():
    solver = object.__new__(FDFD_2D_mode_solver)
    solver.mode_solver = "cpu"
    solver.num_modes = 1
    solver.guess = -4.0
    matrix = diags((-4.0, -2.0, -1.0), format="csr")

    eigenvalues, eigenvectors = solver._solve_reduced(matrix)

    np.testing.assert_allclose(eigenvalues, (-4.0,), rtol=0, atol=1e-12)
    assert eigenvectors.shape == (3, 1)

def _ritz_guide(shape, frequency, backend="cpu"):
    n, m = 20, (10 if shape in ("rectangular", "dielectric") else 20)
    x, y = np.ogrid[:n+1, :m+1]
    r2 = (x - n/2)**2 + (y - m/2)**2
    wall = (x == 0) | (x == n) | (y == 0) | (y == m)
    if shape in ("circular", "coax"):
        wall = r2 >= 9.5**2
    if shape == "coax":
        wall |= r2 <= 3.5**2
    er = 2.25 if shape == "dielectric" else 1.0
    return FDFD_2D_mode_solver(
        frequency=frequency, du=1e-3, dv=1e-3, mode_index=int(shape in ("square", "circular")),
        eps_r_uu=np.full((n, m+1), er), eps_r_vv=np.full((n+1, m), er),
        eps_r_ww=np.full((n+1, m+1), er), mu_r_uu=np.ones((n+1, m)),
        mu_r_vv=np.ones((n, m+1)), mu_r_ww=np.ones((n, m)),
        pec_u_mask=wall[1:, :] & wall[:-1, :], pec_v_mask=wall[:, 1:] & wall[:, :-1],
        pec_w_mask=wall, guess=-er-0.01, fdtd_dt=1.5e-12, propagation_spacing=1e-3,
        mode_solver=backend,
    )


def _check_ritz_guide(shape, backend="cpu"):
    from scipy.linalg import subspace_angles

    from gprMax.eigenmode_ritz_yee import _reconstruct

    low = _ritz_guide(shape, 4e9, backend)
    high = _ritz_guide(shape, 12e9, backend)
    low.solve()
    high.solve()
    ids = np.arange(low.num_modes)
    if low.num_modes == 2:
        # Both columns must survive a change of gauge inside a doublet.
        high.eigenvectors = high.eigenvectors @ (np.array([[1, 1j], [1j, 1]]) / np.sqrt(2))

    def projected(hz):
        trial = _ritz_guide(shape, hz)
        residual = _reconstruct(trial, trial._assemble_mode_operators(), low, high, ids)
        assert np.max(residual) < 1e-7
        return trial

    if shape in ("rectangular", "square", "dielectric"):
        # TE10 (also TE01 in the square) with both Yee difference symbols.
        index = 1.5 if shape == "dielectric" else 1.
        fc = np.arcsin(low.c * low.fdtd_dt * np.sin(np.pi/40) / (low.du * index)) / (np.pi * low.fdtd_dt)
        exact = projected(fc)
        assert (exact.operator_neff == 0).all() and not exact.power_valid.any()
        assert not projected(fc - 2e6).power_valid.any()
        assert projected(fc + 2e6).power_valid.all()
    elif shape == "coax":
        np.testing.assert_allclose(projected(7e9).operator_neff, 1, atol=1e-9)
    else:
        assert not low.power_valid.any() and high.power_valid.all()

    def columns(solver):
        fields = (solver.Eu, solver.Ev, solver.Ew, solver.Hu, solver.Hv, solver.Hw)
        return np.vstack([f.reshape(-1, len(ids)) * (1 if i < 3 else solver.eta0)
                          for i, f in enumerate(fields)])

    for hz in (6e9, 10e9):
        trial = projected(hz)
        direct = _ritz_guide(shape, hz)
        direct.solve()
        np.testing.assert_allclose(trial.eigenvalues, direct.eigenvalues, atol=1e-8, rtol=1e-8)
        np.testing.assert_array_equal(trial.power_valid, direct.power_valid)
        angles = subspace_angles(columns(direct), columns(trial))
        assert len(angles) == len(ids) and max(angles) < 1e-7


@pytest.mark.parametrize("shape", ["rectangular", "dielectric", "square", "circular", "coax"])
def test_projected_modes_across_cutoff(shape):
    _check_ritz_guide(shape)

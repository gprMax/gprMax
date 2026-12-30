"""Compare the native polynomial sampling against independent Cartesian data."""

from types import SimpleNamespace

import numpy as np
import pytest

from gprMax.dgtd.sar_cubes import _sampling_resolved, cubical_averages
from gprMax.sar_averaging import spatial_average_sar
from tests.dgtd.test_dgtd_native_ports import _box


def _phantom():
    op = _box()
    op.xyz *= 0.024
    op.inverse /= 0.024
    # A 48 mm x 24 mm x 24 mm homogeneous phantom. The electric loss
    # depends on position and on the phase of the interpolated field.
    monitor = SimpleNamespace(
        op=op, elements=np.arange(6), averaging_masses=(0.001, 0.010),
        density=np.full(6, 1000.0), measure=np.full(6, 2 * 0.024**3 / 6),
        sigma=np.tile([2.0, 3.0, 0.5], (2, 6, 1)),
    )
    field = np.zeros((2, 6, op.n, 3), complex)
    x = (op.ref.nodes @ op.xyz)[..., 0]
    field[0, ..., 0] = 1 + 10j * x
    field[0, ..., 1] = 2
    return monitor, field


def test_same_one_and_ten_gram_cubes_as_fdtd():
    monitor, field = _phantom()
    exact = (2 * (1 + 0.48**2 / 3) + 3 * 4) * 2
    power = np.array([exact * monitor.measure.sum(), np.nan])
    results = cubical_averages(monitor, field, np.array([2j, np.nan]), np.array([True, False]), power)
    for result, target in zip(results, monitor.averaging_masses, strict=True):
        assert result.target_mass == target
        assert np.isfinite(result.peak_sar[0]) and np.isnan(result.peak_sar[1])
        assert np.all(result.spacing <= np.cbrt(target / monitor.density.max()) / 4)
        assert np.isnan(result.sar[1]).all() and np.isnan(result.peak_position[1]).all()
        density = np.full(result.grid_shape, 1000.0)
        x = (np.arange(len(density))[:, None, None] + 0.5) * result.spacing[0]
        sar = (2 * (1 + (10 * x)**2) + 3 * 4) * 2 / density
        expected = spatial_average_sar(density, sar, result.spacing, target)
        assert len(result.cell_indices) == density.size
        for name in ("status", "averaging_mass", "averaging_volume", "orientation", "sar"):
            reference = getattr(expected, name)[tuple(result.cell_indices.T)]
            np.testing.assert_allclose(getattr(result, name)[0], reference, rtol=1e-10)
        assert result.peak_sar[0] == pytest.approx(expected.peak_sar)


@pytest.mark.parametrize(
    "peak_change, mass_error, power_error, expected",
    [
        (0.0199, 0.0099, 0.0099, True),
        (0.0201, 0.0, 0.0, False),
        (0.0, 0.0101, 0.0, False),
        (0.0, 0.0, 0.0101, False),
    ],
)
def test_internal_sampling_limits(peak_change, mass_error, power_error, expected):
    # Ignore an invalid spectral bin and accept a stable zero-power bin.
    resolved = _sampling_resolved(
        np.array([1.0 + peak_change, 0.0, np.nan]),
        np.array([1.0, 0.0, np.nan]),
        mass_error,
        np.array([power_error, 0.0, np.nan]),
        np.array([True, True, False]),
    )
    assert bool(resolved) == expected


def test_workspace_limit_warns_and_retains_the_last_grid(monkeypatch, caplog):
    monitor, field = _phantom()
    monkeypatch.setattr("gprMax.dgtd.sar_cubes._WORK_BYTES", 100_000)
    power = np.ones(2)
    one, _ = cubical_averages(monitor, field, np.ones(2), np.array([True, False]), power)
    assert np.isfinite(one.peak_sar[0])
    np.testing.assert_array_equal(one.grid_shape, (10, 5, 5))
    assert "workspace limit" in caplog.text


def test_discontinuous_material_uses_its_own_density_at_cube_boundaries():
    monitor, field = _phantom()
    monitor.averaging_masses = (0.001,)
    # x = 2z follows tetrahedron faces. Cell centres on this Cartesian
    # lattice lie strictly to one side of the discontinuity.
    centres = monitor.op.xyz.mean(axis=1)
    monitor.density[centres[:, 0] < 2 * centres[:, 2]] = 700
    field[0] = 0
    field[0, ..., 0] = 1
    monitor.sigma[0, :, 0] = monitor.density * 0.1
    power = np.array([0.05 * (monitor.measure @ monitor.density), np.nan])
    result, = cubical_averages(monitor, field, np.ones(2), np.array([True, False]), power)
    x, _, z = np.indices(result.grid_shape)
    rho = np.where((x + 0.5) * result.spacing[0] < 2 * (z + 0.5) * result.spacing[2], 700, 1000)
    expected = spatial_average_sar(rho, np.full(rho.shape, 0.05), result.spacing, 0.001)
    np.testing.assert_allclose(result.averaging_volume[0], expected.averaging_volume[tuple(result.cell_indices.T)])
    assert result.peak_sar[0] == pytest.approx(0.05)


def _layers(z, elements):
    """Stack 20 mm square boxes. Each layer consists of six tetrahedra."""
    op = _box()
    op.xyz = np.concatenate([
        op.xyz * [0.01, 0.02, top - bottom] + [0.0, 0.0, bottom]
        for bottom, top in zip(z, z[1:])
    ])
    op.physical_count = len(op.xyz)
    jac = (op.xyz[:, 1:] - op.xyz[:, :1]).transpose(0, 2, 1)
    op.inverse = np.linalg.inv(jac)
    monitor = SimpleNamespace(
        op=op, elements=elements, averaging_masses=(0.001,),
        density=np.full(len(elements), 1000.0), measure=abs(np.linalg.det(jac[elements])) / 6,
        sigma=np.ones((1, len(elements), 1)),
    )
    return monitor, np.ones((1, len(elements), op.n, 3), dtype=complex)


def test_face_cube_can_extend_into_surrounding_air(monkeypatch):
    # Two levels of tissue fit, but storing the surrounding air would
    # exceed the available memory before the second level.
    monkeypatch.setattr("gprMax.dgtd.sar_cubes._WORK_BYTES", 85_000)
    monitor, field = _layers([0, 0.015, 0.020, 0.035], np.arange(6, 12))
    power = np.array([1.5 * monitor.measure.sum()])
    result, = cubical_averages(monitor, field, np.ones(1), np.array([True]), power)
    assert result.peak_sar[0] == pytest.approx(0.0015)
    assert np.nanmax(result.averaging_volume[0]) > 0.01**3
    assert np.any((result.orientation[0] > 0) & (result.orientation[0] < 7))
    assert result.origin[2] < 0.015
    assert 0.015 < result.peak_position[0, 2] < 0.020
    assert np.any(np.all(result.cell_indices == result.peak_cell[0], axis=1))
    assert result.origin[2] + result.grid_shape[2] * result.spacing[2] <= 0.035 + 1e-12


def test_equal_coarse_peaks_do_not_hide_unsampled_loss(monkeypatch, caplog):
    monitor, field = _layers([0, 0.0098, 0.0102, 0.02], np.arange(18))
    monitor.sigma[0, :6] = monitor.sigma[0, 12:] = 0
    power = np.array([1.5 * monitor.measure[6:12].sum()])
    # Bound this test to the first three grids. All miss the lossy layer.
    monkeypatch.setattr("gprMax.dgtd.sar_cubes._WORK_BYTES", 1_500_000)
    result, = cubical_averages(monitor, field, np.ones(1), np.array([True]), power)
    np.testing.assert_array_equal(result.grid_shape, (16, 16, 16))
    assert result.peak_sar[0] == 0
    assert "workspace limit" in caplog.text

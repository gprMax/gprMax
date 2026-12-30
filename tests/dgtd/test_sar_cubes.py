"""Check fixed-mass DG cubes against analytic integrals and matching Yee volumes."""

from itertools import pairwise
from types import SimpleNamespace

import numpy as np
import pytest

from gprMax.dgtd.sar_cubes import cubical_averages
from gprMax.sar_averaging import INVALID, UNUSED, VALID, spatial_average_sar
from tests.dgtd.test_dgtd_native_ports import _box


def _layers(z, elements=None):
    """Stack 20 mm square boxes, each with six tetrahedra."""
    op = _box()
    op.xyz = np.concatenate(
        [
            op.xyz * [0.01, 0.02, top - bottom] + [0.0, 0.0, bottom]
            for bottom, top in pairwise(z)
        ]
    )
    op.physical_count = len(op.xyz)
    jac = (op.xyz[:, 1:] - op.xyz[:, :1]).transpose(0, 2, 1)
    op.inverse = np.linalg.inv(jac)
    if elements is None:
        elements = np.arange(len(op.xyz))
    monitor = SimpleNamespace(
        op=op,
        elements=elements,
        averaging_masses=(0.001,),
        density=np.full(len(elements), 1000.0),
        measure=abs(np.linalg.det(jac[elements])) / 6,
        sigma=np.ones((1, len(elements), 1)),
    )
    return monitor, np.ones((1, len(elements), op.n, 3), dtype=complex)


def _constant(monitor, field):
    loss = 0.5 * (monitor.sigma * abs(field[:, :, 0]) ** 2).sum(axis=2)
    return cubical_averages(
        monitor, field, np.ones(1), np.array([True]), loss * monitor.measure
    )


def _row(result, position):
    (index,) = np.flatnonzero(np.all(abs(result.position - position) < 1e-13, axis=1))
    return index


def test_one_and_ten_gram_cubes_match_analytic_field_and_fdtd():
    monitor, _ = _layers([0, 0.024])
    monitor.op.xyz[..., 0] *= 2.4
    monitor.op.xyz[..., 1] *= 1.2
    monitor.op.inverse /= [2.4, 1.2, 1.0]
    monitor.measure *= 2.4 * 1.2
    monitor.averaging_masses = (0.001, 0.010)
    monitor.sigma = np.tile([2.0, 3.0, 0.5], (2, 6, 1))
    field = np.zeros((2, 6, monitor.op.n, 3), complex)
    x = (monitor.op.ref.nodes @ monitor.op.xyz)[..., 0]
    field[0, ..., 0] = 1 + 10j * x
    field[0, ..., 1] = 2
    field[1] = np.nan
    # Exact mean x² over each tetrahedron using its four vertices.
    corners = monitor.op.xyz[:, :, 0]
    x2 = ((corners**2).sum(axis=1) + corners.sum(axis=1) ** 2) / 20
    power = np.array([(28 + 400 * x2) * monitor.measure, [np.nan] * 6])
    results = cubical_averages(
        monitor, field, np.array([2j, np.nan]), np.array([True, False]), power
    )
    # An odd number of Yee cells puts a cell at the same physical centre.
    density = np.full((31, 31, 31), 1000.0)
    spacing = np.array([0.048, 0.024, 0.024]) / 31
    x = (np.arange(31)[:, None, None] + 0.5) * spacing[0]
    local = (28 + 400 * x**2) / density
    for result, target in zip(results, monitor.averaging_masses, strict=True):
        assert result.target_mass == target
        assert np.isnan(result.sar[1]).all() and np.isnan(result.peak_position[1]).all()
        assert np.isnan(result.peak_sar[1]) and result.peak_cell[1] == -1
        assert (result.status[1] == INVALID).all()
        index = _row(result, (0.024, 0.012, 0.012))
        side = np.cbrt(target / 1000)
        exact = (28 + 400 * (0.024**2 + side**2 / 12)) / 1000
        assert result.orientation[0, index] == 7
        assert result.sar[0, index] == pytest.approx(exact, rel=1e-12)
        assert result.averaging_volume[0, index] == pytest.approx(side**3, rel=1e-12)
        assert result.averaging_mass[0, index] == pytest.approx(target, rel=1e-12)
        yee = spatial_average_sar(density, local, spacing, target)
        assert yee.sar[15, 15, 15] == pytest.approx(exact, rel=2e-5)


def test_oblique_density_and_loss_jump_inside_a_cube():
    monitor, field = _layers([0, 0.02])
    # x=z follows tetrahedron faces. The centre cube cuts equal volumes
    # from materials with different field amplitudes, density and loss.
    centres = monitor.op.xyz.mean(axis=1)
    left = centres[:, 0] < centres[:, 2]
    monitor.density[left] = 700
    monitor.density[~left] = 1300
    monitor.sigma[0, left] = 3
    field[0, ~left] = 2j
    (result,) = _constant(monitor, field)
    row = _row(result, (0.01, 0.01, 0.01))
    assert result.averaging_mass[0, row] == pytest.approx(0.001, rel=1e-9)
    assert result.averaging_volume[0, row] == pytest.approx(1e-6, rel=1e-9)
    assert result.sar[0, row] == pytest.approx(0.5 * (4.5 + 6) / 1000, rel=1e-9)


def test_thin_lossy_layer_contributes_its_entire_intersected_volume():
    monitor, field = _layers([0, 0.0098, 0.0102, 0.02])
    monitor.sigma[0, :6] = monitor.sigma[0, 12:] = 0
    (result,) = _constant(monitor, field)
    # A centred 10 mm cube includes all 0.4 mm of lossy material.
    assert result.peak_sar[0] == pytest.approx(1.5 * 0.0004 / 0.010 / 1000, rel=1e-10)
    assert np.nanmax(result.sar) == pytest.approx(result.peak_sar[0])


def test_face_cube_uses_host_background_but_only_tagged_mass():
    monitor, field = _layers([0, 0.005])
    # Without a host no 1 g cube can fit within this 5 mm tall domain.
    (unavailable,) = _constant(monitor, field)
    assert np.isnan(unavailable.peak_sar[0])
    monitor.op.xyz += (0.01, 0.01, 0.015)
    monitor.cube_domain = (np.zeros(3), np.full(3, 0.04))
    (result,) = _constant(monitor, field)
    assert result.peak_sar[0] == pytest.approx(0.0015)
    row = result.peak_cell[0]
    assert result.orientation[0, row] in range(1, 7)
    assert result.averaging_mass[0, row] == pytest.approx(0.001, rel=1e-9)
    assert result.averaging_volume[0, row] > 0.01**3
    np.testing.assert_array_equal(result.peak_position[0], result.position[row])


def test_insufficient_mass_preserves_missing_peak_and_no_own_cube():
    monitor, field = _layers([0, 0.002])
    (result,) = _constant(monitor, field)
    assert np.isnan(result.sar).all()
    assert np.isnan(result.peak_position).all() and np.isnan(result.peak_sar).all()
    assert result.peak_cell[0] == -1
    assert not result.orientation.any()
    assert (result.status == UNUSED).all()


@pytest.mark.parametrize("gap, accepted", [(0.001, True), (0.00101, False)])
def test_centred_cube_includes_exactly_ten_percent_background(gap, accepted):
    # Remove an internal layer. All six faces still touch tissue.
    monitor, field = _layers([0, 0.006, 0.006 + gap, 0.010, 0.020], np.r_[0:6, 12:24])
    monitor.averaging_masses = (0.0009,)
    (result,) = _constant(monitor, field)
    row = _row(result, (0.01, 0.01, 0.01))
    assert (result.status[0, row] == VALID) == accepted
    if accepted:
        assert result.averaging_volume[0, row] == pytest.approx(1e-6, rel=1e-9)


def test_frequency_sweep_keeps_independent_peaks_on_opposite_sides():
    monitor, field = _layers([0, 0.010, 0.020])
    field = np.repeat(field, 2, axis=0)
    field[0, 6:] = 0
    field[1, :6] = 0
    monitor.sigma = np.ones((2, 12, 1))
    power = 0.5 * (abs(field[:, :, 0]) ** 2).sum(axis=2) * monitor.measure
    (result,) = cubical_averages(
        monitor, field, np.array([1, 2j]), np.ones(2, bool), power * [[1], [4]]
    )
    np.testing.assert_allclose(result.peak_sar, [0.0015, 0.006], rtol=1e-9)
    np.testing.assert_array_equal(
        result.peak_position, result.position[result.peak_cell]
    )
    assert result.peak_position[0, 2] < 0.010 < result.peak_position[1, 2]

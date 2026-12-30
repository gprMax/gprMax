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

"""Checks for the independent analytical PEC-sphere Mie reference."""

from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.constants import c

from examples.rcs.mie_dielectric import (
    dielectric_mie_coefficients,
    dielectric_sphere_absorption_cross_section,
    dielectric_sphere_bistatic_rcs,
)
from examples.rcs.mie_pec import (
    pec_mie_amplitudes,
    pec_mie_coefficients,
    pec_sphere_bistatic_rcs,
)


@pytest.mark.unit
def test_solver_example_scores_both_planes_at_each_frequency():
    from examples.rcs.pec_sphere import compare_solvers as sphere

    angles = np.deg2rad(sphere.ANGLES)
    reference = sphere.mie_reference()
    for frequency, cuts in zip(sphere.FREQUENCIES, reference, strict=True):
        for polarisation, cut in zip(("perpendicular", "parallel"), np.split(cuts, 2)):
            expected = pec_sphere_bistatic_rcs(frequency, sphere.RADIUS, angles, polarisation=polarisation)
            assert_allclose(cut, expected, rtol=1e-12, atol=1e-18)

    # Scaling the RCS at one frequency must only affect its own percentage.
    sample = reference.copy()
    sample[-1] *= 1.05
    assert_allclose(sphere.angular_errors(sample, reference), [0, 0, 0, 0, 0, 0, 5])


def test_sphere_accuracy_requires_both_limits():
    from examples.rcs.pec_sphere import compare_solvers as sphere

    # One bad frequency can still leave the seven-frequency RMS below 0.1%.
    errors = np.zeros_like(sphere.FREQUENCIES)
    errors[0] = 0.21
    rms, peak, passed = sphere.score(errors)
    assert rms < sphere.RMS_LIMIT_PERCENT and peak > sphere.PEAK_LIMIT_PERCENT
    assert not passed
    assert not sphere.score(np.full_like(errors, 0.11))[2]
    assert sphere.score(np.full_like(errors, 0.09))[2]


def test_migration_sphere_results_match_recorded_cuts():
    """Recompute the migration guide's accuracy claims from its linear RCS data."""
    from examples.rcs.pec_sphere import compare_solvers as sphere

    path = Path(__file__).resolve().parents[2] / "docs/source/_includes/solver_sphere_rcs.csv"
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    ref = sphere.mie_reference()
    assert_allclose(data["frequency_Hz"], np.repeat(sphere.FREQUENCIES, ref.shape[1]))
    assert_allclose(data["angle_deg"], np.tile(sphere.ANGLES, 2 * len(sphere.FREQUENCIES)))
    planes = np.repeat(["xy", "xz"], len(sphere.ANGLES))
    np.testing.assert_array_equal(data["plane"], np.tile(planes, len(sphere.FREQUENCIES)))
    assert_allclose(data["mie_m2"].reshape(ref.shape), ref, rtol=1e-12)

    # Values rounded to the precision displayed in the guide, in percent.
    for name, expected_rms, expected_peak, meets_target in [
        ("fdtd", 8.3090, 10.4353, False),
        ("dgtd", 0.0298, 0.0377, True),
        ("hybrid", 0.0899, 0.1384, True),
        ("fdtd_coarse", 16.9640, 21.4921, False),
        ("hybrid_coarse", 0.2826, 0.4350, False),
        ("dgtd_coarse", 0.0845, 0.2113, False),
    ]:
        cuts = data[f"{name}_m2"].reshape(ref.shape)
        rms, peak, passed = sphere.score(sphere.angular_errors(cuts, ref))
        assert_allclose([rms, peak], [expected_rms, expected_peak], atol=5e-5, rtol=0)
        assert passed == meets_target


def test_forward_mie_amplitudes_are_polarisation_independent():
    perpendicular, parallel = pec_mie_amplitudes(1.3, [0.0])

    assert_allclose(perpendicular, parallel, rtol=1e-14)


def test_backscatter_rcs_matches_coefficient_identity():
    frequency = 5e9
    radius = 0.0075
    wavenumber = 2 * np.pi * frequency / c
    size_parameter = wavenumber * radius
    electric, magnetic = pec_mie_coefficients(size_parameter)
    orders = np.arange(1, electric.size + 1)
    backscatter_efficiency = (
        np.abs(np.sum((2 * orders + 1) * (-1) ** orders * (electric - magnetic))) ** 2
        / size_parameter**2
    )

    actual = pec_sphere_bistatic_rcs(frequency, radius, [np.pi], polarisation="perpendicular")[0]

    assert_allclose(actual / (np.pi * radius**2), backscatter_efficiency, rtol=2e-14)


def test_mie_rcs_is_finite_nonnegative_and_has_requested_shape():
    angles = np.linspace(0, np.pi, 181)
    result = pec_sphere_bistatic_rcs(5e9, 0.0075, angles)

    assert result.shape == angles.shape
    assert np.all(np.isfinite(result))
    assert np.all(result >= 0)
    assert np.max(result) > 0


def test_small_pec_sphere_backscatter_approaches_rayleigh_limit():
    radius = 1e-3
    size_parameter = 0.01
    frequency = size_parameter * c / (2 * np.pi * radius)
    actual = pec_sphere_bistatic_rcs(frequency, radius, [np.pi])[0]
    wavenumber = size_parameter / radius
    expected = 9 * np.pi * wavenumber**4 * radius**6

    assert_allclose(actual, expected, rtol=2e-4)


def test_dielectric_sphere_disappears_when_permittivity_matches_free_space():
    result = dielectric_sphere_bistatic_rcs(3e9, 0.01, 1.0, [0.0, np.pi])

    assert_allclose(result, 0, atol=1e-30)


def test_dielectric_backscatter_rcs_matches_coefficient_identity():
    frequency = 3e9
    radius = 0.012
    relative_permittivity = 4.0
    size_parameter = 2 * np.pi * frequency * radius / c
    electric, magnetic = dielectric_mie_coefficients(size_parameter, relative_permittivity)
    orders = np.arange(1, electric.size + 1)
    backscatter_efficiency = (
        np.abs(np.sum((2 * orders + 1) * (-1) ** orders * (electric - magnetic))) ** 2
        / size_parameter**2
    )

    actual = dielectric_sphere_bistatic_rcs(
        frequency,
        radius,
        relative_permittivity,
        [np.pi],
    )[0]

    assert_allclose(actual / (np.pi * radius**2), backscatter_efficiency, rtol=2e-14)


def test_small_dielectric_sphere_backscatter_approaches_rayleigh_limit():
    radius = 1e-3
    relative_permittivity = 4.0
    size_parameter = 0.01
    frequency = size_parameter * c / (2 * np.pi * radius)
    actual = dielectric_sphere_bistatic_rcs(
        frequency,
        radius,
        relative_permittivity,
        [np.pi],
    )[0]
    wavenumber = size_parameter / radius
    contrast = (relative_permittivity - 1) / (relative_permittivity + 2)
    expected = 4 * np.pi * wavenumber**4 * radius**6 * abs(contrast) ** 2

    assert_allclose(actual, expected, rtol=2e-4)


def test_lossless_dielectric_sphere_has_zero_absorption():
    actual = dielectric_sphere_absorption_cross_section(1e9, 0.01, 4.0)

    assert actual == pytest.approx(0.0, abs=2e-18)


def test_passive_lossy_dielectric_sphere_has_positive_absorption():
    actual = dielectric_sphere_absorption_cross_section(1e9, 0.01, 4.0 - 0.5j)

    assert np.isfinite(actual)
    assert actual > 0


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"frequency": 0, "radius": 1, "scattering_angles": [0]}, "frequency"),
        ({"frequency": 1, "radius": 0, "scattering_angles": [0]}, "radius"),
        (
            {
                "frequency": 1,
                "radius": 1,
                "scattering_angles": [0],
                "polarisation": "unknown",
            },
            "polarisation",
        ),
    ],
)
def test_mie_reference_rejects_invalid_inputs(kwargs, match):
    with pytest.raises(ValueError, match=match):
        pec_sphere_bistatic_rcs(**kwargs)


@pytest.mark.parametrize(
    "permittivity,match",
    [
        (0, "positive real part"),
        (4 + 0.1j, "non-positive imaginary part"),
        (np.nan, "finite"),
    ],
)
def test_dielectric_mie_reference_rejects_invalid_permittivity(permittivity, match):
    with pytest.raises(ValueError, match=match):
        dielectric_sphere_bistatic_rcs(1, 1, permittivity, [0])

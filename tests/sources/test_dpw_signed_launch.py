"""Regression tests for reflections of a homogeneous discrete plane wave."""

from itertools import product

import h5py
import numpy as np
import pytest

import gprMax
from gprMax.sources import DiscretePlaneWave


# Twice the Yee offsets for Ex, Ey, Ez, Hx, Hy, Hz.
STAGGER = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 1, 1], [1, 0, 1], [1, 1, 0]])
SIZE = np.array([22, 24, 26])


@pytest.mark.unit
def test_angle_search_reflects_the_same_rational_vector():
    """Previously the same 45/30-degree ray gave M=2162 or 999 after reflection."""
    wave = DiscretePlaneWave.__new__(DiscretePlaneWave)
    dl = (0.013, 0.017, 0.023)
    reference, *_ = wave.find_dpw_integers_optimized(45, 30, dl, 0.05)
    for sx, sy, sz in product((1, -1), repeat=3):
        theta = 45 if sz > 0 else 135
        phi = 30 if sx > 0 else 150
        if sy < 0:
            phi = 360 - phi
        m, _, _, error = wave.find_dpw_integers_optimized(theta, phi, dl, 0.05)
        np.testing.assert_array_equal(m, reference * (sx, sy, sz))
        assert error <= 0.05


@pytest.mark.unit
def test_signed_line_bounds():
    """Every physical Yee sample is evolved, never prescribed or in the tail PML."""
    line = DiscretePlaneWave.__new__(DiscretePlaneWave)
    line.pml_length = 100
    for vector in product(range(-6, 7), repeat=3):
        if not any(vector):
            continue
        m = np.array(vector, dtype=np.int32)
        width = max(abs(m))
        line.m = np.append(m, width)
        line.max_m = width
        line._configure_homogeneous_line(SIZE)

        # For a staggered axis the last physical base index is N-1, not N.
        first = np.where(m < 0, SIZE - STAGGER, 0)
        last = np.where(m < 0, 0, SIZE - STAGGER)
        offsets = np.concatenate((line.source_offsets_e, line.source_offsets_h))
        assert np.array_equal((first - line.origin) @ m, width + offsets)
        assert np.all((last - line.origin) @ m < line.length - width - line.pml_length)
        assert np.array_equal(2 * offsets + STAGGER @ m, STAGGER @ abs(m))


def _reflected_trace(path, vector, signs, waveform, *, angles=False, dl=(0.02,) * 3, **options):
    """Compare the same physical probes after reflecting the model, including stagger."""
    m = np.array(vector) * signs
    # Mirror the polarisation vector, not just the propagation vector.
    psi = np.deg2rad(37)
    psi = np.degrees(np.arctan2(signs[2] * np.sin(psi), signs[0] * signs[1] * np.cos(psi))) % 360

    def point(index):
        return tuple(np.asarray(index) * dl)

    scene = gprMax.Scene()
    scene.add(gprMax.OMPThreads(n=1))
    scene.add(gprMax.Discretisation(p1=dl))
    scene.add(gprMax.Domain(p1=point(SIZE)))
    scene.add(gprMax.PMLThickness(thickness=3))
    scene.add(gprMax.TimeWindow(iterations=240))
    scene.add(gprMax.Waveform(wave_type=waveform, amp=1, freq=300e6, id="w"))
    source = dict(p1=point(6), p2=point(SIZE - 6), psi=psi, waveform_id="w")
    if angles:
        x, y, z = m / dl
        theta = np.degrees(np.arctan2(np.hypot(x, y), z))
        phi = np.degrees(np.arctan2(y, x)) % 360
        scene.add(gprMax.DiscretePlaneWaveAngles(theta=theta, phi=phi, **source))
    else:
        scene.add(gprMax.DiscretePlaneWaveVector(m_vec=tuple(m), **source))

    # Two total-field probes and one in the scattered field.
    probes = np.array([[8, 9, 9], [13, 14, 14], [4, 10, 11]])[:, None, :]
    positions = np.where(signs < 0, SIZE - probes - STAGGER, probes)
    unique, indices = np.unique(positions.reshape(-1, 3), axis=0, return_inverse=True)
    for i, position in enumerate(unique):
        scene.add(gprMax.Rx(p1=point(position), id=f"p{i}"))

    gprMax.run(scenes=[scene], outputfile=path, hide_progress_bars=True, log_level=40, **options)
    with h5py.File(path.with_suffix(".h5")) as output:
        receivers = {rx.attrs["Name"]: rx for rx in output["rxs"].values()}
        names = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")
        fields = np.array(
            [[receivers[f"p{i}"][name][:] for i, name in zip(row, names)] for row in indices.reshape(-1, 6)]
        )
    # E is a polar vector and H an axial vector.
    parity = np.concatenate((signs, np.prod(signs) * signs))
    return fields * parity[None, :, None]


@pytest.mark.integration
@pytest.mark.parametrize("vector,waveform", [((2, 3, 5), "ricker"), ((1, 1, 1), "impulse")])
def test_all_incoming_corners_match(tmp_path, vector, waveform):
    reference = None
    for signs in product((1, -1), repeat=3):
        trace = _reflected_trace(tmp_path / "mirror", vector, np.array(signs), waveform, cpu_precision="double")
        if reference is None:
            reference = trace
        for components in (slice(0, 3), slice(3, 6)):
            peak = np.max(np.abs(reference[:2, components]))
            assert peak > 1e-8
            assert np.max(np.abs(trace[2, components])) < 1e-10 * peak
            assert np.max(np.abs(trace[:2, components] - reference[:2, components])) < 1e-10 * peak


@pytest.mark.integration
@pytest.mark.parametrize("vector", [(1, 0, 0), (0, 1, 0), (0, 0, 1), (2, 3, 5), (1, 0, 41)])
def test_negative_angles_match_positive_vector(tmp_path, vector):
    """Check the angle mapper and unequal-cell metric, including near-axis incidence."""
    options = dict(dl=(0.013, 0.017, 0.023), cpu_precision="double")
    signs = np.where(np.array(vector) > 0, -1, 1)
    positive = _reflected_trace(tmp_path / "vector", vector, np.ones(3, int), "ricker", **options)
    negative = _reflected_trace(tmp_path / "angles", vector, signs, "ricker", angles=True, **options)
    np.testing.assert_allclose(negative, positive, atol=1e-12, rtol=1e-10)

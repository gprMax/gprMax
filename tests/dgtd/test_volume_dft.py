"""Compare streaming DGTD volume spectra with direct time-domain probe sums."""

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.volume_dft import DGTDVolumeDFT
from tests.dgtd.test_dgtd_api import short_tet as short_tet
from tests.dgtd.test_native_studies import DEVICES, POINT, _run, _tet


@pytest.mark.integration
@pytest.mark.parametrize("device", DEVICES)
def test_volume_dft_matches_probe_and_masks_outside(short_tet, tmp_path, request, device):
    scene = _tet(short_tet, steps=70)
    scene.add(g.Waveform(wave_type="user", id="pulse", user_func=lambda t: np.exp(-t / 2e-11)))
    scene.add(g.HertzianDipole(POINT, "z", "pulse"))
    scene.add(g.Rx((0.003, 0.002, 0.001)))
    frequencies = np.array([0.55e9, 0.84e9])
    scene.dgtd_domain.add(DGTDVolumeDFT((0, 0, 0), (0.006, 0.004, 0.002), (3, 3, 3), frequencies))
    _run(scene, tmp_path / "volume", request=request, device=device)
    with h5py.File(tmp_path / "volume.h5") as h:
        dt, n = h.attrs["dt"], h.attrs["Iterations"]
        weights = dt * np.exp(-2j * np.pi * frequencies[:, None] * dt * np.arange(n))
        result = h["volume_dft"]
        np.testing.assert_array_equal(result["frequency_hz"], frequencies)
        np.testing.assert_allclose(result["x_m"], [0, 0.003, 0.006])
        assert result.attrs["samples"] == n
        assert result["valid"][1, 1, 1] and not result["valid"][2, 2, 2]
        for field in "EH":
            samples = np.array([h[f"rxs/rx1/{field}{a}"][:] for a in "xyz"])
            reference = weights @ samples.T
            assert np.linalg.norm(reference) > 0
            np.testing.assert_allclose(
                result[field][:, 1, 1, 1],
                reference,
                rtol=1e-7,
                atol=np.linalg.norm(reference) * 1e-10,
            )
            assert np.isnan(result[field][:, 2, 2, 2]).all()


def test_volume_grid_validation():
    with pytest.raises(ValueError, match="increasing"):
        DGTDVolumeDFT((0, 0, 0), (1, 1, 1), (3, 3, 3), [1e9, 1e9])
    with pytest.raises(ValueError, match="grid points"):
        DGTDVolumeDFT((0, 0, 0), (1, 1, 1), (2, 1, 2), [1e9])

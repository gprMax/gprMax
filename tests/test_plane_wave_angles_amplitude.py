"""Incident amplitude of oblique discrete plane waves (DiscretePlaneWaveAngles).

Regression test for the hard-source retarded-time offsets of the auxiliary 1D
grid. A Yee component at fractional offset delta maps to 1D node
n = m . (r - origin), whose distance along the propagation direction is
ds * (n + m . delta) with the *signed* rational vector m. Using |m| instead
displaced the E and H source samples relative to each other whenever m had
mixed signs, so the launched wave was too small (e.g. 0.925 of the requested
amplitude for theta = 165, phi = 0, psi = 90, where m = (11, 0, -41)).
"""

import contextlib
import io

import h5py
import numpy as np
import pytest

import gprMax


def _peak_incident_E(tmp_path, theta, phi, psi):
    dx = 0.05
    scene = gprMax.Scene()
    for obj in (
        gprMax.Title(name="dpw_amplitude"),
        gprMax.Domain(p1=(3.0, 2.0, 3.0)),
        gprMax.Discretisation(p1=(dx, dx, dx)),
        gprMax.TimeWindow(time=80e-9),
        gprMax.PMLThickness(thickness=10),
        gprMax.Waveform(wave_type="gauspulse", amp=1, freq=150e6, id="w"),
        gprMax.DiscretePlaneWaveAngles(
            theta=theta, phi=phi, psi=psi, p1=(0.8, 0.8, 0.8), p2=(2.2, 1.2, 2.2), waveform_id="w"
        ),
        gprMax.Rx(p1=(1.5, 1.0, 1.5), outputs=["Ex", "Ey", "Ez"]),
    ):
        scene.add(obj)
    out = tmp_path / f"dpw_{theta:g}_{phi:g}_{psi:g}.h5"
    with contextlib.redirect_stdout(io.StringIO()):
        gprMax.run(scenes=[scene], n=1, outputfile=str(out))
    with h5py.File(out) as f:
        rx = f["rxs"][list(f["rxs"])[0]]
        E = np.sqrt(sum(rx[c][:].astype(float) ** 2 for c in ("Ex", "Ey", "Ez")))
    return E.max()


@pytest.mark.parametrize(
    "theta, phi, psi",
    [
        (165.0, 0.0, 90.0),  # m = (+, 0, -): previously 0.925
        (15.0, 180.0, 90.0),  # m = (-, 0, +)
        (165.0, 180.0, 90.0),  # m = (-, 0, -)
        (15.0, 0.0, 90.0),  # m = (+, 0, +)
        (165.0, 0.0, 0.0),  # s-polarisation control
    ],
)
def test_angles_plane_wave_incident_amplitude(tmp_path, theta, phi, psi):
    assert _peak_incident_E(tmp_path, theta, phi, psi) == pytest.approx(1.0, abs=0.01)

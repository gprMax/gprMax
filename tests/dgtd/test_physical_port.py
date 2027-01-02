"""A physical launch and its modal reference plane may share the same cut."""

from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from scipy.constants import epsilon_0, mu_0

import gprMax as g
from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.hp import _pin
from gprMax.dgtd.native_ports import NativePorts
from tests.dgtd.test_dgtd_vector_modes import _second_mode_guide


@pytest.mark.parametrize("driven", [False, True])
def test_physical_port_without_launch_offset(tmp_path, driven):
    op, _, fill, a, b = _second_mode_guide(False)
    z0, freq = 0.03, 14.5e9
    omega = 2 * np.pi * freq
    dt, steps = 1 / (16 * freq), 128
    objects = [
        g.EigenmodeBand(id="band", fmin=freq, fmax=freq, points=1),
        g.EigenmodePort(
            port=1, p1=(0, 0, z0), p2=(a, b, z0), direction="+", modes=2, matched=False
        ),
    ]
    if driven:
        objects.append(g.EigenmodeExcitation(port=1, mode=2, waveform="tone"))
    tone = SimpleNamespace(freq=freq, calculate_value=lambda t, dt: np.cos(omega * t))
    state, rhs = np.zeros(op.size), np.zeros(op.size)
    ports = NativePorts(
        objects, op, OpenMP(1), state, rhs, dt, steps, {"tone": tone}, integration_dt=op.dt_limit
    )

    # Locate the tetrahedra sharing a triangular face on the cut independently
    # of the port. Both sides must stay protected even in a passive study case.
    z = op.xyz[..., 2]
    face = np.count_nonzero(np.isclose(z, z0), axis=1) == 3
    device = z.mean(axis=1) > z0
    pinned, fast, _ = _pin(op, objects, [], [])
    for side in (device, ~device):
        cells = np.flatnonzero(face & side)
        assert cells.size and pinned[cells].all() and fast[cells].all()
        with pytest.raises(ValueError, match="overlap the native PML"):
            ports.assert_outside_pml(op, cells * op.n)

    # Only the device side carries the superposed TE20 waves at the launch.
    reflected = 0.25 + 0.2j
    beta = np.sqrt(omega**2 * mu_0 * (epsilon_0 - 1j * fill.se / omega) - (2 * np.pi / a) ** 2)
    shape = np.sin(2 * np.pi * (op.ref.nodes @ op.xyz)[..., 0] / a)
    shape[~device] = 0
    fields = state.reshape(op.k, op.n, 6)
    ports.stage(5 * dt)
    assert np.any(rhs) == driven
    for j in range(steps):
        phase = np.exp(1j * omega * j * dt)
        fields[..., 1] = shape * ((1 + reflected) * phase).real
        fields[..., 3] = -shape * ((1 - reflected) * phase * beta / (omega * mu_0)).real
        ports.sample(j, j * dt)

    with h5py.File(tmp_path / "run.h5", "w") as h5:
        ports.write_hdf5(h5.create_group("dgtd"))
        assert "eigenmode_ports" not in h5
        out = h5["dgtd/eigenmode_ports/port1"]
        assert out.attrs["Termination"] == "Domain boundary"
        assert out.attrs["LaunchOffset_m"] == out.attrs["PMLThickness_m"] == 0
        if driven:
            assert out["coefficient_valid_S"][:].all()
            np.testing.assert_allclose(out["S"][:, 0], [0, reflected], atol=1e-3)
        else:
            assert "S" not in out

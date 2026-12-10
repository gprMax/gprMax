"""Independent checks on the aperture spectrum, reciprocal projection, and repeated roots."""

from dataclasses import replace
from itertools import permutations
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from scipy.constants import c, epsilon_0, mu_0
from scipy.optimize import root

import gprMax as g
from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.native_ports import NativePorts
from gprMax.dgtd.operator import DGOperator
from gprMax.materials import Material
from gprMax.dgtd.vector_modes import ApertureFEM
from gprMax.dgtd.vector_port import _drive_signals, _power_and_duals


def rectangle(nx, ny, *, lossy=False, loaded=False, square=False):
    a, b = 0.02286, 0.02286 if square else 0.01016
    points = np.array([(x, y) for x in np.linspace(0, a, nx + 1) for y in np.linspace(0, b, ny + 1)])
    faces = []
    for i in range(nx):
        for j in range(ny):
            k = (ny + 1) * i + j
            corners = [k, k + ny + 1, k + ny + 2, k + 1]
            centre = len(points)
            points = np.vstack((points, points[corners].mean(axis=0)))
            faces.extend((v, corners[(s + 1) % 4], centre) for s, v in enumerate(corners))
    faces = np.array(faces)
    eps = epsilon_0 * np.where(loaded & (points[faces, 0].mean(axis=1) < a / 2), 2.45, 1.0)
    se, sm = (0.08, 400.0) if lossy else (0.0, 0.0)
    medium = np.column_stack(np.broadcast_arrays(1 / eps, 1 / mu_0, se / eps, sm / mu_0, np.sqrt(mu_0 / eps)))
    return ApertureFEM(points, faces, medium, np.eye(3))


@pytest.mark.parametrize("lossy", [False, True])
def test_wr90_propagation_constant_and_modal_impedance(lossy):
    fem = rectangle(10, 6, lossy=lossy)
    omega = 2 * np.pi * 10e9
    eps = epsilon_0 - 1j * (0.08 if lossy else 0) / omega
    mu = mu_0 - 1j * (400.0 if lossy else 0) / omega
    beta = np.sqrt(omega**2 * eps * mu - (np.pi / 0.02286) ** 2)
    frame = fem.solve(10e9, 2)
    np.testing.assert_allclose(frame.beta[0], beta, rtol=0.003)
    assert frame.beta[1].imag < 0
    mass = (fem.area * fem.length**2)[:, None, None] * (1 + np.eye(3)) / 12
    _, _, _, _, z, power = _power_and_duals(frame.electric, frame.magnetic, mass)
    np.testing.assert_allclose(z[0], omega * mu / beta, rtol=0.003)
    assert power[0] == (not lossy)


def test_degenerate_square_guide_tracks_rotated_nonorthogonal_pair():
    fem = rectangle(6, 6, square=True)
    reference = fem.track(fem.solve(10e9, 3))
    assert abs(reference.beta[0] / reference.beta[1] - 1) < 1e-8
    change = np.array([[1 + 1j, -0.3], [0.5j, 1.7 - 0.1j]])

    def rotate(x):
        out = x.copy()
        out[:2] = np.einsum("ifqd,ij->jfqd", x[:2], change)
        return out

    candidate = replace(
        reference,
        electric=rotate(reference.electric),
        magnetic=rotate(reference.magnetic),
        longitudinal_e=rotate(reference.longitudinal_e),
        longitudinal_h=rotate(reference.longitudinal_h),
    )
    aligned = fem.track(candidate, reference)
    np.testing.assert_allclose(aligned.overlap, 1, atol=1e-10)
    np.testing.assert_allclose(aligned.electric, reference.electric, atol=1e-10)
    np.testing.assert_allclose(aligned.magnetic, reference.magnetic, atol=1e-12)


def test_quadrature_launch_keeps_signed_complex_phase():
    dt = 0.001
    t = dt * np.arange(1000)
    envelope = np.exp(-(((t - 0.5) / 0.09) ** 2))
    carrier = np.exp(2j * np.pi * 32 * t)
    profiles = np.array([[1 + 0j, -1j, 0.3 + 0.65j]])
    signals = list(_drive_signals(envelope * carrier.real, dt, [32.0], profiles))
    np.testing.assert_allclose(signals, (profiles.T * envelope * carrier).real, atol=1e-10)


def test_second_mode_port_reference_and_network_column(tmp_path):
    a, b, freq = 0.02286, 0.01016, 14.5e9
    axes = [np.linspace(0, a, 9), np.linspace(0, b, 5), [0, 0.02, 0.025, 0.03, 0.05]]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    ids = np.arange(points.size // 3).reshape(points.shape[:-1])
    base = np.indices(tuple(np.array(ids.shape) - 1)).reshape(3, -1).T
    tets = []
    for order in permutations(range(3)):
        path = np.vstack((np.zeros(3, int), np.cumsum(np.eye(3, dtype=int)[list(order)], axis=0)))
        tets.extend(ids[tuple((base[:, None] + path).transpose(2, 0, 1))])
    tets = np.asarray(tets)
    faces, counts = np.unique(
        np.sort(np.concatenate([np.delete(tets, i, axis=1) for i in range(4)])), axis=0, return_counts=True
    )
    exterior = faces[counts == 1]
    mesh = dict(
        vertices=points.reshape(-1, 3),
        tet=tets,
        tri=exterior,
        tet_names=["fill"],
        tri_names=["pec"],
        tet_group=np.zeros(len(tets), int),
        tri_group=np.zeros(len(exterior), int),
    )
    fill = Material(0, "fill")
    fill.se = 0.08
    op = DGOperator(
        mesh, SimpleNamespace(order=2, materials={}, boundaries={}, courant=0.7), [fill], {}, epsilon_0, mu_0
    )
    port = g.EigenmodePort(
        port=1, direction="+", modes=2, pml_backing=0.018, launch_offset=0.005, p1=(0, 0, 0.03), p2=(a, b, 0.03)
    )
    signal = SimpleNamespace(freq=freq, calculate_value=lambda t, dt: np.cos(2 * np.pi * freq * t))
    band = g.EigenmodeBand(id="test", fmin=freq, fmax=freq, points=1)
    drive = g.EigenmodeExcitation(port=1, mode=2, waveform="tone")
    steps, dt = 128, 1 / (16 * freq)
    state = np.zeros(op.size)
    rhs = np.zeros_like(state)
    ports = NativePorts(
        [band, port, drive], op, OpenMP(1), state, rhs, dt, steps, {"tone": signal}, integration_dt=op.dt_limit
    )
    omega = 2 * np.pi * freq
    beta = np.sqrt(omega**2 * mu_0 * (epsilon_0 - 1j * fill.se / omega) - (2 * np.pi / a) ** 2)
    shape = np.sin(2 * np.pi * (op.ref.nodes @ op.xyz)[..., 0] / a)
    reflected = 0.25 + 0.2j
    u = state.reshape(op.k, op.n, 6)
    ports.stage(5 * dt)
    assert np.any(rhs)
    for j in range(steps):
        phase = np.exp(1j * omega * j * dt)
        u[..., 1] = shape * ((1 + reflected) * phase).real
        u[..., 3] = -shape * ((1 - reflected) * phase * beta / (omega * mu_0)).real
        ports.sample(j, j * dt)
    with h5py.File(tmp_path / "port.h5", "w") as h5:
        ports.write_hdf5(h5)
        output = h5["eigenmode_ports/port1"]
        assert output.attrs["ExcitationMode"] == 2
        assert output["S"].shape == (2, 1) and output["coefficient_valid_S"][:].all()
        assert not output["power_wave_valid_S"][:].any()
        np.testing.assert_allclose(output["S"][1, 0], reflected, atol=0.035)
        assert abs(output["S"][0, 0]) < 0.03


def test_partially_loaded_guide_and_complex_reciprocal_projection():
    fem = rectangle(10, 6, loaded=True, lossy=True)
    f = 14e9
    frame = fem.track(fem.solve(f, 3))
    assert np.all((frame.beta.real > 0) & (frame.beta.imag < 0))
    assert frame.beta[0].real < 2 * np.pi * f * np.sqrt(2.45) / c
    # For a slab filling half the width, the fundamental has only Ey. Match
    # Ey and its normal derivative across the dielectric interface.
    omega = 2 * np.pi * f
    k2 = omega**2 * (mu_0 - 400j / omega) * (epsilon_0 * np.array([2.45, 1]) - 0.08j / omega)

    def dispersion(x):
        q = np.sqrt(k2 - complex(*x) ** 2)
        value = np.sum(q / np.tan(q * 0.02286 / 2))
        return [value.real, value.imag]

    # Start at the first half-sinusoid of the more strongly guiding slab.
    estimate = np.sqrt(k2[0] - (np.pi / (0.75 * 0.02286)) ** 2)
    reference = root(dispersion, [estimate.real, estimate.imag])
    assert reference.success
    np.testing.assert_allclose(frame.beta[0], complex(*reference.x), rtol=0.003)
    # Higher modes of the asymmetric section have both axial components.
    assert any(
        np.linalg.norm(ez) > 0.01 and np.linalg.norm(hz) > 1e-5
        for ez, hz in zip(frame.longitudinal_e, frame.longitudinal_h)
    )
    mass = (fem.area * fem.length**2)[:, None, None] * (1 + np.eye(3)) / 12
    E, H, dual_h, dual_e, _, _ = _power_and_duals(frame.electric, frame.magnetic, mass)
    a, b = np.array([1 + 0.2j, 0.4j, 0.21]), np.array([0.3j, 0.06, -0.12j])
    e = np.einsum("m,mfqd->fqd", a + b, E)
    h = np.einsum("m,mfqd->fqd", a - b, H)
    v = np.einsum("fqd,mfqd->m", e, mass @ dual_h)
    i = np.einsum("fqd,mfqd->m", h, mass @ dual_e)
    np.testing.assert_allclose((v + i) / 2, a, atol=1e-11)
    np.testing.assert_allclose((v - i) / 2, b, atol=1e-11)

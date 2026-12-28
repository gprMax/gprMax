"""Power at a magnetic frill, including the Maxwell flux on the driven PEC face."""

from types import SimpleNamespace

import numpy as np
import pytest

from gprMax import MagneticFrillSource
from gprMax.dgtd.backends import CUDA, OpenMP
from gprMax.dgtd.frill import aperture
from gprMax.dgtd.geometry import mass_matrices
from gprMax.dgtd.native_ports import _Lumped
from gprMax.dgtd.operator import DGOperator
from gprMax.materials import Material


def _fixture():
    # One element with the annulus entirely in the face opposite vertex 3.
    mesh = {
        "vertices": np.array([[-2, -1, 0], [2, -1, 0], [0, 2, 0], [0, 0, 1]], float),
        "tet": np.arange(4)[None, :],
        "tet_names": np.array(["fill"]),
        "tet_group": np.array([0]),
        "tri": np.array([np.delete(np.arange(4), f) for f in range(4)]),
        "tri_names": np.array(["wall"]),
        "tri_group": np.zeros(4, int),
    }
    wire = {"p1": (0, 0, 0), "p2": (0, 0, 0.5), "radius": 0.2}
    spec = SimpleNamespace(
        order=4,
        boundaries={"wall": "pec"},
        materials={},
        courant=0.75,
        solid_cad={"solids": [("ThinWire", wire)]},
        origin=np.zeros(3),
        length_scale=1.0,
    )
    return DGOperator(mesh, spec, [Material(0, "fill")], {}, 1.0, 4.0)


def _check_power(op, backend):
    # eta=2 and Zcoax=log(2)/pi give b=2a. The trace H_phi=rho has an
    # analytic current. E is radial and vanishes on the three other faces.
    z = np.log(2) / np.pi
    dt = op.dt_limit / 10
    source = MagneticFrillSource(
        p1=(0, 0, 0), polarisation="z", zcoax=z, waveform_id="pulse", start=0, stop=dt / 2
    )
    current = np.pi * (0.4**2 - 0.2**2) / np.log(2)
    xy = op.ref.nodes @ op.xyz[0, :, :2]
    field = np.zeros((op.n, 6))
    field[:, :2] = 27 * op.ref.nodes[:, :3].prod(axis=1, keepdims=True) * xy
    field[:, 3:5] = xy[:, ::-1] * [-1, 1]
    state, rhs = backend.buffer(field.ravel()), backend.zeros(op.size)
    waveform = SimpleNamespace(calculate_value=lambda t, dt: 1.0)
    feed = aperture(op, source)
    port = _Lumped(source, 1, op, backend, state, rhs, dt, 2, {"pulse": waveform}, dt, False)
    assert port.frill is feed
    flux = backend.zeros(24 * op.nf) if isinstance(backend, OpenMP) else None
    evaluate = backend.maxwell(op, state, backend.zeros(1), flux, rhs)
    mass = mass_matrices(op, [0])[0]
    for time, incident in ((0.0, 1.0), (dt, 0.0)):
        # A gated-off line still absorbs Z I². No additional |Et|²/eta
        # should be lost in the homogeneous PEC flux under the aperture.
        evaluate()
        port.stage(time)
        rate = rhs.get() if hasattr(rhs, "get") else rhs
        power = np.sum(field * (mass @ rate.reshape(field.shape)) * [1, 1, 1, 4, 4, 4])
        assert power == pytest.approx((2 * incident - z * current) * current, abs=1e-11)
    np.testing.assert_array_equal(op.wall[0, :, 0], [0, 0, 0, -1])


def test_frill_wall_power():
    _check_power(_fixture(), OpenMP(1))


@pytest.mark.gpu
def test_frill_wall_power_cuda(gpu_device, monkeypatch):
    from pycuda import driver, gpuarray
    from pycuda.compiler import SourceModule

    from gprMax import config

    op = _fixture()
    monkeypatch.setattr(config, "sim_config", SimpleNamespace(devices={"nvcc_opts": ["-w"]}))
    context = driver.Device(gpu_device).make_context()
    try:
        grid = SimpleNamespace(
            gpuarray=gpuarray, Ex=np.empty(1), dgtd_geometry=SimpleNamespace(op=op)
        )
        _check_power(op, CUDA(SimpleNamespace(grid=grid, source_module=SourceModule)))
    finally:
        context.pop()
        context.detach()

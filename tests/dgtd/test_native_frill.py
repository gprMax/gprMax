"""Magnetic coax aperture projection, passive feedback and port readback."""

from importlib.util import find_spec
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from scipy.constants import epsilon_0, mu_0

import gprMax as g
import gprMax.config as config
from gprMax.dgtd.frill import aperture
from gprMax.dgtd.geometry import mass_matrices
from gprMax.dgtd.antenna_power import port_metrics
from gprMax.dgtd.operator import DGOperator, read_mesh
from gprMax.materials import Material

pytestmark = pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")


def antenna(method="rk4"):
    region = g.DGTDDomain((0, 0, 0), (0.03,) * 3)
    region.add(g.DGTDMesh(max_frequency=2e9, max_size=0.005, min_size=0.002))
    region.add(g.DGTDSolver(field_order=1, time_integrator=method))
    base = (0.015, 0.015, 0)
    region.add(g.ThinWire(p1=base, p2=(0.015, 0.015, 0.016), radius=0.002))
    region.add(g.Waveform(id="w", wave_type="impulse", amp=1, freq=1e9))
    source = g.MagneticFrillSource(p1=base, polarisation="Z", zcoax=50.0, waveform_id="w")
    region.add(source)
    return region, source


def test_annulus_and_mass_adjoint(monkeypatch):
    monkeypatch.setattr(
        config, "sim_config", SimpleNamespace(em_consts=config.SimulationConfig.em_consts)
    )
    region, source = antenna()
    spec = region.make_spec()
    media = [Material(0, "free_space")]
    op = DGOperator(read_mesh(spec, materials=media), spec, media, {}, epsilon_0, mu_0)
    feed = aperture(op, source)
    cells, _, row, lift, beta = feed.rows
    nodes = op.ref.nodes @ op.xyz - np.asarray(source.point)
    field = np.zeros((op.k, op.n, 6))
    field[:, :, 3:5] = np.stack((-nodes[:, :, 1], nodes[:, :, 0]), axis=-1)
    i = (row @ field.ravel())[0] / 50
    expected = np.pi * (feed.outer**2 - feed.inner**2) / np.log(feed.outer / feed.inner)
    assert i == pytest.approx(expected, rel=1e-10)
    np.testing.assert_allclose((row @ lift.T).toarray(), beta)
    forces = lift.toarray().reshape(field.shape)[cells]
    power = np.sum(field[cells] * (mu_0 * mass_matrices(op, cells) @ forces))
    assert power == pytest.approx(50 * i, rel=1e-10)
    source.point = (0, 0, 0)
    with pytest.raises(ValueError, match="ThinWire"):
        aperture(op, source)


@pytest.mark.integration
@pytest.mark.parametrize("backend", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("method", ["rk4", "lts-ab3"])
def test_terminated_frill(tmp_path, method, backend, request):
    model = g.Scene()
    region, _ = antenna(method)
    model.add(region)
    model.add(g.OMPThreads(1))
    model.add(g.TimeWindow(iterations=16))
    gpu = [request.getfixturevalue("gpu_device")] if backend == "cuda" else None
    path = tmp_path / "frill"
    g.run(scenes=[model], outputfile=path, gpu=gpu, log_level=40, hide_progress_bars=True)
    with h5py.File(path.with_suffix(".h5")) as f:
        feed = f["frills/frill1"]
        assert feed.attrs["Polarisation"] == "z"
        v, i = feed["Vtotal"][:], feed["Itotal"][:]
        assert np.isfinite(i).all() and np.any(i)
        np.testing.assert_allclose(v + 50 * i, 2 * feed["Vinc"][:], atol=1e-13)
        assert np.any(v[2:] * i[2:] < 0)
        power = port_metrics(
            f, SimpleNamespace(port_ids=["frill1"]), np.array([1e9])
        )
        times = feed["time"][:]
        phase = np.exp(-2j * np.pi * 1e9 * times) * (times[1] - times[0])
        assert power.realized_gain_valid[0]
        # The unit impulse lasts one integration tick, even with eight ticks per output.
        incoming = feed["Vinc"][:] @ phase
        if method == "lts-ab3":
            h = f["dgtd"].attrs["integration_dt"]
            incoming = h * np.exp(-1j * np.pi * 1e9 * h)
        current = i @ phase
        voltage = 2 * incoming - 50 * current
        np.testing.assert_allclose(power.incident_power, abs(incoming) ** 2 / 100, rtol=1e-12)
        np.testing.assert_allclose(power.accepted_power, 0.5 * (voltage * current.conj()).real)

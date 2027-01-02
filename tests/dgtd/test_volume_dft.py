"""DG volume Fourier integrals checked against independent time histories."""

import h5py
import numpy as np
import pytest

from tests.dgtd.gmsh_support import require_gmsh

import gprMax as g
from gprMax.dgtd.field_monitors import COMPONENTS, FieldMonitors
from tests.dgtd.test_curved_maxwell import _mesh
from tests.dgtd.test_dgtd_api import short_tet as short_tet
from tests.dgtd.test_dgtd_native_ports import _box
from tests.dgtd.test_native_studies import ALT, DEVICES, POINT, _run, _tet


def _compare(group, dt, n, index, tolerance=1e-10):
    volume = group["volume_dft/volume1"]
    assert volume.attrs["SampleCount"] == n
    assert volume.attrs["SampleInterval"] == dt
    assert volume.attrs["LastSampleTime"] == (n - 1) * dt
    assert volume.attrs["TimeOrigin"] == 0.0
    assert list(volume.attrs["ComponentOrder"]) == list(COMPONENTS)
    assert volume["frequency"].attrs["Units"] == "Hz"
    assert all(volume[a].attrs["Units"] == "m" for a in "xyz")
    assert volume["valid"][index]
    bins = volume["frequency"][:]
    phase = dt * np.exp(-2j * np.pi * bins[:, None] * (dt * np.arange(n)))
    samples = np.array([group["rxs/rx1"][name][:] for name in COMPONENTS])
    assert np.linalg.norm(samples) > 0
    expected = samples @ phase.T
    actual = []
    for name in COMPONENTS:
        assert volume[name].attrs["Units"] == ("V s/m" if name[0] == "E" else "A s/m")
        actual.append(volume[name][(slice(None), *index)])
    np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=tolerance * abs(expected).max())


@pytest.mark.integration
@pytest.mark.parametrize("device", [*DEVICES, pytest.param("metal", marks=pytest.mark.gpu)])
def test_receiver_dft(short_tet, tmp_path, request, device):
    scene = _tet(short_tet, steps=32)
    scene.add(g.Waveform(wave_type="user", id="drive", user_func=lambda t: np.exp(-t / 1e-11)))
    scene.add(g.HertzianDipole(POINT, "z", "drive"))
    scene.add(g.Rx(ALT))
    bins = (0.0, 0.5e9, 1.3e9)
    scene.add(g.DGTDVolumeDFT((0, 0, 0), np.multiply(ALT, 2), (3, 3, 3), bins, True))
    scene.dgtd_domain.add(g.DGTDVolumeDFT(ALT, ALT, (1, 1, 1), bins))
    if device == "metal":
        request.getfixturevalue("metal_dgtd_device")
        g.run(
            scenes=[scene], outputfile=tmp_path / "dft", metal=True,
            gpu_precision="single", hide_progress_bars=True, log_level=40,
        )
    else:
        _run(scene, tmp_path / "dft", request=request, device=device)
    with h5py.File(tmp_path / "dft.h5") as h:
        _compare(h, h.attrs["dt"], 32, (1, 1, 1), 1e-5 if device == "metal" else 1e-10)
        volume = h["volume_dft/volume1"]
        assert volume.attrs["CollectionBackend"].lower() == device
        assert volume["Ex"].shape == (len(bins), 3, 3, 3)
        np.testing.assert_array_equal(volume["frequency"][:], bins)
        assert not volume["valid"][-1, -1, -1]
        assert np.isnan(volume["Ex"][:, -1, -1, -1]).all()
        assert "tetrahedra" not in h["volume_dft/volume2"]
        np.testing.assert_allclose(volume["Ez"][:, 1, 1, 1], h["volume_dft/volume2/Ez"][:, 0, 0, 0])


@pytest.mark.integration
def test_subgrid_uses_host_clock(tmp_path):
    require_gmsh()
    scene = g.Scene()
    scene.add(g.Domain(p1=(0.09,) * 3))
    scene.add(g.Discretisation(p1=(0.003,) * 3))
    scene.add(g.TimeWindow(iterations=20))
    scene.add(g.TimeStepStabilityFactor(f=0.5))
    scene.add(g.PMLThickness(thickness=4))
    scene.add(g.OMPThreads(1))
    scene.add(g.Waveform(wave_type="user", id="drive", user_func=lambda t: np.exp(-t / 1e-11)))
    region = g.SubGridDGTD((0.036,) * 3, (0.048,) * 3)
    region.add(g.DGTDSolver(field_order=2, time_integrator="verlet"))
    region.add(g.DGTDMesh("coarse", max_frequency=2e9, match_yee=True, geometry_order=1))
    region.add(g.HertzianDipole((0.042,) * 3, "z", "drive"))
    region.add(g.Rx((0.043,) * 3))
    region.add(g.DGTDVolumeDFT((0.040,) * 3, (0.046,) * 3, (3, 3, 3), (0.5e9, 1e9)))
    scene.add(region)
    _run(scene, tmp_path / "subgrid")
    with h5py.File(tmp_path / "subgrid.h5") as h:
        _compare(h["dgtd"], h.attrs["dt"], 20, (1, 1, 1))


@pytest.mark.integration
def test_lts_converged_window(short_tet, tmp_path):
    scene = g.Scene()
    scene.add(g.OMPThreads(1))
    scene.add(g.TimeWindow(iterations=500))
    region = g.DGTDDomain()
    scene.add(region)
    region.add(g.GmshGeometry(short_tet, length_scale=1e-3, materials={"free_space": "loss"}))
    region.add(g.Material(id="loss", er=1, se=0.8, mr=1, sm=90000))
    policy = g.Convergence(frequencies=(1e9,), interval=1e-10, consecutive=2)
    region.add(g.DGTDSolver(field_order=1, time_integrator="lts-ab3", lts_levels=3, convergence=policy))
    region.add(g.Waveform(wave_type="impulse", id="pulse", amp=1, freq=1e9))
    region.add(g.HertzianDipole(POINT, "z", "pulse"))
    region.add(g.Rx(ALT))
    region.add(g.DGTDVolumeDFT(ALT, ALT, (1, 1, 1), (1e9,)))
    _run(scene, tmp_path / "stop")
    with h5py.File(tmp_path / "stop.h5") as h:
        n = h.attrs["Iterations"]
        assert 0 < n < 500
        _compare(h, h.attrs["dt"], n, (0, 0, 0))


@pytest.mark.unit
@pytest.mark.parametrize("trace", ["lowest", "average"])
def test_distinct_shared_traces_and_bounded_memory(tmp_path, trace):
    op = _box()
    op.receiver_trace = trace
    point = (1.0, 0.5, 0.5)  # Body diagonal shared by all six tetrahedra.
    command = g.DGTDVolumeDFT(point, point, (1, 1, 1), (0, 0.25), True)
    monitor = FieldMonitors(op, None, None, [command], 0.1, 24, None)
    state = np.broadcast_to(np.arange(1, 7)[:, None, None], (6, op.n, 6))
    volume = monitor.volumes[0]
    for i in range(24):
        monitor.sample(state, i)
        if i == 11:
            storage = volume.dft.total
    assert volume.dft.total is storage
    assert storage.shape == (2, op.size)
    with h5py.File(tmp_path / "traces.h5", "w") as h:
        monitor.write(h)
        group = h["volume_dft/volume1"]
        expected = 1.0 if trace == "lowest" else 3.5
        assert group["Ex"][0, 0, 0, 0] == pytest.approx(2.4 * expected)
        if trace == "average":
            np.testing.assert_array_equal(group["traces/element_id"][:], np.arange(6))
            np.testing.assert_allclose(group["traces/weight"][:], 1 / 6)
            assert group["element_id"][0, 0, 0] == -2
        else:
            assert group["element_id"][0, 0, 0] == 0
        local = group["tetrahedra"]
        np.testing.assert_array_equal(local["element_id"][:], np.arange(6))
        np.testing.assert_allclose(local["Ex"][0], 2.4 * state[..., 0])
        np.testing.assert_allclose(local["barycentric"][:], op.ref.nodes)


@pytest.mark.unit
@pytest.mark.parametrize("p,q", [(1, 2), (3, 3)])
def test_curved_geometry_and_masks(tmp_path, p, q):
    op = _mesh(p, q)
    op.receiver_trace = "average"
    # Two elements lie either side of z=0.24*x*y*(1+(q-2)*(x-y)).
    # The upper one is physical, the lower one is designated as PML.
    point = (0.25, 0.25, 0.015)
    lower, upper = (*point[:2], point[2] - 0.125), (*point[:2], point[2] + 0.125)
    command = g.DGTDVolumeDFT(lower, upper, (1, 1, 3), (0,), True)
    monitor = FieldMonitors(op, None, None, [command], 0.1, 1, None, pml_nodes=[op.n])
    values = np.broadcast_to(op.ref.nodes[None, :, 3, None], (op.k, op.n, 6))
    monitor.sample(values, 0)
    with h5py.File(tmp_path / "curved.h5", "w") as h:
        monitor.write(h)
        group = h["volume_dft/volume1"]
        np.testing.assert_array_equal(group["valid"][0, 0], [False, False, True])
        np.testing.assert_allclose(group["Hx"][0, 0, 0, -1], 0.1 * 0.125)
        local = group["tetrahedra"]
        np.testing.assert_array_equal(local["element_id"][:], [0])
        np.testing.assert_allclose(local["geometry_nodes"][:], op.geometry_nodes[:1])
        assert local.attrs["GeometryOrder"] == q


@pytest.mark.unit
def test_no_valid_points(tmp_path):
    op = _box()
    command = g.DGTDVolumeDFT((3,) * 3, (4,) * 3, (2,) * 3, (0,))
    monitor = FieldMonitors(op, None, None, [command], 0.1, 1, None)
    monitor.sample(np.ones(op.size), 0)
    assert monitor.volumes[0].indices.size == 0
    with h5py.File(tmp_path / "outside.h5", "w") as h:
        monitor.write(h)
        group = h["volume_dft/volume1"]
        assert not group["valid"][:].any()
        assert np.isnan(group["Hz"][:]).all()


@pytest.mark.unit
def test_invalid_request():
    opts = dict(p1=(0,) * 3, p2=(1,) * 3, shape=(2,) * 3, frequencies=(1,))
    for change in [
        dict(p1=(0, 0, np.inf)), dict(p2=(-1, 0, 0)), dict(shape=(2, 1, 2)),
        dict(shape=(2, 2, 2.5)), dict(frequencies=[-1]), dict(frequencies=[1, 1]),
        dict(frequencies=[np.nan]), dict(frequencies=[]), dict(save_tetrahedra=1),
    ]:
        with pytest.raises(ValueError, match="DGTDVolumeDFT"):
            g.DGTDVolumeDFT(**{**opts, **change})
    command = g.DGTDVolumeDFT(**opts)
    with pytest.raises(ValueError, match="Nyquist"):
        FieldMonitors(_box(), None, None, [command], 1, 1, None)
    with pytest.raises(ValueError, match="3D"):
        command.build(None, None)


@pytest.mark.unit
def test_tetrahedron_selection_avoids_overlapping_bounding_boxes():
    op = _box()
    # Every cell has the same Cartesian bounds, but a small interior
    # request away from the diagonal intersects only one tetrahedron.
    command = g.DGTDVolumeDFT((0.1, 0.3, 0.6), (0.2, 0.4, 0.7), (2,) * 3, (1,), True)
    monitor = FieldMonitors(op, None, None, [command], 0.1, 1, None)
    volume = monitor.volumes[0]
    assert len(volume.elements) == 1
    assert len(volume.indices) == op.n * 6


@pytest.mark.unit
def test_placement_and_automatic_mesh_frequency():
    command = g.DGTDVolumeDFT((0,) * 3, (0.01,) * 3, (2,) * 3, (0, 3e9))
    scene = g.Scene()
    scene.add(g.TimeWindow(iterations=10))
    scene.add(g.Domain((0.1,) * 3))
    scene.add(command)
    with pytest.raises(ValueError, match="DGTDVolumeDFT requires a 3D"):
        scene.validate()
    scene = g.Scene()
    scene.add(g.TimeWindow(iterations=10))
    scene.add(g.DGTDDomain((0.1, 0.1, np.inf)))
    scene.add(g.DomainMode("TM"))
    scene.add(command)
    with pytest.raises(ValueError, match="DGTDVolumeDFT requires 3D"):
        scene.validate()
    region = g.DGTDDomain((0.1,) * 3)
    region.add(command)
    assert region.make_spec().mesh_sizing.max_frequency == 3e9

"""Public DGTD study and physical-coordinate output regressions."""

from importlib.util import find_spec

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.field_monitors import FieldMonitors
from tests.dgtd.test_dgtd_native_ports import _box


def test_polynomial_receivers_and_snapshots(tmp_path):
    op = _box()
    xyz = np.einsum("ni,kia->kna", op.ref.nodes, op.xyz)

    def polynomial(x, y, z):
        return 2 + x * y - z**2

    fields = np.zeros((op.k, op.n, 6))
    fields[:, :, 2] = polynomial(*xyz.transpose(2, 0, 1))
    fields[:, :, 3] = -fields[:, :, 2]
    point = (0.17, 0.49, 0.73)
    requests = [
        g.Rx(p1=point, id="feed", outputs=("Ez", "Hx")),
        g.RxArray(p1=(0, 0, 0), p2=(1, 0, 0), dl=(0.5, 0, 0)),
        g.Snapshot(
            p1=(0, 0, 0),
            p2=(2, 1, 1),
            dl=(0.5, 0.5, 0.5),
            time=0.1,
            filename="cut",
            fileext=".h5",
            outputs=("Hx",),
        ),
    ]
    probes = FieldMonitors(op, OpenMP(1), fields.ravel(), requests, 0.1, 3, tmp_path)
    for i in range(3):
        probes.sample(fields, i)
    with h5py.File(tmp_path / "output.h5", "w") as h:
        probes.write(h)
        assert h.attrs["nrx"] == 4
        np.testing.assert_allclose(h["rxs/rx1/Ez"][:], polynomial(*point))
        np.testing.assert_allclose(h["rxs/rx1/Hx"][:], -polynomial(*point))
    with h5py.File(tmp_path / "cut.h5") as h:
        assert h.attrs["iteration"] == 1
        coords = (np.indices((4, 2, 2)) + 0.5) * 0.5
        np.testing.assert_allclose(h["Hx"][:], -polynomial(*coords))


def run_study(tmp_path, method, gpu=None):
    if find_spec("gmsh") is None:
        pytest.skip("requires the Gmsh mesher")
    geo = tmp_path / "guide.geo"
    geo.write_text(
        'SetFactory("OpenCASCADE");\nBox(1)={0,0,0,22.86,10.16,15};\n'
        's()=Boundary{Volume{1};};\nPhysical Volume("free_space")={1};\nPhysical Surface("pec")={s()};\n'
    )
    region = g.DGTDDomain()
    region.add(g.GmshGeometry(geo, length_scale=1e-3))
    region.add(g.DGTDMesh("coarse", min_size=0.004, max_size=0.006, max_frequency=12e9))
    region.add(g.DGTDSolver(field_order=1, time_integrator=method))
    region.add(g.EigenmodeBand(id="band", fmin=8e9, fmax=12e9, points=3))
    for number, z, direction in ((1, 0, "+"), (2, 0.015, "-")):
        region.add(
            g.EigenmodePort(
                port=number, direction=direction, modes=(1,), p1=(0, 0, z), p2=(0.02286, 0.01016, z)
            )
        )
        region.add(
            g.VirtualWaveguide(port=number, length_cells=10, pml_cells=4, source_clearance_cells=2)
        )
    excitation = g.EigenmodeExcitation(port=1, mode=1, waveform="auto")
    region.add(excitation)
    region.add(g.Rx(p1=(0.0091, 0.0043, 0.0062), id="centre", outputs=["Ey"]))
    region.add(
        g.Snapshot(
            p1=(0.0081, 0.0033, 0.0052),
            p2=(0.0101, 0.0053, 0.0072),
            dl=(0.002,) * 3,
            time=1e-9,
            filename="probe",
            fileext=".h5",
            outputs=["Ey"],
        )
    )
    region.add(g.NTFFSurface(p1=(0.003, 0.002, 0.003), p2=(0.018, 0.008, 0.012), id="box"))
    region.add(g.NTFFFrequencyTransform("box", "ff", (8e9, 10e9, 12e9)))
    region.add(g.NTFFFarField(theta=(0, 75), phi=(0, 0), transform_id="ff", id="cut"))
    cases = [g.StudyCase(f"p{i}", (g.ObjectState(excitation, port=i, mode=1),)) for i in (1, 2)]
    book = g.ArrayCodebook(
        (g.ArrayState("sum", (g.ModalWeight(1, 1), g.ModalWeight(2, 1))),),
        embedded_far_fields=(g.EmbeddedFarFieldSpec("ff", "cut"),),
    )
    study = g.EigenmodeStudy(cases, codebook=book)
    scene = g.Scene()
    scene.add(region)
    scene.add(g.TimeWindow(time=2.5e-9))
    scene.add(g.OMPThreads(2))
    g.run(
        scenes=[scene],
        study=study,
        outputfile=tmp_path / "demo",
        hide_progress_bars=True,
        log_level=40,
        cpu_precision="double",
        gpu_precision="double",
        gpu=None if gpu is None else [gpu],
    )
    bank = study.result.embedded_far_fields["ff/cut"]
    with h5py.File(tmp_path / "demo_study.h5") as agg:
        s = agg["S"][:]
        assert s.shape == (3, 2, 2) and np.isfinite(s).all()
    tiers = []
    for i in (1, 2):
        with h5py.File(tmp_path / f"demo{i}.h5") as h:
            assert h["dgtd"].attrs["time_integrator"] == method
            assert h["study"].attrs["GeometryReused"] == (i == 2)
            if method == "lts-ab3":
                tiers.append(h["dgtd/element_time_stride"][:])
            for p in (1, 2):
                port = h[f"eigenmode_ports/port{p}"]
                assert port.attrs["Tracking"] == "auto"
                np.testing.assert_array_equal(port["frequency"], [8e9, 10e9, 12e9])
                assert np.all(np.isin(port["frequency"][:], port["tracking_frequency"][:]))
                threshold = g.EigenmodeTrackingConfig().tracking_overlap
                assert np.all(port["tracking_overlap"][:] >= threshold)
                assert np.all(port["power_wave_valid_S"][:])
                assert np.all(np.isfinite(port["S"][:]))
            assert np.max(abs(h["rxs/rx1/Ey"][:])) > 0
            with h5py.File(tmp_path / f"demo{i}_snaps/probe.h5") as snap:
                np.testing.assert_allclose(
                    snap["Ey"][0, 0, 0],
                    h["rxs/rx1/Ey"][snap.attrs["iteration"]],
                    rtol=1e-9,
                    atol=1e-14,
                )
            a = np.stack([h[f"eigenmode_ports/port{p}/incident"][0] for p in (1, 2)], axis=-1)
            np.testing.assert_allclose(
                np.einsum("fdc,fc->fd", bank.etheta, a),
                h["ntff/box/frequency/ff/far_field/cut/fields/Etheta"][:],
                rtol=1e-7,
                atol=1e-22,
            )
    if tiers:
        # Driving the other port changes the excitation, leaving the
        # discrete operator used for the two scattering columns unchanged.
        np.testing.assert_array_equal(tiers[0], tiers[1])
    return s


@pytest.fixture(scope="module", params=["rk4", "ab3", "lts-ab3"])
def cpu_study(tmp_path_factory, request):
    return request.param, run_study(tmp_path_factory.mktemp("cpu_two_port"), request.param)


@pytest.mark.integration
def test_standalone_eigenmode_study(cpu_study):
    _, scattering = cpu_study
    assert scattering.shape == (3, 2, 2)


@pytest.mark.integration
@pytest.mark.gpu
def test_standalone_eigenmode_study_cuda(tmp_path, gpu_device, cpu_study):
    method, scattering = cpu_study
    np.testing.assert_allclose(
        scattering, run_study(tmp_path, method, gpu_device), rtol=2e-7, atol=1e-9
    )


@pytest.mark.integration
@pytest.mark.parametrize(
    "method, geometry_only, device, order",
    [
        ("verlet", True, None, 1),
        ("verlet", True, None, 3),
        ("verlet", False, None, 1),
        ("lts-verlet", False, None, 1),
        pytest.param("verlet", False, "cuda", 1, marks=pytest.mark.gpu),
        pytest.param("verlet", False, "cuda", 2, marks=pytest.mark.gpu),
        pytest.param("lts-verlet", False, "cuda", 1, marks=pytest.mark.gpu),
    ],
)
def test_coupled_virtual_guide(tmp_path, method, geometry_only, device, order, request):
    if find_spec("gmsh") is None:
        pytest.skip("requires the Gmsh mesher")
    scene = g.Scene()
    for obj in (
        g.Domain(p1=(0.10,) * 3),
        g.Discretisation(p1=(0.002,) * 3),
        g.TimeWindow(iterations=100),
        g.TimeStepStabilityFactor(f=0.5),
        g.PMLThickness(thickness=3),
        g.OMPThreads(2),
    ):
        scene.add(obj)
    lo, hi = (0.032,) * 3, (0.068,) * 3
    region = g.SubGridDGTD(p1=lo, p2=hi, id="feed")
    region.add(g.Box(p1=lo, p2=hi, material_id="free_space"))
    region.add(g.DGTDMesh("coarse", max_frequency=10e9, min_size=0.003, max_size=0.007))
    region.add(g.DGTDSolver(field_order=order, time_integrator=method))
    region.add(g.EigenmodeBand(id="b", fmin=10e9, fmax=10e9, points=1))
    region.add(
        g.EigenmodePort(
            port=1, modes=(1,), direction="+", p1=(0.036, 0.040, 0.044), p2=(0.060, 0.052, 0.044),
            element_order="match" if order == 3 else "auto",
        )
    )
    region.add(g.VirtualWaveguide(port=1, length_cells=10, pml_cells=4, source_clearance_cells=2))
    scene.add(region)
    if geometry_only:
        region.add(g.EigenmodeFieldOutput(filename="feed", ports=(1,)))
        g.run(
            scenes=[scene],
            geometry_only=True,
            outputfile=tmp_path / "coupled",
            hide_progress_bars=True,
            log_level=40,
            cpu_precision="double",
        )
        assert (tmp_path / "coupled.dgtd.msh").is_file()
        with h5py.File(tmp_path / "feed.modes.h5") as h:
            port = h["ports/1"]
            assert port.attrs["CrossSectionFEMOrder"] == order
            assert port["beta_rad_per_m"][0, 0].real > 0
            assert np.max(abs(port["fields/Ey/values"][:])) > 0
        return
    region.add(g.Waveform(wave_type="sine", amp=1, freq=10e9, id="tone"))
    excitation = g.EigenmodeExcitation(port=1, mode=1, waveform="tone")
    region.add(excitation)
    region.add(g.Rx(p1=(0.0475, 0.0475, 0.0505), outputs=("Ey",)))
    study = g.EigenmodeStudy((g.StudyCase("drive", (g.ObjectState(excitation, port=1, mode=1),)),))
    g.run(
        scenes=[scene],
        study=study,
        outputfile=tmp_path / "coupled",
        hide_progress_bars=True,
        log_level=40,
        cpu_precision="double",
        gpu_precision="double",
        gpu=[request.getfixturevalue("gpu_device")] if device else None,
    )
    with h5py.File(tmp_path / "coupled.h5") as h:
        assert h["dgtd"].attrs["coupling"] == "dgtd_subgrid"
        assert h["dgtd"].attrs["time_integrator"] == method
        assert h["dgtd/eigenmode_ports/port1"].attrs["Termination"] == "VirtualWaveguide"
        assert h["dgtd/eigenmode_ports/port1"].attrs["CrossSectionFEMOrder"] == order
        assert np.max(abs(h["dgtd/rxs/rx1/Ey"][:])) > 0
        assert np.isfinite(h["study/eigenmode_response/S_column"][:]).all()

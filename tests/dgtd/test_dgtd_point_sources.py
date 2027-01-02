"""Tetrahedral current moments, source clocks and physical receiver scans."""

from importlib.util import find_spec
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.field_monitors import FieldMonitors
from gprMax.dgtd.geometry import geometry_basis, mass_matrices
from gprMax.dgtd.operator import DGOperator
from gprMax.dgtd.point_sources import point_sources
from gprMax.materials import Material
from gprMax.toolboxes.Utilities.outputfiles_merge import merge_files
from tests.dgtd.test_dgtd_native_ports import _box

requires_gmsh = pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")


def _quadratic_tet(*, directional=False):
    # Map the unit reference tet by z -> z (1 + x/2). This changes the
    # volume Jacobian as well as the interpolation coordinates.
    nodes = geometry_basis(2).nodes
    vertices = nodes[:, 1:].copy()
    vertices[:, 2] *= 1 + vertices[:, 0] / 2
    corners = nodes.argmax(axis=0)
    mesh = dict(
        vertices=vertices,
        tet=corners[None],
        tet10=np.arange(len(nodes))[None],
        tet_names=np.array(["medium"]),
        tet_group=np.zeros(1, int),
        tri=np.array([np.delete(corners, j) for j in range(4)]),
        tri_names=np.array(["pec"]),
        tri_group=np.zeros(4, int),
    )
    spec = SimpleNamespace(order=2, materials={}, boundaries={}, courant=0.5)
    medium = Material(0, "medium")
    medium.er, medium.mr = 3.0, 2.0
    if directional:
        other, axis = Material(1, "other"), Material(2, "y")
        axis.er, axis.mr, axis.se, axis.sm = 5.0, 7.0, 0.5, 0.8
        medium.directional_materials = (other, axis, other)
    return DGOperator(mesh, spec, [medium], {}, 1.0, 1.0)


@pytest.mark.parametrize(
    "kind,component,mass", [(g.HertzianDipole, 0, 3), (g.MagneticDipole, 3, 2)]
)
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_point_moment_on_mapped_tetrahedron(kind, component, mass, axis):
    op = _quadratic_tet()
    wave = SimpleNamespace(calculate_value=lambda t, dt: 2.5)
    point = (0.21, 0.17, 0.32)
    obj = kind(point, "xyz"[axis], "pulse")
    (source,) = point_sources(op, [obj], {"pulse": wave}, 0.1)
    rhs = np.zeros(op.size)
    source.bind(OpenMP(1), rhs).stage(0)
    fields = rhs.reshape(op.n, 6)
    assert not np.any(np.delete(fields, component + axis, axis=1))
    # Integrate the load against 1, x, y, z. These all belong to P2 in
    # reference space even on this curved element.
    test = np.column_stack([np.ones(op.n), op.vertices])
    moments = test.T @ op.curved.mass[0] @ fields[:, component + axis]
    np.testing.assert_allclose(mass * moments, -2.5 * np.r_[1, point], rtol=1e-12)


@pytest.mark.parametrize("verlet", [False, True])
@pytest.mark.parametrize(
    "kind,component,mass,loss", [(g.HertzianDipole, 1, 5, 0.5), (g.MagneticDipole, 4, 7, 0.8)]
)
def test_directional_inverse_and_midpoint_loss(verlet, kind, component, mass, loss):
    op = _quadratic_tet(directional=True)
    wave = SimpleNamespace(calculate_value=lambda t, dt: 1.0)
    obj = kind((0.21, 0.17, 0.32), "y", "pulse")
    dt = 0.1
    (source,) = point_sources(op, [obj], {"pulse": wave}, dt, verlet=verlet)
    backend = OpenMP(1)
    rhs = backend.zeros(op.size)
    source.bind(backend, rhs).stage(0)
    if verlet:
        electric, magnetic, _ = op.bulk.bind_verlet(backend, op, backend.zeros(op.size), rhs, dt)
        for solve in electric if component < 3 else magnetic:
            solve()
        # Starting at zero field, midpoint conduction adds sigma * step/2
        # to the directional mass. Magnetic shears take a half step.
        mass += loss * (dt if component < 3 else dt / 2) / 2
    rate = rhs.reshape(op.n, 6)[:, component]
    assert mass * np.sum(op.curved.mass[0] @ rate) == pytest.approx(-1.0, abs=1e-12)


@pytest.mark.parametrize(
    "point,n", [((1.1, 0.41, 0.39), 1), ((1, 0.5, 0.3), 2), ((1, 0.5, 0.5), 6)]
)
def test_equal_trace_work_and_gated_drive(point, n):
    op = _box()
    wave = SimpleNamespace(calculate_value=lambda t, dt: 2 + t**3)
    obj = g.MagneticDipole(point, "y", "pulse", start=0.5, stop=1.5)
    (source,) = point_sources(op, [obj], {"pulse": wave}, 0.1)
    assert len(source.elements) == n
    rhs = np.zeros(op.size)
    bound = source.bind(OpenMP(1), rhs)
    assert bound.drive(0.1) == bound.drive(2.0) == 0
    assert bound.drive(0.5) == 2.0
    bound.stage(0.25, 1.5)
    # Integral of 2 + t**3 on [0, 1], averaged over the whole 1.5 s interval.
    expected = -2.25 / 1.5
    load = rhs.reshape(op.k, op.n, 6)[:, :, 4]
    weak = mass_matrices(op, np.arange(op.k)) @ load[..., None]
    np.testing.assert_allclose(weak[source.elements].sum(axis=(1, 2)), expected / n)
    x, y, z = (op.ref.nodes @ op.xyz).transpose(2, 0, 1)
    actual = np.sum((x * z - y**2) * weak[:, :, 0])
    assert actual == pytest.approx(expected * (point[0] * point[2] - point[1] ** 2))


def test_receiver_trace_validation():
    with pytest.raises(ValueError, match="receiver_trace"):
        g.DGTDSolver(receiver_trace="mean")
    for kind in (g.DGTDDomain, g.SubGridDGTD):
        region = kind((0, 0, 0), (1, 1, np.inf))
        region.add(g.DGTDSolver(receiver_trace="average"))
        region.add(g.DGTDMesh(max_frequency=1e9))
        assert region.make_spec().receiver_trace == "average"


def test_receiver_trace_default_and_homogeneous_average(tmp_path):
    op = _box()
    fields = np.zeros((op.k, op.n, 6))
    fields[:, :, 2] = np.arange(1, op.k + 1)[:, None]
    edge = (1.0, 0.5, 0.5)
    requests = [g.Rx(edge, outputs=["Ez"]), g.RxArray(edge, edge, (0, 0, 0))]
    assert op.receiver_trace == "lowest"
    for policy, expected in (("lowest", 1.0), ("average", 3.5)):
        op.receiver_trace = policy
        monitors = FieldMonitors(op, OpenMP(1), fields.ravel(), requests, 0.1, 1, tmp_path)
        monitors.sample(fields, 0)
        with h5py.File(tmp_path / f"{policy}.h5", "w") as h:
            monitors.write(h)
            for name in ("rx1", "rx2"):
                group = h["rxs/" + name]
                assert group.attrs["ReceiverTrace"] == policy
                assert group["Ez"][0] == pytest.approx(expected)


@pytest.mark.parametrize("problem", ["material interface", "wall", "PML"])
def test_average_rejects_discontinuous_traces(tmp_path, problem):
    op = _box()
    op.receiver_trace = "average"
    if problem == "material interface":
        op.bulk.law_ids[0] += 1
    elif problem == "wall":
        op.plus[0] = -1
    request = g.Rx((1.0, 0.5, 0.5), outputs=["Ez"])
    with pytest.raises(ValueError, match=problem):
        FieldMonitors(
            op,
            OpenMP(1),
            np.zeros(op.size),
            [request],
            0.1,
            1,
            tmp_path,
            pml_nodes=[0] if problem == "PML" else (),
        )


@pytest.mark.parametrize("kind,field", [(g.HertzianDipole, "Ez"), (g.MagneticDipole, "Hx")])
@pytest.mark.parametrize("location", [(1, 0.5, 0.3), (1, 0.5, 0.5)], ids=["face", "edge"])
def test_reciprocal_shared_trace(tmp_path, kind, field, location):
    from gprMax.dgtd.native_pml import NativePML
    from gprMax.dgtd.standalone import _advance

    op = _box()
    op.receiver_trace = "average"
    medium = SimpleNamespace(
        dt=0.0025,
        iterations=201,
        ab=None,
        waveforms=[
            SimpleNamespace(ID="pulse", calculate_value=lambda t, dt: np.exp(-400 * t**2))
        ],
        rcs_incident_floor_db=-40,
    )

    def response(tx, rx):
        objects = [kind(tx, field[1], "pulse"), g.Rx(rx, outputs=[field])]
        with h5py.File(tmp_path / "reciprocal.h5", "w") as h:
            h.create_group("dgtd")
            _advance(OpenMP(1), op, medium, objects, NativePML(op, np.zeros(6)), h)
            return h["rxs/rx1/" + field][:]

    interior = (1.1, 0.41, 0.39)
    direct = response(interior, location)
    reverse = response(location, interior)
    assert np.linalg.norm(direct) > 0
    np.testing.assert_allclose(reverse, direct, rtol=0, atol=1e-12 * np.max(abs(direct)))


def test_reject_invalid_point_loads():
    op = _box()
    point = (1.0, 0.5, 0.5)

    def compile_source(xyz=point, axis="z", wave="drive", **kwargs):
        obj = g.HertzianDipole(xyz, axis, wave, **kwargs)
        return point_sources(op, [obj], {"drive": None}, 1.0)[0]

    with pytest.raises(ValueError, match="finite"):
        compile_source((np.inf, 0.1, 0.2))
    with pytest.raises(ValueError, match="polarisation"):
        compile_source(axis="q")
    with pytest.raises(ValueError, match="start"):
        compile_source(start=1.0, stop=0.5)
    with pytest.raises(ValueError, match="waveform"):
        compile_source(wave="unknown")
    with pytest.raises(ValueError, match="wall or domain boundary"):
        compile_source((0.0, 0.25, 0.5))
    with pytest.raises(ValueError, match="outside"):
        compile_source((2.1, 0.5, 0.5))
    with pytest.raises(ValueError, match="PML"):
        compile_source().check_pml(op, np.array([0]))
    op.bulk.law_ids[0] += 1
    with pytest.raises(ValueError, match="material interface"):
        compile_source()


def test_convergence_waits_for_delayed_dipoles():
    from gprMax.dgtd.convergence import _drive_end

    ports = SimpleNamespace(modal=[], lumped=[], networks=[])
    wave = SimpleNamespace(calculate_value=lambda t, dt: float(t < dt))
    op = _box()
    objects = [
        g.HertzianDipole((1.0, 0.5, 0.5), "z", "pulse", start=0.51),
        g.MagneticDipole((1.0, 0.5, 0.5), "x", "pulse", start=0.63, stop=0.66),
    ]
    sources = point_sources(op, objects, {"pulse": wave}, 0.01)
    times = np.linspace(0, 1, 11)
    # The last active RK stage falls in the interval [0.51, 0.52).
    assert _drive_end(ports, [], times, 1e-4, sources[:1]) == pytest.approx(0.52)
    assert _drive_end(ports, [], times, 1e-4, sources) == pytest.approx(0.66)


def _run(scene, path, n=1, **options):
    g.run(
        scenes=[scene],
        outputfile=path,
        n=n,
        geometry_fixed=True,
        cpu_precision="double",
        hide_progress_bars=True,
        log_level=40,
        **options,
    )


def _cavity(backend, method, path):
    """Faraday's law integrated over a PEC cavity eliminates the boundary flux."""
    from gprMax.dgtd.native_pml import NativePML
    from gprMax.dgtd.standalone import _advance

    op = _box()
    stride = 4 if method == "lts-ab3" else 1
    h = 0.00025
    strides = np.minimum([4, 2, 4, 2, 4, 4], stride).astype(np.uint8)
    medium = SimpleNamespace(
        dt=h * stride,
        iterations=301,
        ab=None if method == "rk4" else SimpleNamespace(steps=stride, strides=strides, dt=h),
        waveforms=[SimpleNamespace(ID="pulse", calculate_value=lambda t, dt: 2 + t**2)],
        rcs_incident_floor_db=-40,
    )
    objects = [
        g.HertzianDipole((1.1, 0.41, 0.39), "z", "pulse", start=0.02, stop=0.053),
        g.MagneticDipole((0.6, 0.75, 0.4), "y", "pulse"),
    ]
    with h5py.File(path, "w") as hf:
        hf.create_group("dgtd")
        _advance(backend, op, medium, objects, NativePML(op, np.zeros(6)), hf)
        if stride > 1:
            actual = hf["dgtd/element_time_stride"][:]
            assert np.count_nonzero(actual == 1) == 2 and max(actual) == 4
        fields = hf["dgtd/final_fields"][:]
        mass = mass_matrices(op, np.arange(op.k))
        integral = np.sum(mass @ fields[:, :, 3:], axis=(0, 1))
        end = (medium.iterations - 1) * medium.dt
        tol = 1e-5 if fields.dtype == np.float32 else 1e-12
        np.testing.assert_allclose(integral, [0, -2 * end - end**3 / 3, 0], atol=tol, rtol=0)
        return fields


@pytest.mark.parametrize("method", ["rk4", "ab3", "lts-ab3"])
def test_integrated_magnetic_moment_in_closed_cavity(tmp_path, method):
    _cavity(OpenMP(1), method, tmp_path / "cavity.h5")


@pytest.mark.gpu
def test_sparse_drives_and_cuda_graph_parity(tmp_path, gpu_device, monkeypatch):
    from pycuda import driver, gpuarray
    from pycuda.compiler import SourceModule

    from gprMax import config
    from gprMax.dgtd.backends import CUDA

    monkeypatch.setattr(config, "sim_config", SimpleNamespace(devices={"nvcc_opts": ["-w"]}))
    context = driver.Device(gpu_device).make_context()
    try:
        grid = SimpleNamespace(gpuarray=gpuarray, Ex=np.empty(1))
        backend = CUDA(SimpleNamespace(grid=grid, source_module=SourceModule))
        for method in ("rk4", "ab3", "lts-ab3"):
            ref = _cavity(OpenMP(1), method, tmp_path / "cpu.h5")
            actual = _cavity(backend, method, tmp_path / "cuda.h5")
            np.testing.assert_allclose(actual, ref, rtol=1e-10, atol=1e-12)
    finally:
        context.pop()
        context.detach()


@requires_gmsh
@pytest.mark.integration
def test_standalone_scan_in_metres(tmp_path):
    scene = g.Scene()
    scene.add(g.TimeWindow(iterations=12))
    scene.add(g.OMPThreads(n=2))
    scene.add(g.Waveform(wave_type="ricker", amp=1.0, freq=6e9, id="pulse"))
    scene.add(g.SrcSteps((0.0011, 0, 0)))
    scene.add(g.RxSteps((0, 0.0009, 0)))
    source = g.MagneticDipole((0.007, 0.01, 0.01), "x", "pulse")
    rx = g.RxArray((0.012, 0.01, 0.01), (0.015, 0.01, 0.01), (0.003, 0, 0))
    region = g.DGTDDomain((0,) * 3, (0.02,) * 3)
    region.add(g.DGTDMesh(max_frequency=6e9, preset="coarser"))
    region.add(g.DGTDSolver(field_order=1, receiver_trace="average"))
    region.add(source)
    scene.add(rx)
    scene.add(region)
    _run(scene, tmp_path / "standalone", n=2)
    assert source.point == (0.007, 0.01, 0.01)
    assert rx.lower_point == (0.012, 0.01, 0.01)
    for i in range(2):
        with h5py.File(tmp_path / f"standalone{i+1}.h5") as shot:
            src = shot["dgtd/point_sources/src1"]
            assert src.attrs["units"] == "V m"
            np.testing.assert_allclose(src.attrs["Position"], (0.007 + i * 0.0011, 0.01, 0.01))
            for j, x in enumerate((0.012, 0.015), 1):
                probe = shot[f"rxs/rx{j}"]
                assert probe.attrs["ReceiverTrace"] == "average"
                np.testing.assert_allclose(probe.attrs["Position"], (x, 0.01 + i * 0.0009, 0.01))
                assert np.any(probe["Hx"][:])
    merged = merge_files([tmp_path / f"standalone{i}.h5" for i in (1, 2)])
    with h5py.File(merged) as out:
        np.testing.assert_allclose(
            out["dgtd/trace_metadata/point_sources/src1/Position"][:, 0], [0.007, 0.0081]
        )
        np.testing.assert_allclose(out["trace_metadata/rxs/rx2/Position"][:, 1], [0.01, 0.0109])
        assert out["rxs/rx2/Hx"].shape == (12, 2)
        assert out["rxs/rx2"].attrs["ReceiverTrace"] == "average"


def _coupled(method="lts-verlet", receiver_trace="lowest"):
    scene = g.Scene()
    scene.add(g.Domain(p1=(0.12,) * 3))
    scene.add(g.Discretisation(p1=(0.005,) * 3))
    scene.add(g.TimeWindow(iterations=16))
    scene.add(g.PMLThickness(thickness=3))
    scene.add(g.OMPThreads(n=2))
    scene.add(g.Waveform(wave_type="ricker", amp=0.005, freq=6e9, id="pulse"))
    region = g.SubGridDGTD((0.05,) * 3, (0.07,) * 3)
    region.add(g.DGTDMesh(preset="coarser", max_frequency=6e9, match_yee=True))
    region.add(g.DGTDSolver(field_order=1, time_integrator=method, receiver_trace=receiver_trace))
    scene.add(region)
    return scene, region


@requires_gmsh
@pytest.mark.integration
def test_receiver_steps_match_stationary_probes(tmp_path):
    def make():
        scene, region = _coupled(receiver_trace="average")
        scene.add(g.HertzianDipole((0.035, 0.045, 0.06), "z", "pulse"))
        return scene, region

    scene, region = make()
    scene.add(g.RxSteps((0.005, 0, 0)))
    rx = g.Rx((0.055, 0.06, 0.06), id="moving", outputs=["Ez"])
    array = g.RxArray((0.055, 0.06, 0.06), (0.055, 0.064, 0.06), (0, 0.004, 0))
    region.add(array)
    region.add(rx)
    _run(scene, tmp_path / "moving", 3)
    assert rx.point == array.lower_point == (0.055, 0.06, 0.06)
    assert array.upper_point == (0.055, 0.064, 0.06)

    fixed, probes = make()
    for i in range(3):
        for y in (0.06, 0.064):
            probes.add(g.Rx((0.055 + i * 0.005, y, 0.06), outputs=["Ez"]))
    _run(fixed, tmp_path / "control")
    with h5py.File(tmp_path / "control.h5") as control:
        for i in range(3):
            with h5py.File(tmp_path / f"moving{i+1}.h5") as shot:
                assert shot["dgtd/rxs/rx1"].attrs["Name"] == "moving"
                for j, offset in enumerate((0, 0, 1), 1):
                    moving = shot[f"dgtd/rxs/rx{j}"]
                    assert moving.attrs["ReceiverTrace"] == "average"
                    target = control[f"dgtd/rxs/rx{2*i+1+offset}"]
                    np.testing.assert_allclose(moving.attrs["Position"], target.attrs["Position"])
                    assert np.linalg.norm(target["Ez"][:]) > 0
                    np.testing.assert_allclose(moving["Ez"][:], target["Ez"][:], atol=1e-10)


@requires_gmsh
@pytest.mark.integration
def test_coupled_native_dipole_scan(tmp_path):
    scene, region = _coupled()
    scene.add(g.SrcSteps((0.005, 0, 0)))
    src = g.HertzianDipole((0.055, 0.057, 0.058), "z", "pulse")
    region.add(src)
    region.add(g.Rx((0.06, 0.063, 0.064), outputs=["Ez"]))
    _run(scene, tmp_path / "source", 3)
    assert src.point == (0.055, 0.057, 0.058)
    for i in range(3):
        with h5py.File(tmp_path / f"source{i+1}.h5") as shot:
            source = shot["dgtd/point_sources/src1"]
            expected = (0.055 + i * 0.005, 0.057, 0.058)
            np.testing.assert_allclose(source.attrs["Position"], expected)
            assert source.attrs["component"] == "Ez"
            assert np.all(shot["dgtd/element_time_stride"][:][source["elements"][:]] == 1)
            values = shot["dgtd/rxs/rx1/Ez"][:]
            assert np.all(np.isfinite(values)) and np.any(values)
        # Compare the entire waveform and active tier with a fresh model at the same point.
        control, fixed = _coupled()
        fixed.add(g.HertzianDipole(expected, "z", "pulse"))
        fixed.add(g.Rx((0.06, 0.063, 0.064), outputs=["Ez"]))
        _run(control, tmp_path / f"control{i}")
        with h5py.File(tmp_path / f"control{i}.h5") as reference:
            np.testing.assert_allclose(values, reference["dgtd/rxs/rx1/Ez"][:], rtol=1e-11)
    merged = merge_files([tmp_path / f"source{i}.h5" for i in (1, 2, 3)])
    with h5py.File(merged) as out:
        dg = out["dgtd"]
        assert dg["rxs/rx1/Ez"].shape == (16, 3)
        assert dg["rxs/rx1"].attrs["ReceiverTrace"] == "lowest"
        np.testing.assert_allclose(
            dg["trace_metadata/point_sources/src1/Position"][:, 0], [0.055, 0.06, 0.065]
        )


@requires_gmsh
@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["cuda", "cuda-direct", "metal", "metal-verlet"])
def test_coupled_mixed_dipoles_device_parity(tmp_path, backend, request, monkeypatch):
    if backend.startswith("cuda"):
        from gprMax.dgtd import cuda_graph

        options = dict(gpu=[request.getfixturevalue("gpu_device")], gpu_precision="double")
        replay = cuda_graph.driven
        attempted = []

        def capture(backend_obj, action, values, total):
            attempted.append(True)
            if backend == "cuda-direct":
                return None
            return replay(backend_obj, action, values, total)

        monkeypatch.setattr(cuda_graph, "driven", capture)
    else:
        request.getfixturevalue("metal_dgtd_device")
        options = dict(metal=True, gpu_precision="single")
    for name, settings in [("cpu", {}), (backend, options)]:
        scene, region = _coupled("verlet" if backend in ("cuda-direct", "metal-verlet") else "lts-verlet")
        region.add(g.HertzianDipole((0.057, 0.062, 0.059), "y", "pulse"))
        region.add(g.MagneticDipole((0.062, 0.058, 0.061), "x", "pulse"))
        region.add(g.Rx((0.06, 0.063, 0.064), outputs=["Ey", "Hx"]))
        scene.add(g.Rx((0.08, 0.06, 0.06), outputs=["Ey", "Hx"]))
        _run(scene, tmp_path / name, **settings)
    if backend.startswith("cuda"):
        assert attempted
    with h5py.File(tmp_path / "cpu.h5") as cpu, h5py.File(tmp_path / f"{backend}.h5") as gpu:
        for path in ("rxs/rx1", "dgtd/rxs/rx1"):
            for component in ("Ey", "Hx"):
                expected = cpu[path][component][:]
                actual = gpu[path][component][:]
                assert np.any(expected)
                tolerance = 1e-4 if backend.startswith("metal") else 1e-9
                np.testing.assert_allclose(
                    actual, expected, atol=tolerance * max(abs(expected)), rtol=0
                )


@pytest.mark.gpu
@pytest.mark.parametrize("method", ["rk4", "ab3", "lts-ab3"])
def test_sparse_drives_and_metal_replay(tmp_path, metal_dgtd_device, method, monkeypatch):
    """Cross a drive-table refill with two independently gated dipoles."""
    from gprMax.dgtd.metal import Metal
    from gprMax.dgtd.metal_graph import DriveTable

    load = DriveTable.load
    refills = []

    def record(table):
        if table.index % table.capacity == 0:
            refills.append(table.index)
        load(table)

    monkeypatch.setattr(DriveTable, "load", record)
    backend = Metal.standalone(_box(), metal_dgtd_device)
    ref = _cavity(OpenMP(1), method, tmp_path / "cpu.h5")
    actual = _cavity(backend, method, tmp_path / "metal.h5")
    assert len(refills) >= 2
    np.testing.assert_allclose(actual, ref, rtol=1e-4, atol=1e-5 * abs(ref).max())

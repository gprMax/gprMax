"""TM and TE triangular Maxwell checks from the numerical flux to public scenes."""

from dataclasses import replace
from importlib.util import find_spec
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from scipy.linalg import block_diag
from scipy.sparse.linalg import expm_multiply

import gprMax as g
from gprMax.dgtd import _RegionSpec
from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.evolution2d import Evolution2D, _stretch_matrices, check_pml_mesh, pml_profile
from gprMax.dgtd.mesh2d import _fit_pml
from gprMax.dgtd.monitors2d import LineSources
from gprMax.dgtd.operator2d import DGOperator2D
from gprMax.dgtd.stepping2d import PlanarStepper
from gprMax.materials import Material
from gprMax.mode2d import mode2d_geometry

requires_gmsh = pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")


def _pair(family, method, p=2):
    tri = np.array([[0, 1, 2], [2, 1, 3]])
    mesh = SimpleNamespace(
        points=np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
        tri=tri,
        tri_nodes=tri,
        bary=np.eye(3),
        geometry_order=1,
        edge=np.array([[0, 1], [1, 3], [3, 2], [2, 0]]),
        edge_group=["pec"] * 4,
        tri_group=["free_space"] * 2,
    )
    spec = _RegionSpec(
        None,
        solid_cad={},
        order=p,
        time_integrator=method,
        mode=mode2d_geometry("2D " + family + "z"),
        bounds=((0, 0, 0), (1, 1, np.inf)),
    )
    return DGOperator2D(mesh, spec, [Material(0, "free_space")], {}, 1.0, 1.0)


@pytest.mark.parametrize("family", ["TM", "TE"])
@pytest.mark.parametrize("p", [1, 2, 3, 4])
def test_energy_and_integrated_source(family, p):
    for method in ("rk4", "verlet"):
        op = _pair(family, method, p)
        mass = np.kron(block_diag(*op.mass), np.eye(3))
        work = mass @ op.curl
        power = np.linalg.eigvalsh(work + work.T)
        assert power[-1] < 2e-12
        if method == "verlet":
            assert power[0] > -2e-12
        else:
            assert power[0] < -1e-3

    # The source lies on a shared trace. Test its integral, not the peak node.
    kind = g.HertzianDipole if family == "TM" else g.MagneticDipole
    src = kind(p1=(0.5, 0.5, np.inf), polarisation="z", waveform_id="drive")
    wave = SimpleNamespace(calculate_value=lambda t, dt: 2.5)
    load = LineSources(op, [src], {"drive": wave}, 0.01)
    rhs = np.zeros((2, op.n, 3))
    load.add(rhs, 0.0)
    np.testing.assert_allclose((op.mass @ rhs).sum(axis=1)[:, op.scalar], [-1.25, -1.25])
    with pytest.raises(ValueError, match="inactive"):
        LineSources(op, [kind((0.5, 0.5, np.inf), "x", "drive")], {"drive": wave}, 0.01)


@pytest.mark.parametrize("family", ["TM", "TE"])
def test_planar_pml_passive_spectrum(family):
    """A P1 layer cutting each triangle must not introduce a growing mode."""
    op = _pair(family, "rk4", p=1)
    _, rates = pml_profile(op, [], (0.2, 0, 0, 0, 0, 0))
    matrix = Evolution2D(op, rates).matrix
    # Small dimensionless problem. The old nodal product gave Re(lambda)
    # about +1.77 for TM, independent of the choice of time integrator.
    spectrum = np.linalg.eigvals(matrix.toarray())
    assert spectrum.real.max() < 1e-6
    assert spectrum.real.min() < -1


def test_planar_pml_requires_positive_interior():
    op = _pair("TM", "rk4", p=1)
    with pytest.raises(ValueError, match="physical interior.*y layers.*thickness_m.*Discretisation"):
        pml_profile(op, [], (0, 0.5, 0, 0, 0.5, 0))


def test_planar_pml_fits_only_unresolved_physical_layers():
    spec = _pair("TM", "rk4", p=2).spec
    cad = dict(bounds=spec.bounds, planes=[])
    sizing = dict(
        media={"free_space": {"bulk_target_m": 0.2}},
        max_size=0.125,
        boundary_size=None,
        interface_factor=0.5,
    )
    options = dict(solid_cad=cad, sizing=sizing)
    # The y strip is already resolved at the wall, z is invariant, and an
    # extremely small x1 width must not introduce a sliver in the CAD.
    _fit_pml(options, spec, [0, 1], (0.025, 0.12, 0.025, 1e-12, 0, 0.025))
    assert options["solid_cad"]["planes"] == [([0.025, 0], [0.025, 1])]
    assert options["pml_layers"] == [(0, 1, 1e-12)]
    assert cad["planes"] == []


def test_planar_pml_unresolved_fixed_mesh():
    op = _pair("TM", "rk4", p=2)
    widths, _ = pml_profile(op, [], (0, 0, 0, 0.1, 0, 0))
    with pytest.raises(ValueError, match="x1.*no complete triangle.*Refine"):
        check_pml_mesh(op, widths)


def test_planar_pml_weighted_mass():
    """Integrate two cubic stretches and their product over a unit square."""
    op = _pair("TM", "rk4", p=1)
    op.spec = replace(op.spec, bounds=((0, 0, 0), (2, 2, np.inf)))
    _, rates = pml_profile(op, [], (1, 1, 0, 0, 0, 0))
    cells, du, dv, product = next(_stretch_matrices(op, rates, np.arange(op.k)))
    for matrix, integral in ((du, 8), (dv, 8), (product, 64)):
        weighted = op.mass[cells] @ matrix
        np.testing.assert_allclose(weighted, weighted.transpose(0, 2, 1), atol=1e-12)
        assert np.linalg.eigvalsh(weighted).min() > 0
        assert weighted.sum() == pytest.approx(integral)


@requires_gmsh
@pytest.mark.integration
@pytest.mark.parametrize(
    "family, method, levels, order, size, width, frequency",
    [
        ("TM", "lts-ab3", 4, 1, 0.012, 0.02, 3e9),
        ("TM", "lts-ab3", 1, 1, 0.012, 0.02, 3e9),
        ("TM", "rk4", 1, 1, 0.012, 0.02, 3e9),
        ("TM", "lts-ab3", 4, 1, 0.012, 0.0, 3e9),  # closed PEC control
        ("TM", "lts-ab3", 4, 1, 0.008, 0.02, 3e9),
        ("TM", "lts-ab3", 4, 2, 0.012, 0.02, 3e9),
        ("TE", "lts-ab3", 4, 1, 0.012, 0.02, 3e9),
        # The complete 4 mm layer used to lie inside a single row of P2 cells.
        pytest.param("TM", "lts-ab3", 4, 2, 0.022, 0.004, 1.5e9, marks=pytest.mark.slow),
    ],
)
def test_planar_pml_passive_ringdown(tmp_path, family, method, levels, order, size, width, frequency):
    """Check coarse absorbers against time-step, mesh and PEC controls."""
    scene = g.Scene()
    scene.add(g.OMPThreads(2))
    scene.add(g.DGTDDomain(p1=(0.10, 0.08, np.inf)))
    scene.add(g.DomainMode(family))
    scene.add(g.DGTDMesh(max_frequency=frequency, geometry_order=1, max_size=size))
    scene.add(g.DGTDSolver(field_order=order, time_integrator=method, lts_levels=levels))
    scene.add(g.PMLThickness(thickness_m=width))
    scene.add(g.TimeWindow(time=8e-9))
    scene.add(g.Waveform(wave_type="ricker", amp=1, freq=0.75e9, id="pulse"))
    source, component = (g.HertzianDipole, "Ez") if family == "TM" else (g.MagneticDipole, "Hz")
    scene.add(source((0.04, 0.04, np.inf), "z", "pulse", start=0, stop=4e-9))
    scene.add(g.Rx((0.06, 0.04, np.inf), outputs=[component]))
    path = tmp_path / "ringdown"
    g.run(scenes=[scene], outputfile=path, log_level=40, hide_progress_bars=True)
    with h5py.File(path.with_suffix(".h5")) as h5:
        trace = abs(h5[f"rxs/rx1/{component}"][:])
        time = h5.attrs["dt"] * np.arange(trace.size)
        assert np.isfinite(h5["dgtd/final_fields"][:]).all()
    peak = trace[time < 4e-9].max()
    assert np.isfinite(trace).all() and peak > 0
    ratio = trace[time >= 7e-9].max() / peak
    if width:
        assert ratio < 0.001
    else:
        assert 0.001 < ratio < 0.1


@pytest.mark.parametrize("family", ["TM", "TE"])
@pytest.mark.parametrize("method,order", [("rk4", 4), ("ab3", 3), ("lts-ab3", 3)])
def test_time_order_with_auxiliary_states(family, method, order):
    op = _pair(family, method)
    rates = np.zeros_like(op.uv)
    rates[1, :, 0] = 2
    rates[:, :, 1] = 0.75
    op.pml_nodes[:] = True
    system = Evolution2D(op, rates)
    x = np.zeros(system.size)
    x[: op.size] = np.random.default_rng(55).normal(size=op.size)
    final = expm_multiply(0.3 * system.matrix, x)
    errors = []
    for steps in (48, 96):
        strides = {"rk4": None, "ab3": [1, 1], "lts-ab3": [1, 4]}[method]
        ticks = 4 if method == "lts-ab3" else 1
        plan = SimpleNamespace(
            dt=0.3 / steps, ticks=ticks, strides=None if strides is None else np.array(strides)
        )
        stepper = PlanarStepper(OpenMP(1), system, (), plan)
        stepper.state[:] = x
        for _ in range(steps // ticks):
            stepper.step()
        errors.append(np.linalg.norm(stepper.state - final))
    assert errors[1] < errors[0] / 2 ** (order - 0.5)


@pytest.mark.gpu
@pytest.mark.parametrize("family", ["TE", "TM"])
@pytest.mark.parametrize("method,ticks", [("ab3", 1), ("lts-ab3", 4)])
def test_metal_ab_startup_and_line_loads(metal_dgtd_device, family, method, ticks):
    """Compare every field and UPML history across RK startup and the first AB steps."""
    from gprMax.dgtd.metal import Metal

    op = _pair(family, method, p=4)
    rates = np.zeros_like(op.uv)
    rates[:, :, 0] = 0.75
    rates[1, :, 1] = 2.0
    op.pml_nodes[:] = True
    system = Evolution2D(op, rates)
    plan = SimpleNamespace(dt=0.001, ticks=ticks, strides=np.array([1, ticks]))
    # A shared-edge load touches both tiers. A gated transverse load only
    # touches the slow triangle and switches off after RK startup.
    axial, transverse = g.HertzianDipole, g.MagneticDipole
    if family == "TE":
        axial, transverse = transverse, axial
    objects = [
        axial((0.5, 0.5, np.inf), "z", "pulse"),
        transverse((0.8, 0.7, np.inf), "x", "pulse", start=0.0005, stop=2.5 * ticks * plan.dt),
    ]
    pulse = SimpleNamespace(calculate_value=lambda t, dt: np.cos(90 * t))
    lines = LineSources(op, objects, {"pulse": pulse}, plan.dt)
    cpu = PlanarStepper(OpenMP(1), system, (), plan, lines=lines)
    gpu = PlanarStepper(Metal.standalone(op, metal_dgtd_device), system, (), plan, lines=lines)
    cpu.state[: op.size] = np.random.default_rng(42).normal(size=op.size)
    gpu.state.set(cpu.state)
    for _ in range(6):
        cpu.step()
        gpu.step()
        np.testing.assert_allclose(gpu.state.get(), cpu.state, rtol=1e-5, atol=2e-6)
    assert np.linalg.norm(cpu.state[op.size :]) > 0


@pytest.mark.gpu
@pytest.mark.parametrize("family", ["TE", "TM"])
@pytest.mark.parametrize("indicator", ["gradient", "divergence"])
def test_metal_planar_pilot(metal_dgtd_device, monkeypatch, family, indicator):
    """Mark from peak energy-scaled derivatives, with no per-sample readback."""
    from gprMax.dgtd.metal import Metal
    from gprMax.dgtd.refinement2d import Pilot2D

    op = _pair(family, "rk4", p=1)
    op.inverse_mass[:] = [[2, 3, 4], [5, 7, 11]]
    op.pml_nodes[0, 0] = True
    policy = g.DGTDMeshRefinement(indicator=indicator, fraction=1)
    host, device = Pilot2D(op, policy), Pilot2D(op, policy)
    backend = Metal.standalone(op, metal_dgtd_device)
    state = backend.zeros(op.size + 6)  # The volume precedes any auxiliary or interface rows.
    volume = state[: op.size]
    assert not host.bind_device(np.zeros(op.size))
    assert device.bind_device(state)
    values = np.random.default_rng(37).normal(size=(op.k, op.n, 3)).astype(np.float32)
    for factor in (0.2, 1.0, -0.4):
        fields = factor * values
        host.sample(fields)
        volume.set(fields)
        with monkeypatch.context() as patch:
            patch.setattr(backend.queue, "synchronise", lambda: pytest.fail("pilot readback"))
            device.sample(None)
    expected, actual = host.targets(op), device.targets(op)
    assert device.count == 3
    np.testing.assert_array_equal(device.marked, [1])
    np.testing.assert_allclose(device.scores, host.scores, rtol=2e-6)
    for observed, reference in zip(actual, expected):
        np.testing.assert_allclose(observed, reference)


@pytest.mark.gpu
def test_metal_pilot_preserves_nonfinite_samples(metal_dgtd_device):
    from gprMax.dgtd.metal import Metal
    from gprMax.dgtd.refinement2d import Pilot2D

    op = _pair("TM", "rk4", p=1)
    pilot = Pilot2D(op, g.DGTDMeshRefinement())
    state = Metal.standalone(op, metal_dgtd_device).zeros(op.size)
    assert pilot.bind_device(state)
    for value in (np.nan, 0.0):
        state.set(np.full(op.size, value))
        pilot.sample(None)
    with pytest.raises(FloatingPointError, match="Nonfinite 2D pilot"):
        pilot.targets(op)


def test_mode_contract():
    lo = (0.0, 0.0, 0.0)
    region = g.DGTDDomain(lo, (1.0, np.inf, 1.0))
    region.add(g.DGTDMesh(max_frequency=1e9))
    assert region.make_spec().mode.mode == "2D TMy"
    assert region.make_spec(mode="TE").mode.mode == "2D TEy"
    with pytest.raises(ValueError, match="infinite"):
        region.make_spec(mode="3D")
    for bad in ((1.0, np.inf, np.inf), (1.0, -np.inf, 1.0), (np.nan, 1.0, 1.0)):
        with pytest.raises(ValueError, match="bounds"):
            g.DGTDDomain(lo, bad)
    with pytest.raises(ValueError, match="inf"):
        g.DGTDDomain(lo, (1.0, 1.0, 1.0)).make_spec(mode="TM")
    with pytest.raises(ValueError, match="invariant axis"):
        g.SubGridDGTD(lo, (1.0, 1.0, np.inf)).make_spec(host_mode="2D TEy")
    with pytest.raises(ValueError, match="only available in 3D"):
        g.SubGridDGTD(lo, (1.0, 1.0, np.inf), interface_matching="broadband-phase").make_spec()


def _scene(family, axis, method="lts-ab3", *, dispersion=False, refine=False):
    w = "xyz".index(axis)

    def point(u, v):
        return tuple(np.roll([u, v, np.inf], w + 1))

    scene = g.Scene()
    scene.add(g.DomainMode(mode=family))
    scene.add(g.TimeWindow(time=1.4e-9))
    lo, hi = (0.0, 0.0, 0.0), point(0.22, 0.16)
    region = g.DGTDDomain(lo, hi)
    region.add(g.DGTDMesh(max_frequency=1.5e9, geometry_order=2, max_size=0.028))
    region.add(
        g.DGTDSolver(field_order=2, time_integrator=method, mesh_refinement=refine, lts_levels=3)
    )
    if dispersion:
        for i in range(3):
            region.add(g.Material(id=f"a{i}", er=2 + i, se=0.002, mr=1, sm=0))
        region.add(g.AddDebyeDispersion(poles=1, er_delta=[2], tau=[4e-11], material_ids=["a0"]))
        region.add(
            g.AddLorentzDispersion(
                poles=1, er_delta=[1], omega=[2e9], delta=[3e8], material_ids=["a1"]
            )
        )
        region.add(g.AddDrudeDispersion(poles=1, omega=[1e9], alpha=[3e8], material_ids=["a2"]))
        region.add(g.Box(p1=lo, p2=hi, material_ids=["a0", "a1", "a2"]))
    region.add(g.PMLThickness(thickness_m=0.025))
    region.add(g.Waveform(wave_type="ricker", amp=1, freq=1.5e9, id="pulse"))
    kind = g.HertzianDipole if family == "TM" else g.MagneticDipole
    region.add(kind(p1=point(0.07, 0.08), polarisation=axis, waveform_id="pulse"))
    region.add(g.Rx(p1=point(0.13, 0.08), id="probe"))
    scene.add(region)
    return scene


def _run(path, scene, **kwargs):
    g.run(scenes=[scene], outputfile=path, log_level=40, hide_progress_bars=True, **kwargs)
    with h5py.File(path.with_suffix(".h5")) as h5:
        dg = h5["dgtd"]
        assert dg.attrs["spatial_dimension"] == 2
        assert dg["final_fields"].shape == (dg.attrs["triangles"], 6, 3)
        assert dg.attrs["pml_thickness_m"][0:3].min() == 0
        fields = list(dg.attrs["field_components"])
        traces = h5["rxs/rx1"]
        for name in traces:
            if name not in fields:
                assert not traces[name][:].any()
        return np.asarray([traces[name][:] for name in fields])


@requires_gmsh
@pytest.mark.integration
@pytest.mark.parametrize("family", ["TM", "TE"])
def test_rotated_solutions(tmp_path, family):
    results = [_run(tmp_path / a, _scene(family, a)) for a in "xyz"]
    assert np.max(abs(results[0])) > 0
    for rotated in results[1:]:
        np.testing.assert_allclose(
            rotated, results[0], rtol=1e-9, atol=np.max(abs(results[0])) * 1e-11
        )


@requires_gmsh
@pytest.mark.integration
@pytest.mark.parametrize(
    "backend", ["OpenMP", pytest.param("Metal", marks=pytest.mark.gpu),
                pytest.param("CUDA", marks=pytest.mark.gpu)]
)
def test_amr_scan_snapshot_and_stopping(tmp_path, backend, request):
    gpu = [request.getfixturevalue("gpu_device")] if backend == "CUDA" else None
    metal = True if backend == "Metal" else None
    if metal:
        request.getfixturevalue("metal_dgtd_device")
    scene = _scene("TM", "z", refine=True)
    region = scene.dgtd_domain
    region.solver = replace(
        region.solver,
        convergence=g.Convergence(
            frequencies=(1e9,),
            interval=1e-10,
            min_time=1e-9,
        ),
    )
    scene.add(g.SrcSteps(p1=(0.01, 0, 0)))
    scene.add(g.RxSteps(p1=(0.01, 0, 0)))
    region.add(g.RxArray(p1=(0.085, 0.075, np.inf), p2=(0.105, 0.075, np.inf), dl=(0.01, 0, 0)))
    region.add(
        g.Snapshot(
            p1=(0.0, 0.0, 0.0),
            p2=(0.22, 0.16, np.inf),
            dl=(0.01, 0.01, 0.0),
            time=0.9e-9,
            filename="snap",
            fileext=".h5",
        )
    )
    g.run(
        scenes=[scene],
        n=2,
        geometry_fixed=True,
        outputfile=tmp_path / "scan",
        log_level=40,
        hide_progress_bars=True,
        gpu=gpu,
        metal=metal,
        gpu_precision="single" if metal else "double",
    )
    for i in (1, 2):
        with h5py.File(tmp_path / f"scan{i}.h5") as h:
            assert h.attrs["nrx"] == 4
            assert h["rxs/rx1"].attrs["Position"][0] == pytest.approx(0.13 + 0.01 * (i - 1))
            assert h["dgtd/line_sources/src1"].attrs["Position"][0] == pytest.approx(
                0.07 + 0.01 * (i - 1)
            )
            assert len(h["dgtd/convergence/field_energy_J_per_m"]) > 0
            assert h["dgtd/mesh_refinement/pass_1"].attrs["samples"] > 0
            assert h["dgtd"].attrs["backend"] == backend
            with h5py.File(tmp_path / f"scan{i}_snaps/snap.h5") as snap:
                assert snap["Ez"].shape == (22, 16, 1)
                assert not snap["Hz"][:].any()
                assert np.max(abs(snap["Ez"][:])) > 0
                # The stepped RxArray lies at snapshot cell centres.
                index = snap.attrs["iteration"]
                expected = [h[f"rxs/rx{j}/Ez"][index] for j in (2, 3, 4)]
                np.testing.assert_allclose(
                    snap["Ez"][7 + i : 10 + i, 7, 0], expected, rtol=2e-5 if metal else 1e-10
                )


@requires_gmsh
@pytest.mark.integration
@pytest.mark.parametrize("family", ["TE", "TM"])
def test_poles_and_conductivity(tmp_path, family):
    traces = _run(tmp_path / "loss", _scene(family, "z", "rk4", dispersion=True))
    assert np.isfinite(traces).all() and np.max(abs(traces)) > 0


@requires_gmsh
@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize("family,method", [("TM", "rk4"), ("TE", "lts-ab3")])
def test_device_equivalence(tmp_path, gpu_device, family, method):
    def run(name, gpu):
        return _run(tmp_path / name, _scene(family, "z", method, dispersion=True), gpu=gpu)

    expected, actual = run("cpu", None), run("cuda", [gpu_device])
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=np.max(abs(expected)) * 1e-10)


@requires_gmsh
@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize("family", ["TE", "TM"])
@pytest.mark.parametrize("axis,method", [("z", "rk4"), ("x", "ab3"), ("y", "lts-ab3")])
def test_metal_equivalence(tmp_path, metal_dgtd_device, family, axis, method):
    expected = _run(tmp_path / "cpu", _scene(family, axis, method, dispersion=True))
    actual = _run(
        tmp_path / "metal",
        _scene(family, axis, method, dispersion=True),
        metal=True,
        gpu_precision="single",
    )
    for host, device in zip(expected, actual):
        np.testing.assert_allclose(device, host, rtol=2e-3, atol=np.max(abs(host)) * 2e-4)
    with h5py.File(tmp_path / "cpu.h5") as cpu, h5py.File(tmp_path / "metal.h5") as gpu:
        ref, dg = cpu["dgtd"], gpu["dgtd"]
        assert dg.attrs["backend"] == "Metal" and dg.attrs["field_precision"] == "single"
        assert dg["final_fields"].dtype == np.float32
        assert dg.attrs["time_integrator"] == method
        if method != "rk4":
            np.testing.assert_array_equal(dg["element_time_stride"], ref["element_time_stride"])
        assert dg.attrs["field_energy_J_per_m"] == pytest.approx(
            ref.attrs["field_energy_J_per_m"], rel=2e-4, abs=0
        )
        for i in range(3):
            host, device = ref["final_fields"][..., i], dg["final_fields"][..., i]
            np.testing.assert_allclose(device, host, rtol=2e-3, atol=2e-4 * np.max(abs(host)))

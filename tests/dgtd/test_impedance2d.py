"""Analytical reflection, passive magnetic kicks and curved 2D DGTD conductors."""

import json
from importlib.util import find_spec
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from scipy import sparse

import gprMax as g
from gprMax.dgtd import _RegionSpec
from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.evolution2d import Evolution2D
from gprMax.dgtd.impedance2d import bind_midpoint
from gprMax.dgtd.operator2d import DGOperator2D
from gprMax.impedance_surfaces import SurfaceImpedanceModel
from gprMax.materials import Material
from gprMax.mode2d import mode2d_geometry

needs_gmsh = pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")


def _guide(mode, method, law, cells=8, order=3, sides=None):
    """Parallel plates from x=0 to x=1 in units with wave speed 1 and impedance 2."""
    x = np.linspace(0, 1, cells + 1)
    points = np.array([[u, v] for u in x for v in (0.0, 1 / cells)])
    i = np.arange(0, 2 * cells, 2)
    tri = np.vstack((np.column_stack((i, i + 2, i + 1)), np.column_stack((i + 2, i + 3, i + 1))))
    edges = [[0, 1], [2 * cells, 2 * cells + 1]] + [[j, j + 2] for j in range(2 * cells)]
    side = sides or ("pmc" if mode == "TM" else "pec")
    mesh = SimpleNamespace(
        points=points,
        tri=tri,
        tri_nodes=tri,
        bary=np.eye(3),
        geometry_order=1,
        edge=edges,
        edge_group=["inlet", law.ID] + [side] * (2 * cells),
        tri_group=["free_space"] * len(tri),
    )
    spec = _RegionSpec(
        None,
        solid_cad={},
        order=order,
        time_integrator=method,
        mode=mode2d_geometry("2D " + mode + "z"),
        bounds=((0, 0, 0), (1, 1 / cells, np.inf)),
    )
    walls = {"inlet": SurfaceImpedanceModel("inlet", D=2), law.ID: law}
    return DGOperator2D(mesh, spec, [Material(0, "free_space")], walls, 0.5, 2.0)


@pytest.mark.parametrize("mode", ["TM", "TE"])
@pytest.mark.parametrize(
    "law",
    [
        SurfaceImpedanceModel("right", D=0),
        SurfaceImpedanceModel("right", D=np.inf),
        SurfaceImpedanceModel("right", D=2.0),
        SurfaceImpedanceModel("right", D=0.5),
        SurfaceImpedanceModel("right", D=0.7, A=[[-3, 0], [0, -6]], B=[0.4, 0.7], C=[-0.4, -0.7]),
    ],
    ids=["pec", "pmc", "matched", "resistive", "fitted"],
)
def test_normal_incidence_complex_reflection(mode, law):
    # Solve the actual semidiscrete system for a 1 V/m travelling wave entering
    # through the matched left wall. No phase alignment or fitted amplitude.
    k = 1.9
    op = _guide(mode, "rk4", law)
    system = Evolution2D(op, np.zeros_like(op.uv))
    forcing = np.zeros(system.size)
    rhs = forcing[: op.size].reshape(op.k, op.n, 3)
    e = 0 if op.tm else 1
    for (cell, face), tag in op.walls.items():
        if tag == "inlet":
            length = op.spec.bounds[1][1]
            weights = op.ref.edge.mass.sum(axis=0)
            lift = op.mass_inverse[cell][:, op.ref.faces[face]] @ (weights * length)
            rhs[cell, :, e] = op.inverse_mass[cell, e] * lift / 2
            rhs[cell, :, 2] = -op.sign * op.inverse_mass[cell, 2] * lift
    matrix = 1j * k * sparse.eye(system.size) - system.matrix
    solution = sparse.linalg.spsolve(matrix.tocsc(), forcing)
    fields = solution[: op.size].reshape(rhs.shape)
    z = law.impedance(k / (2 * np.pi)).item()
    reflection = 1 if law.is_pmc else (z - 2) / (z + 2)
    x = op.uv[..., 0]
    incident = np.exp(-1j * k * x)
    reflected = reflection * np.exp(-1j * k * (2 - x))
    # P3, k*h = 0.2375. The amplitude error includes propagation in both directions.
    np.testing.assert_allclose(fields[..., e], incident + reflected, atol=2e-5, rtol=0)
    np.testing.assert_allclose(
        -op.sign * 2 * fields[..., 2], incident - reflected, atol=2e-5, rtol=0
    )


@pytest.mark.parametrize("mode", ["TM", "TE"])
def test_multiple_impedance_edges_obey_midpoint_power_balance(mode):
    # The positive-real load Z(s) = D + 1/(s+4) stores x^2/2 per unit length.
    # The matched entrance and the three other edges must be solved together
    # on each cell, even though they have different resistances and histories.
    law = SurfaceImpedanceModel("load", D=0.7, A=[[-4.0]], B=[1], C=[1])
    op = _guide(mode, "verlet", law, cells=1, order=2, sides="load")
    dt = 0.025
    state = np.random.default_rng(14).normal(size=op.size)
    rhs = np.zeros_like(state)
    boundary = bind_midpoint(op, OpenMP(1), state, rhs, dt)
    rule, weight = np.polynomial.legendre.leggauss(op.n * 2)
    phi = op.ref.edge.basis(np.column_stack((1 - rule, 1 + rule)) / 2)
    histories = {}
    fields = state.reshape(op.k, op.n, 3)
    for _ in range(4):
        before = op.energy(fields)
        rhs.fill(0)
        boundary.apply()
        average = (state + dt / 2 * rhs).reshape(fields.shape)
        power = 0
        for edge, tag in op.walls.items():
            cell, face = edge
            local = phi @ average[cell, op.ref.faces[face]]
            a, b = op.xyz[cell, [(face + 1) % 3, (face + 2) % 3]]
            current = -local[:, 1:] @ (b - a) if op.tm else local[:, 2]
            voltage = op.wall_models[tag].D * current
            if tag == "load":
                old = histories.get(edge, 0)
                mid = (old + dt / 2 * current) / (1 + 2 * dt)
                histories[edge] = 2 * mid - old
                voltage = voltage + mid
            power += weight @ (voltage * current) / 2
        state += dt * rhs
        np.testing.assert_allclose(before - op.energy(fields), dt * power, atol=2e-14, rtol=0)


def test_unsupported_active_load():
    active = SurfaceImpedanceModel("active", D=-1, allow_active=True)
    with pytest.raises(ValueError, match="active"):
        _guide("TM", "rk4", active)


def test_reserved_label():
    with pytest.raises(ValueError, match="Reserved DGTD boundary names"):
        _guide("TE", "rk4", SurfaceImpedanceModel("pmc", D=2))


@needs_gmsh
@pytest.mark.integration
def test_fitted_plate_has_independent_sides(tmp_path):
    model = g.Scene()
    model.add(g.TimeWindow(time=0.8e-9))
    model.add(g.DomainMode(mode="TM"))
    model.add(g.OMPThreads(n=2))
    domain = g.DGTDDomain((0, 0, 0), (0.06, 0.05, np.inf))
    model.add(domain)
    domain.add(g.DGTDMesh(max_frequency=4e9, geometry_order=2))
    domain.add(g.SurfaceImpedance(id="metal", preset="copper", fit_frequency_range=(0.5e9, 4e9)))
    domain.add(g.Plate(p1=(0.03, 0, 0), p2=(0.03, 0.05, np.inf), material_id="metal"))
    domain.add(g.Waveform(wave_type="ricker", amp=1, freq=3e9, id="wave"))
    domain.add(g.HertzianDipole(p1=(0.01, 0.025, np.inf), polarisation="z", waveform_id="wave"))
    domain.add(g.Rx(p1=(0.02, 0.025, np.inf), outputs=["Ez"]))
    domain.add(g.Rx(p1=(0.04, 0.025, np.inf), outputs=["Ez"]))
    g.run(scenes=[model], outputfile=tmp_path / "result", log_level=40, hide_progress_bars=True)
    with h5py.File(tmp_path / "result.h5") as h:
        assert np.linalg.norm(h["rxs/rx1/Ez"][:]) > 0
        np.testing.assert_array_equal(h["rxs/rx2/Ez"][:], 0)


@needs_gmsh
@pytest.mark.integration
@pytest.mark.parametrize("direct", [False, True])
def test_imported_wall(tmp_path, direct):
    path = tmp_path / "wall.geo"
    path.write_text(
        'SetFactory("OpenCASCADE"); Rectangle(1)={0,0,0,0.08,0.05};\n'
        'Physical Surface("free_space")={1}; Physical Curve("side")={1};\n'
    )
    model = g.Scene()
    model.add(g.TimeWindow(time=0.2e-9))
    model.add(g.DomainMode(mode="TE"))
    model.add(g.OMPThreads(n=2))
    domain = g.DGTDDomain((0, 0, 0), (0.08, 0.05, np.inf))
    model.add(domain)
    if direct:
        law = SurfaceImpedanceModel("lining", D=213)
    else:
        law = "lining"
        domain.add(g.SurfaceImpedance(id=law, resistance=213))
    domain.add(g.GmshGeometry(path, boundaries={"side": law}))
    domain.add(g.DGTDMesh(max_frequency=2e9))
    g.run(scenes=[model], outputfile=tmp_path / "result", log_level=40, hide_progress_bars=True)
    with h5py.File(tmp_path / "result.h5") as h:
        models = json.loads(h["dgtd/impedance_models"][()])
        assert models["lining"]["D"] == 213
        assert set(h["dgtd/edge_names"].asstr()[:]) == {"lining", "pec"}


def _cylinder(mode, method, law):
    scene = g.Scene()
    scene.add(g.DomainMode(mode=mode))
    scene.add(g.OMPThreads(n=2))
    lower, upper = (0.060, 0.060, 0), (0.140, 0.140, np.inf)
    if "verlet" in method:
        scene.add(g.Domain(p1=(0.200, 0.200, np.inf)))
        scene.add(g.Discretisation(p1=(0.005,) * 3))
        scene.add(g.PMLThickness(thickness=4))
        region = g.SubGridDGTD(lower, upper)
    else:
        region = g.DGTDDomain(lower, upper)
    scene.add(g.TimeWindow(time=0.9e-9))
    scene.add(region)
    region.add(g.DGTDMesh(preset="coarser", max_frequency=5e9, geometry_order=2))
    region.add(g.DGTDSolver(field_order=2, time_integrator=method))
    if law == "copper":
        region.add(g.SurfaceImpedance(id=law, preset=law, fit_frequency_range=(0.5e9, 5e9)))
    region.add(g.Cylinder(p1=(0.1, 0.1, 0), p2=(0.1, 0.1, np.inf), r=0.011, material_id=law))
    field = "Ez" if mode == "TM" else "Hz"
    kind = g.HertzianDipole if mode == "TM" else g.MagneticDipole
    region.add(g.Waveform(wave_type="ricker", amp=1, freq=3e9, id="wave"))
    region.add(kind(p1=(0.075, 0.100, np.inf), polarisation="z", waveform_id="wave"))
    region.add(g.Rx(p1=(0.084, 0.100, np.inf), id="probe", outputs=[field]))
    return scene, field


def _run(path, mode, method, law="copper", gpu=None, metal=None):
    scene, field = _cylinder(mode, method, law)
    g.run(
        scenes=[scene],
        outputfile=path,
        hide_progress_bars=True,
        log_level=40,
        cpu_precision="double",
        gpu=gpu,
        metal=metal,
        gpu_precision="single" if metal else "double",
    )
    with h5py.File(path.with_suffix(".h5")) as h:
        dg = h["dgtd"]
        rx = dg if "verlet" in method else h
        values = rx["rxs/rx1/" + field][:]
        assert np.isfinite(values).all() and np.any(values)
        names = dg["edge_names"].asstr()[:][dg["edge_group"][:]]
        wall = dg["edge3"][:][names == law]
        assert len(wall)
        nodes = dg["vertices"][:][wall, :2]
        np.testing.assert_allclose(np.linalg.norm(nodes - 0.1, axis=2), 0.011, atol=1e-12)
        if law == "copper":
            metadata = json.loads(dg["impedance_models"][()])[law]
            assert metadata["preset"] == law and metadata["fit_pole_count"] > 0
            assert len(json.loads(dg.attrs["impedance_sha256"])[law]) == 64
        return values, dg.attrs["integration_dt"]


@needs_gmsh
@pytest.mark.integration
@pytest.mark.parametrize("mode,method", [("TM", "verlet"), ("TE", "lts-verlet")])
def test_coupled_copper_changes_the_pec_signal(tmp_path, mode, method):
    signal, dt = _run(tmp_path / "copper", mode, method)
    reference, reference_dt = _run(tmp_path / "pec", mode, method, "pec")
    assert dt == reference_dt
    relative = np.linalg.norm(signal - reference) / np.linalg.norm(reference)
    assert 1e-6 < relative < 0.005


@needs_gmsh
@pytest.mark.integration
@pytest.mark.parametrize("mode,method", [("TM", "rk4"), ("TE", "lts-ab3")])
def test_standalone_copper(tmp_path, mode, method):
    _run(tmp_path / "copper", mode, method)


@needs_gmsh
@pytest.mark.slow
@pytest.mark.integration
@pytest.mark.parametrize("mode", ["TM", "TE"])
@pytest.mark.parametrize("coupled", [False, True])
def test_resistive_cylinder_scattering_width(tmp_path, mode, coupled):
    from examples.dgtd.impedance_cylinder.dgtd_impedance_2d import analytic_width, scene

    path = tmp_path / "cylinder"
    g.run(
        scenes=[scene(mode, coupled=coupled)],
        outputfile=path,
        hide_progress_bars=True,
        log_level=40,
    )
    with h5py.File(path.with_suffix(".h5")) as h:
        root = h["dgtd"] if coupled else h
        measured = root["ntff/box/frequency/s/far_field/ff1/fields/scattering_width"][0]
    # P2 curved edges. The Yee interface dominates the backscatter error.
    np.testing.assert_allclose(
        measured, analytic_width(mode, 188.0), rtol=0.02 if coupled else 0.006
    )


@needs_gmsh
@pytest.mark.gpu
@pytest.mark.integration
@pytest.mark.parametrize("backend", ["cuda", "metal"])
@pytest.mark.parametrize("mode,method", [("TM", "lts-ab3"), ("TE", "lts-verlet")])
def test_device_copper_trace(tmp_path, mode, method, backend, request):
    if backend == "metal":
        request.getfixturevalue("metal_dgtd_device")
        device = {"metal": True}
    else:
        device = {"gpu": [request.getfixturevalue("gpu_device")]}
    reference, dt = _run(tmp_path / "cpu", mode, method)
    actual, device_dt = _run(tmp_path / backend, mode, method, **device)
    assert dt == device_dt
    error = np.linalg.norm(actual - reference) / np.linalg.norm(reference)
    assert error < (1e-5 if backend == "metal" else 1e-8)

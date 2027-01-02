"""Local polynomial spaces on the two conservative DGTD–Yee subgrid paths."""

from dataclasses import replace
from importlib.util import find_spec
from math import inf
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.coupling import YeeCoupling
from gprMax.dgtd.coupling2d import YeeCoupling2D
from gprMax.dgtd.hp import configure
from gprMax.dgtd.hp_coupled import protected_planar
from gprMax.dgtd.operator import DGOperator
from gprMax.dgtd.operator2d import DGOperator2D
from gprMax.dgtd.runtime import DGTDRuntime
from gprMax.dgtd.subgrid2d import DGTDRuntime2D, _coupled_rate
from gprMax.dgtd.user_objects import _DegreePolicy
from gprMax.impedance_surfaces import SurfaceImpedanceModel
from testing.dgtd.hp_refinement.controls import OrderSolver
from tests.dgtd.test_coupling2d import _patch
from tests.dgtd.test_dgtd import _nonmatching_box, _single_cell_mesh
from tests.dgtd.test_impedance2d import _guide


def _split(points, cells):
    """Add interior cells while retaining each nonmatching Yee face."""
    centers = points[cells].mean(axis=1)
    ids = len(points) + np.arange(len(cells))
    children = []
    for i in range(cells.shape[1]):
        child = cells.copy()
        child[:, i] = ids
        children.append(child)
    return np.vstack((points, centers)), np.vstack(children)


def _orders(xyz):
    return np.where(xyz[:, 0] < xyz[:, 1], 1, 2)


def _initial(op, n, components):
    assert set(op.hp.orders) == {1, 2, 3}
    np.testing.assert_array_equal(op.hp.orders[np.asarray(op.yee)[:, 0]], 3)
    state = np.random.default_rng(183).normal(size=n)
    volume = state[: op.size].reshape(-1, components)
    volume[:] = op.hp.projector @ volume
    return state


def test_protected_planar_ports_and_walls():
    op = _guide("TM", "verlet", SurfaceImpedanceModel("outlet", D=2))
    feeds = [
        g.EigenmodePort(
            port=1,
            p1=(0.5, 0, inf),
            p2=(0.5, 0.125, inf),
            direction="+",
            modes=1,
            launch_offset=0.125,
        ),
        g.VoltageSource((0.8, 0.03, inf), "z", 50, "pulse"),
    ]
    # Matched ends, reference and launch cuts, and the gap in cell 6.
    np.testing.assert_array_equal(protected_planar(op, feeds), [0, 3, 4, 6, 10, 11, 15])
    np.testing.assert_array_equal(
        protected_planar(op, feeds, terminals=False), [0, 3, 4, 10, 11, 15]
    )


@pytest.mark.parametrize("mode", ["TM", "TE"])
@pytest.mark.parametrize("nested", [False, True])
def test_planar_hp_power_and_reversal(mode, nested):
    grid, base = _patch(mode, "z")
    mesh = base.mesh
    mesh.points, mesh.tri = _split(mesh.points, mesh.tri)
    mesh.tri_nodes = mesh.tri
    mesh.tri_group = np.full(len(mesh.tri), "free_space")
    spec = replace(base.spec, hp_refinement=_DegreePolicy(orders=_orders))
    op = DGOperator2D(mesh, spec, grid.materials, {}, 1.0, 1.0)
    configure(op, ())
    link = YeeCoupling2D(op, grid)
    rate = _coupled_rate(op, link)
    initial = _initial(op, rate.shape[1], 3)
    volume = initial[: op.size].reshape(op.k, op.n, 3)
    gradient = np.r_[
        ((op.mass @ volume) / op.inverse_mass[:, None, :]).ravel(),
        link.e_mass * initial[op.size : -len(link.h_ids)],
        link.h_mass * initial[-len(link.h_ids) :],
    ]
    rhs = rate @ initial
    rows = rhs[: op.size].reshape(-1, 3)
    rows[:] = op.hp.projector @ rows
    assert abs(gradient @ rhs) < 2e-12

    run = DGTDRuntime2D.__new__(DGTDRuntime2D)
    strides = np.resize([8, 1, 4], op.k) if nested else None
    run.geometry = SimpleNamespace(op=op, link=link, strides=strides)
    run.sources, run.histories = (), []
    run.dt, run.tick = op.dt_limit / 8, 0
    run.state, run.rhs = initial.copy(), np.zeros_like(initial)
    run._bind_verlet(OpenMP(1))
    magnetic = np.r_[
        np.tile([name.startswith("H") for name in op.components], op.n * op.k),
        np.zeros(len(link.edge_ids), bool),
        np.ones(len(link.h_ids), bool),
    ]
    for step in range(2):
        run._block(8)
        if step == 0:
            assert np.linalg.norm(run.state - initial) > 0.01 * np.linalg.norm(initial)
        fields = run.state[: op.size].reshape(-1, 3)
        np.testing.assert_allclose(fields, op.hp.projector @ fields, atol=2e-13, rtol=0)
        run.state[magnetic] *= -1
    np.testing.assert_allclose(run.state, initial, atol=2e-13, rtol=0)


@pytest.mark.parametrize("method", ["verlet", "lts-verlet"])
def test_tetrahedral_hp_reversal(monkeypatch, method):
    monkeypatch.setattr(g.config, "m0", 1.0)
    mesh, grid, spec = _nonmatching_box(3)
    mesh["vertices"], mesh["tet"] = _split(mesh["vertices"], mesh["tet"])
    mesh["tet_group"] = np.zeros(len(mesh["tet"]), int)
    spec.hp_refinement = _DegreePolicy(orders=_orders)
    op = DGOperator(mesh, spec, grid.materials, {}, 1.0, 1.0)
    op.wall[:, :, 0][op.plus[:, :, 0] >= 0] = -1
    configure(op, ())
    link = YeeCoupling(op, grid, 1.0)
    grid.dt = 0.04
    grid.dgtd_region = g.SubGridDGTD()
    grid.dgtd_geometry = SimpleNamespace(
        op=op,
        link=link,
        steps=8,
        dt=grid.dt / 16,
        integrator=method,
        strides=np.resize([1, 8, 1, 4, 8], op.k).astype(np.uint8),
    )
    rng = np.random.default_rng(91)
    for name in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
        setattr(grid, name, rng.normal(size=grid.Ex.shape))
    run = DGTDRuntime(grid, OpenMP(1))
    initial = _initial(op, run.state.size, 6)
    run.state[:] = initial
    initial_h = run.boundary_h.copy()
    fields = run.state[: op.size].reshape(-1, 6)
    for step in range(2):
        for _ in range(4):
            run._half_step()
        if step == 0:
            assert np.linalg.norm(run.state - initial) > 0.01 * np.linalg.norm(initial)
        np.testing.assert_allclose(fields, op.hp.projector @ fields, atol=2e-13, rtol=0)
        fields[:, 3:] *= -1
        run.boundary_h *= -1
    np.testing.assert_allclose(run.state, initial, atol=2e-13, rtol=0)
    np.testing.assert_allclose(run.boundary_h, initial_h, atol=2e-13, rtol=0)


def _run(path, mode, method, *, gpu=None, metal=None, hp=None, refine=False, metal_precision="single"):
    """Launch inside a native patch and sample both sides of its Yee seam."""
    planar = mode != "3D"
    scene = g.Scene()
    if planar:
        scene.add(g.DomainMode(mode=mode))
    scene.add(g.Domain(p1=(0.09, 0.09, inf if planar else 0.09)))
    scene.add(g.Discretisation(p1=(0.003,) * 3))
    scene.add(g.PMLThickness(thickness=4))
    scene.add(g.OMPThreads(n=2))
    scene.add(g.TimeWindow(iterations=48 if planar and hp is not None else 32))
    scene.add(g.Waveform(wave_type="ricker", amp=1, freq=5e9, id="pulse"))
    patch = g.SubGridDGTD(
        p1=(0.036, 0.036, 0 if planar else 0.036),
        p2=(0.054, 0.054, inf if planar else 0.054),
    )
    patch.add(g.DGTDMesh("coarser", max_frequency=6e9, geometry_order=1, min_size=0.007))
    if hp is None:
        hp = _DegreePolicy(orders=lambda xyz: np.ones(len(xyz), int))
    patch.add(
        OrderSolver(
            field_order=2,
            time_integrator=method,
            hp_refinement=hp,
            mesh_refinement=refine,
            backend="metal" if metal else "auto",
        )
    )
    z = inf if planar else 0.045
    source = g.MagneticDipole if mode == "TE" else g.HertzianDipole
    component = "Hz" if mode == "TE" else "Ez"
    patch.add(source(p1=(0.041, 0.045, z), polarisation="z", waveform_id="pulse"))
    scene.add(patch)
    for x, name in ((0.048, "inside"), (0.063, "through")):
        scene.add(g.Rx(p1=(x, 0.045, z), id=name, outputs=[component]))
    g.run(
        scenes=[scene],
        outputfile=path,
        cpu_precision="double",
        gpu_precision=metal_precision if metal else "double",
        gpu=gpu,
        metal=metal,
        hide_progress_bars=True,
        log_level=40,
    )
    with h5py.File(path.with_suffix(".h5")) as out:
        group = out["dgtd"]
        local = group["hp"]
        protected = local["protected"][:]
        assert protected.any()
        np.testing.assert_array_equal(local["orders"][:][protected], 2)
        assert 0 < local.attrs["dof_ratio"] < 1
        assert local.attrs["storage"] == "expanded"
        assert local.attrs["strategy"] == ("explicit" if hp.orders is not None else "pilot")
        if hp.orders is None:
            pilot = group["mesh_refinement/pass_1"]
            assert pilot.attrs["hp_pilot_degree"] == 2
            assert np.max(pilot["hp_residual"]) > 0
        if method == "lts-verlet":
            assert np.max(group["element_time_stride"]) > 1
        backend = "CUDA" if gpu is not None else "OpenMP"
        if metal:
            backend = "Metal" if metal_precision == "single" else "Metal+OpenMP"
            assert group.attrs["field_precision"] == metal_precision
            if metal_precision == "double":
                assert group.attrs["operator_arithmetic"] == "software binary64 + CPU FP64"
        assert group.attrs["backend"] == backend
        fields = np.array([out[f"rxs/rx{i}/{component}"][:] for i in (1, 2)])
        assert np.isfinite(fields).all() and np.all(np.max(np.abs(fields), axis=1) > 0)
        return fields


requires_gmsh = pytest.mark.skipif(find_spec("gmsh") is None, reason="requires DGTD mesher")


@pytest.mark.integration
@requires_gmsh
def test_imported_hp_pilot_preserves_geometry_and_uniform_solution(tmp_path):
    """A Q1 mesh with all six tetrahedra on the seam stays at P2."""
    mesh = _single_cell_mesh(tmp_path)

    def solve(name, hp):
        scene = g.Scene()
        scene.add(g.Domain(p1=(0.09,) * 3))
        scene.add(g.Discretisation(p1=(0.003,) * 3))
        scene.add(g.PMLThickness(thickness=4))
        scene.add(g.OMPThreads(n=2))
        scene.add(g.TimeWindow(iterations=31))
        scene.add(g.Waveform(wave_type="ricker", amp=1, freq=5e9, id="pulse"))
        scene.add(g.HertzianDipole(p1=(0.03, 0.042, 0.042), polarisation="z", waveform_id="pulse"))
        scene.add(g.Rx(p1=(0.054, 0.042, 0.042), id="through", outputs=["Ez"]))
        patch = g.SubGridDGTD()
        patch.add(g.GmshGeometry(mesh, length_scale=0.001, materials={"core": "free_space"}))
        patch.add(g.DGTDMesh(preset=None))
        patch.add(OrderSolver(field_order=2, hp_refinement=hp))
        scene.add(patch)
        path = tmp_path / name
        g.run(
            scenes=[scene],
            outputfile=path,
            hide_progress_bars=True,
            log_level=40,
            cpu_precision="double",
        )
        with h5py.File(path.with_suffix(".h5")) as out:
            assert out["dgtd"].attrs["geometry_order"] == 1
            if hp:
                assert out["dgtd/hp"].attrs["strategy"] == "pilot"
                np.testing.assert_array_equal(out["dgtd/hp/orders"][:], np.full(6, 2))
            return out["rxs/rx1/Ez"][:]

    uniform = solve("uniform", False)
    assert np.any(uniform)
    np.testing.assert_array_equal(solve("automatic", True), uniform)


@pytest.mark.integration
@requires_gmsh
@pytest.mark.parametrize("mode", ["3D", "TM", "TE"])
@pytest.mark.parametrize("method", ["verlet", "lts-verlet"])
def test_coupled_hp_point_drive(tmp_path, mode, method):
    _run(tmp_path / "driven", mode, method)


@pytest.mark.integration
@requires_gmsh
@pytest.mark.parametrize("mode", ["3D", "TM"])
@pytest.mark.parametrize("refine", [False, True])
def test_coupled_hp_pilot(tmp_path, mode, refine):
    hp = _DegreePolicy(max_dof_ratio=0.95)
    _run(tmp_path / "pilot", mode, "lts-verlet", hp=hp, refine=refine)


@pytest.mark.integration
@pytest.mark.gpu
@requires_gmsh
@pytest.mark.parametrize("mode", ["3D", "TM", "TE"])
@pytest.mark.parametrize("method", ["verlet", "lts-verlet"])
def test_coupled_hp_cuda(tmp_path, gpu_device, mode, method):
    cpu = _run(tmp_path / "cpu", mode, method)
    cuda = _run(tmp_path / "cuda", mode, method, gpu=[gpu_device])
    np.testing.assert_allclose(cuda, cpu, rtol=1e-8, atol=1e-11 * np.max(np.abs(cpu)))


@pytest.mark.integration
@pytest.mark.gpu
@requires_gmsh
def test_coupled_hp_cuda_pilot(tmp_path, gpu_device):
    hp = _DegreePolicy()
    cpu = _run(tmp_path / "cpu", "TM", "lts-verlet", hp=hp)
    cuda = _run(tmp_path / "cuda", "TM", "lts-verlet", hp=hp, gpu=[gpu_device])
    np.testing.assert_allclose(cuda, cpu, rtol=1e-8, atol=1e-11 * np.max(np.abs(cpu)))

@pytest.mark.integration
@pytest.mark.gpu
@requires_gmsh
@pytest.mark.parametrize("mode", ["3D", "TM", "TE"])
@pytest.mark.parametrize("method", ["verlet", "lts-verlet"])
def test_coupled_hp_metal(tmp_path, metal_dgtd_device, mode, method):
    """Both receivers must see the same raw signal across the hp/Yee seam."""
    cpu = _run(tmp_path / "cpu", mode, method)
    metal = _run(tmp_path / "metal", mode, method, metal=True)
    assert np.all(np.linalg.norm(metal - cpu, axis=1) < 5e-5 * np.linalg.norm(cpu, axis=1))


@pytest.mark.integration
@pytest.mark.gpu
@requires_gmsh
@pytest.mark.parametrize("mode,method", [("3D", "verlet"), ("3D", "lts-verlet"), ("TM", "lts-verlet")])
def test_coupled_hp_metal_double(tmp_path, metal_dgtd_device, mode, method):
    """Keep the double Yee/DG interface and the same nested clocks on a hybrid solve."""
    cpu = _run(tmp_path / "cpu", mode, method)
    metal = _run(tmp_path / "metal", mode, method, metal=True, metal_precision="double")
    assert np.all(np.linalg.norm(metal - cpu, axis=1) < 1e-10 * np.linalg.norm(cpu, axis=1))

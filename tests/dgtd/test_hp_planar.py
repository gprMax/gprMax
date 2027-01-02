"""Compact mixed-order triangles, including flux, time integration and observation."""

from dataclasses import replace
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from scipy import sparse
from scipy.linalg import block_diag

import gprMax as g
from gprMax.dgtd import _RegionSpec
from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.evolution2d import Evolution2D
from gprMax.dgtd.hp import configure
from gprMax.dgtd.hp_coupled import protected_planar
from gprMax.dgtd.lts import dyadic_strides
from gprMax.dgtd.monitors2d import LineSources
from gprMax.dgtd.operator2d import DGOperator2D
from gprMax.dgtd.reference import Simplex
from gprMax.dgtd.stepping2d import PlanarStepper
from gprMax.dgtd.user_objects import _DegreePolicy
from gprMax.dgtd.waves2d import Waves2D
from gprMax.impedance_surfaces import SurfaceImpedanceModel
from gprMax.materials import Material
from gprMax.mode2d import mode2d_geometry
from testing.dgtd.hp_refinement.controls import OrderSolver, with_orders
from tests.dgtd.test_impedance2d import _guide
from tests.dgtd.test_ports2d import _operator
from tests.dgtd.test_standalone2d import _pair, requires_gmsh
from tests.dgtd.test_voltage2d import _scene as terminal_scene


def _system(op, orders):
    op.spec = replace(op.spec, hp_refinement=_DegreePolicy(orders=orders))
    configure(op, [])
    return Evolution2D(op, np.zeros_like(op.uv))


@pytest.mark.parametrize("family", ["TM", "TE"])
@pytest.mark.parametrize("degree", [1, 2, 3])
def test_reduced_operator_matches_native_degree(family, degree):
    op = _pair(family, "rk4", p=4)
    native = _pair(family, "rk4", p=degree)
    system = _system(op, [degree, degree])
    assert system.size == native.size < op.size
    np.testing.assert_allclose(op.dt_limits, native.dt_limits)
    np.testing.assert_allclose(system.matrix.toarray(), native.curl.toarray(), atol=3e-11)


@pytest.mark.parametrize("family", ["TM", "TE"])
def test_shared_trace_energy_and_source_integral(family):
    for method in ("verlet", "rk4"):
        op = _pair(family, method, p=4)
        system = _system(op, [4, 1])
        p = system.space.prolong.toarray()
        mass = p.T @ np.kron(block_diag(*op.mass), np.eye(3)) @ p
        work = mass @ system.matrix
        power = np.linalg.eigvalsh(work + work.T)
        assert power[-1] < 2e-12
        if method == "verlet":
            assert power[0] > -2e-12
        else:
            assert power[0] < -1e-3

    kind = g.HertzianDipole if family == "TM" else g.MagneticDipole
    src = kind(p1=(0.5, 0.5, np.inf), polarisation="z", waveform_id="s")
    wave = SimpleNamespace(calculate_value=lambda t, dt: 2.5)
    lines = LineSources(op, [src], {"s": wave}, 0.01)
    plan = SimpleNamespace(dt=0.01, ticks=1, strides=None)
    stepper = PlanarStepper(OpenMP(1), system, (), plan, lines=lines)
    stepper.rk.refresh(None, 0)
    rhs = (p @ stepper.rk.rhs).reshape(op.k, op.n, 3)
    np.testing.assert_allclose((op.mass @ rhs).sum(axis=1)[:, op.scalar], [-1.25, -1.25])


@pytest.mark.parametrize("family", ["TM", "TE"])
def test_curved_shared_edge(family):
    op = _pair(family, "verlet", p=3)
    mesh = op.mesh
    mesh.geometry_order = 2
    mesh.bary = Simplex(2, 2).nodes
    points = (mesh.bary @ op.xyz).reshape(-1, 2)
    points[(points == 0.5).all(axis=1)] += 0.06
    mesh.tri_nodes = 4 + np.arange(len(points)).reshape(2, -1)
    mesh.points = np.vstack((mesh.points, points))
    op = DGOperator2D(mesh, op.spec, [Material(0, "free_space")], {}, 1.0, 1.0)
    system = _system(op, [1, 3])
    p = system.space.prolong.toarray()
    mass = p.T @ np.kron(block_diag(*op.mass), np.eye(3))
    reduced = mass @ p
    np.testing.assert_allclose(reduced @ system.space.restrict, mass, atol=1e-14)
    work = reduced @ system.matrix
    np.testing.assert_allclose(work + work.T, 0, atol=2e-12)


@pytest.mark.parametrize("family", ["TM", "TE"])
def test_wall_and_stretch_histories(family):
    law = SurfaceImpedanceModel("load", D=0.7, A=[[-4.0]], B=[1], C=[1])
    op = _guide(family, "rk4", law)
    rates = np.zeros_like(op.uv)
    rates[3, :, 0] = np.arange(op.n)
    op.pml_nodes = np.any(rates > 0, axis=2)
    native = Evolution2D(op, rates)
    op.spec = replace(op.spec, hp_refinement=_DegreePolicy(orders=[2] * op.k))
    configure(op, [], [3], protected=protected_planar(op, []))
    system = Evolution2D(op, rates)
    assert system.field_size < op.size and op.hp.orders[3] == 3
    count = system.size - system.field_size
    assert count == native.size - op.size > 0
    np.testing.assert_array_equal(system.owners[-count:], native.owners[-count:])
    p = sparse.block_diag((system.space.prolong, sparse.eye(count)))
    r = sparse.block_diag((system.space.restrict, sparse.eye(count)))
    x = np.random.default_rng(31).normal(size=system.size)
    np.testing.assert_allclose(system.matrix @ x, r @ (native.matrix @ (p @ x)), atol=1e-11)
    original, samples = op.curl, len(op.wall_samples)
    system.space.release_assembly(incident=False)
    assert op.curl is not original and (op.curl != original).nnz == 0
    assert len(op.wall_samples) == samples


@requires_gmsh
@pytest.mark.parametrize("family,psi", [("TM", 90), ("TE", 0)])
def test_plane_wave_cancels_constant_interior(monkeypatch, family, psi):
    objects = [
        g.DiscretePlaneWaveAngles(
            p1=(0.18, 0.14, np.inf),
            p2=(0.42, 0.26, np.inf),
            theta=90,
            phi=31,
            psi=psi,
            waveform_id="drive",
        )
    ]
    op = _operator(monkeypatch, family, objects)
    op.spec = replace(op.spec, hp_refinement=_DegreePolicy(orders=[1] * op.k))
    configure(op, objects, protected=protected_planar(op, objects))
    system = Evolution2D(op, np.zeros_like(op.uv))
    assert system.field_size < op.size and op.hp.protected.any()
    waveforms = {"drive": SimpleNamespace(calculate_value=lambda t, dt: 1.0)}
    waves = Waves2D(op, objects, waveforms, 5e-12, 1000)
    # Price both traces of the incident contour at the production rate.
    from gprMax.dgtd.hp_mesh import work

    strides = np.full(op.k, 4)
    scheduled = strides.copy()
    waves.assign_fast_elements(scheduled)
    priced = SimpleNamespace(op=op, dt=5e-12, strides=strides, objects=objects)
    bound = SimpleNamespace(op=op, dt=5e-12, strides=scheduled)
    assert np.any(scheduled == 1)
    assert work(priced) == pytest.approx(work(bound))
    assert np.all(strides == 4)
    wave = waves.waves[0]
    centers = op.xyz.mean(axis=1)
    exact = np.zeros((op.k, op.n, 3))
    exact[np.all((centers > wave.lo) & (centers < wave.hi), axis=-1)] = wave.field
    plan = SimpleNamespace(dt=5e-12, ticks=1, strides=None)
    stepper = PlanarStepper(OpenMP(1), system, [waves], plan, expand_samples=True)
    stepper.state[:] = system.space.restrict @ exact.ravel()
    system.drive(stepper.drive, [waves], 2e-9)
    assert np.linalg.norm(stepper.drive) > 1
    stepper.rk.refresh(stepper.drive, 2e-9)
    assert np.linalg.norm(stepper.rk.rhs) < 1e-12 * np.linalg.norm(stepper.drive)
    np.testing.assert_allclose(stepper.fields(), exact, atol=1e-14)


def _cavity(n, family, method):
    """A unit square split into graded triangles with a P2 to P3 transition."""
    s = np.linspace(0, 1, n + 1)
    x, y = np.meshgrid(0.45 * s + 0.55 * s**2, s)
    ids = np.arange(x.size).reshape(x.shape)
    a, b, c, d = (i.ravel() for i in (ids[:-1, :-1], ids[:-1, 1:], ids[1:, :-1], ids[1:, 1:]))
    tri = np.vstack((np.c_[a, b, c], np.c_[c, b, d]))
    border = np.r_[ids[0, :-1], ids[:-1, -1], ids[-1, :0:-1], ids[:0:-1, 0]]
    mesh = SimpleNamespace(
        points=np.c_[x.ravel(), y.ravel()],
        tri=tri,
        tri_nodes=tri,
        bary=np.eye(3),
        geometry_order=1,
        edge=np.c_[border, np.roll(border, -1)],
        edge_group=["pec"] * len(border),
        tri_group=["free_space"] * len(tri),
    )
    spec = _RegionSpec(
        None,
        solid_cad={},
        order=3,
        courant=0.25,
        time_integrator=method,
        mode=mode2d_geometry("2D " + family + "z"),
        bounds=((0, 0, 0), (1, 1, np.inf)),
    )
    op = DGOperator2D(mesh, spec, [Material(0, "free_space")], {}, 1.0, 1.0)
    system = _system(op, lambda points: np.where(points[:, 0] < 0.5, 3, 2))
    assert np.unique(op.hp.orders).tolist() == [2, 3]
    u, v = np.pi * op.uv.transpose(2, 0, 1)
    initial = np.zeros((op.k, op.n, 3))
    quarter = np.zeros_like(initial)
    if family == "TM":
        initial[..., 0] = np.sin(u) * np.sin(v)
        quarter[..., 1] = -np.sin(u) * np.cos(v) / np.sqrt(2)
        quarter[..., 2] = np.cos(u) * np.sin(v) / np.sqrt(2)
    else:
        initial[..., 2] = np.cos(u) * np.cos(v)
        quarter[..., 0] = -np.cos(u) * np.sin(v) / np.sqrt(2)
        quarter[..., 1] = np.sin(u) * np.cos(v) / np.sqrt(2)
    duration = 1 / (2 * np.sqrt(2))
    ticks = 4 if method == "lts-ab3" else 1
    steps = int(np.ceil(duration / (op.dt_limit * ticks)))
    dt = duration / (steps * ticks)
    strides = None if method == "rk4" else dyadic_strides(op.dt_limits, dt, ticks)
    if ticks > 1:
        assert np.unique(strides).size > 1
    plan = SimpleNamespace(dt=dt, ticks=ticks, strides=strides)
    stepper = PlanarStepper(OpenMP(1), system, (), plan)
    stepper.state[:] = system.space.restrict @ initial.ravel()
    for _ in range(steps):
        stepper.step()
    error = stepper.fields() - quarter
    return np.sqrt(np.sum(error * (op.mass @ error)) / np.sum(quarter * (op.mass @ quarter)))


@pytest.mark.parametrize("family", ["TM", "TE"])
@pytest.mark.parametrize("method", ["rk4", "ab3", "lts-ab3"])
def test_quarter_period_cavity_convergence(family, method):
    coarse = _cavity(4, family, method)
    fine = _cavity(8, family, method)
    assert fine < min(0.004, coarse / 5)


def _scene(family, method, precision="native"):
    scene = g.Scene()
    scene.add(g.DomainMode(mode=family))
    scene.add(g.OMPThreads(n=1))
    scene.add(g.TimeWindow(iterations=192))
    lo, hi = (0, 0, 0), (0.12, 0.10, np.inf)
    region = g.DGTDDomain(lo, hi)
    scene.add(region)
    region.add(g.DGTDMesh(preset="coarser", max_frequency=2e9, geometry_order=2, max_size=0.014))
    region.add(
        OrderSolver(
            field_order=2,
            time_integrator=method,
            precision=precision,
            hp_refinement=_DegreePolicy(orders=lambda x: np.where(x[:, 0] < 0.07, 1, 2)),
        )
    )
    region.add(g.Material(id="glass", er=2, se=0.002, mr=1, sm=0))
    region.add(g.AddDebyeDispersion(poles=1, er_delta=[2], tau=[4e-11], material_ids=["glass"]))
    region.add(g.Box(p1=lo, p2=hi, material_id="glass", tag="sample"))
    region.add(g.PMLThickness(thickness_m=0.012))
    region.add(g.Waveform(wave_type="sine", amp=1, freq=2e9, id="drive"))
    kind = g.HertzianDipole if family == "TM" else g.MagneticDipole
    region.add(kind((0.045, 0.055, np.inf), "z", "drive"))
    region.add(g.Rx(p1=(0.055, 0.055, np.inf)))
    if family == "TE":
        region.add(g.Rx((0.055, 0.060, np.inf), outputs=["Ix"], current_loop=0.01))
        region.add(g.Rx((0.055, 0.065, np.inf), outputs=["Hz"]))
    return scene


def _mixed_scene(path, family, method, precision="native", gpu=None):
    scene = _scene(family, method, precision)
    if family == "TM" and method == "lts-ab3":
        scene.dgtd_domain.add(
            g.Radiometry(frequencies=0.2e9, tags="sample", waveform_id="drive", id="loss")
        )
    g.run(scenes=[scene], outputfile=path, gpu=gpu, log_level=40, hide_progress_bars=True)
    with h5py.File(path.with_suffix(".h5")) as f:
        hp, fields = f["dgtd/hp"], f["dgtd/final_fields"][:]
        assert hp.attrs["storage"] == "compact"
        assert hp.attrs["strategy"] == "explicit"
        assert hp.attrs["active_dofs"] == 3 * hp["node_offsets"][-1]
        assert hp.attrs["active_dofs"] < hp.attrs["full_dofs"] == fields.size
        assert hp.attrs["state_dofs"] == hp.attrs["active_dofs"] + hp.attrs["auxiliary_dofs"]
        assert hp.attrs["auxiliary_dofs"] > 0
        orders, pinned = hp["orders"][:], hp["protected"][:]
        assert pinned.any() and np.all(orders[pinned] == 2)
        assert fields.dtype == (np.float32 if precision == "mixed" else np.float64)
        # Output remains on the original six-node triangle. Check that every
        # lower-order triangle is linear, including those holding ADE states.
        p2 = Simplex(2, 2)
        affine = fields[orders == 1]
        vertices = p2.basis(np.eye(3)) @ affine
        tol = 1e-7 if precision == "mixed" else 1e-14
        np.testing.assert_allclose(affine, p2.nodes @ vertices, atol=tol * np.max(abs(affine)))
        receiver = f["rxs/rx1/" + ("Ez" if family == "TM" else "Hz")][:]
        assert np.isfinite(fields).all() and np.linalg.norm(receiver) > 0
        if family == "TE":
            expected = 0.01 * (f["rxs/rx3/Hz"][:] - receiver)
            np.testing.assert_allclose(f["rxs/rx2/Ix"][:], expected, atol=1e-12)
        if family == "TM" and method == "lts-ab3":
            loss = f["radiometry/loss/absorbed_power_density"][:]
            assert np.isfinite(loss).all() and np.max(loss) > 0
            return fields, receiver, loss
        return fields, receiver


@requires_gmsh
@pytest.mark.parametrize("family,method", [("TM", "rk4"), ("TE", "lts-ab3"), ("TM", "lts-ab3")])
def test_mixed_precision_planar(tmp_path, family, method):
    native = _mixed_scene(tmp_path / "cpu", family, method)
    mixed = _mixed_scene(tmp_path / "mixed", family, method, precision="mixed")
    for reference, actual in zip(native, mixed):
        assert np.linalg.norm(actual - reference) / np.linalg.norm(reference) < 2e-5


@requires_gmsh
@pytest.mark.gpu
@pytest.mark.parametrize(
    "family,method,precision",
    [("TM", "rk4", "native"), ("TE", "ab3", "native"), ("TM", "lts-ab3", "mixed")],
)
def test_cuda_planar(tmp_path, gpu_device, family, method, precision):
    native = _mixed_scene(tmp_path / "cpu", family, method)
    cuda = _mixed_scene(tmp_path / "cuda", family, method, precision, gpu=[gpu_device])
    for reference, actual in zip(native, cuda):
        tol = 2e-5 if precision == "mixed" else 2e-10
        assert np.linalg.norm(actual - reference) / np.linalg.norm(reference) < tol


@requires_gmsh
@pytest.mark.parametrize("family,resistance", [("TM", 0), ("TE", 50)])
@pytest.mark.parametrize("cuda", [False, pytest.param(True, marks=pytest.mark.gpu)])
def test_mixed_terminal_gap(tmp_path, family, resistance, cuda, request):
    scene = terminal_scene(family, resistance, method="lts-ab3")
    region = scene.dgtd_domain
    region.solver = with_orders(
        region.solver,
        hp_refinement=_DegreePolicy(orders=lambda x: np.where(x[:, 0] < 0.02, 1, 2)),
    )
    gpu = [request.getfixturevalue("gpu_device")] if cuda else None
    g.run(
        scenes=[scene], outputfile=tmp_path / "gap", gpu=gpu, log_level=40, hide_progress_bars=True
    )
    with h5py.File(tmp_path / "gap.h5") as f:
        assert np.unique(f["dgtd/hp/orders"][:]).tolist() == [1, 2]
        feed = f["ports/feed"]
        v, vg, current = (feed[key][:] for key in ("Vtotal", "Vgenerator", "Itotal"))
        assert np.linalg.norm(current) > 0 and np.linalg.norm(v) > 0
        np.testing.assert_allclose(v + resistance * current, vg, atol=1e-12)


def _coupled_gap(policy):
    scene = g.Scene()
    scene.add(g.DomainMode(mode="TE"))
    scene.add(g.Domain(p1=(0.12, 0.12, np.inf)))
    scene.add(g.Discretisation(p1=(0.005,) * 3))
    scene.add(g.PMLThickness(thickness=3))
    scene.add(g.TimeWindow(iterations=20))
    scene.add(g.OMPThreads(n=1))
    scene.add(g.Waveform(wave_type="sine", amp=1, freq=3.5e9, id="drive"))
    patch = g.SubGridDGTD((0.04, 0.04, 0), (0.08, 0.08, np.inf))
    patch.add(g.DGTDMesh(preset="coarser", max_frequency=6e9, geometry_order=1))
    patch.add(
        OrderSolver(
            field_order=2,
            time_integrator="lts-verlet",
            mesh_refinement=policy,
            hp_refinement=_DegreePolicy(orders=lambda x: np.ones(len(x), dtype=int)),
        )
    )
    patch.add(
        g.Box(p1=(0.05, 0.05, 0), p2=(0.07, 0.07, np.inf), material_id="free_space", tag="load")
    )
    patch.add(g.VoltageSource((0.057, 0.058, np.inf), "y", 0, "drive", id="feed", gap="load"))
    scene.add(patch)
    return scene


@requires_gmsh
@pytest.mark.parametrize("coupled", [False, True])
def test_work_ratio_includes_terminal_tiers(tmp_path, coupled):
    """Reconstruct both costs from the clocks that actually advanced a distributed gap."""
    refinement = g.DGTDMeshRefinement(
        pilot_duration=6e-11, target_size=0.002 if coupled else 0.003, max_work_ratio=12
    )
    work = []
    for name, policy in (("base", False), ("refined", refinement)):
        if coupled:
            scene = _coupled_gap(policy)
        else:
            scene = terminal_scene("TM", 0, method="lts-ab3")
            for obj in scene.single_use_objects:
                if isinstance(obj, g.TimeWindow):
                    obj.time = 1e-10
            region = scene.dgtd_domain
            region.solver = with_orders(
                region.solver,
                field_order=3,
                mesh_refinement=policy,
                hp_refinement=_DegreePolicy(orders=lambda x: np.where(x[:, 0] < 0.033, 1, 3)),
            )
        g.run(
            scenes=[scene],
            outputfile=tmp_path / name,
            log_level=40,
            hide_progress_bars=True,
            cpu_precision="double",
        )
        with h5py.File(tmp_path / f"{name}.h5") as f:
            dg = f["dgtd"]
            nodes = np.diff(dg["hp/node_offsets"][:])
            stride = dg["element_time_stride"][:]
            if coupled:
                assert dg.attrs["slow_triangles"] == np.count_nonzero(stride > 1)
                nodes.fill(dg.attrs["nodes_per_element"])
            work.append(np.sum(nodes / stride) / dg.attrs["integration_dt"])
            if policy:
                report = dg["mesh_refinement/pass_1"].attrs
                assert report["accepted"]
                assert report["work_ratio"] == pytest.approx(work[1] / work[0])


@requires_gmsh
def test_fixed_hp_scan_observations(tmp_path):
    scene = _scene("TM", "lts-ab3")
    region = scene.dgtd_domain
    region.solver = with_orders(
        region.solver,
        hp_refinement=True,
        convergence=g.Convergence(frequencies=(2e9,), interval=1e-11, min_time=1e-9),
    )
    scene.add(g.SrcSteps(p1=(0.01, 0, 0)))
    scene.add(g.RxSteps(p1=(0.01, 0, 0)))
    region.add(
        g.Snapshot(
            p1=(0, 0, 0),
            p2=(0.12, 0.10, np.inf),
            dl=(0.01, 0.01, 0),
            iterations=100,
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
    )
    for i in (1, 2):
        with h5py.File(tmp_path / f"scan{i}.h5") as f:
            hp = f["dgtd/hp"]
            assert hp.attrs["strategy"] == "pilot"
            if i == 1:
                orders = hp["orders"][:]
                assert np.unique(orders).tolist() == [1, 2]
            np.testing.assert_array_equal(hp["orders"][:], orders)
            assert f["dgtd/convergence/field_energy_J_per_m"][:].max() > 0
            with h5py.File(tmp_path / f"scan{i}_snaps/snap.h5") as snap:
                field = f["rxs/rx1/Ez"][snap.attrs["iteration"]]
                assert field != 0
                np.testing.assert_allclose(snap["Ez"][4 + i, 5, 0], field, rtol=1e-10)

"""End-to-end tests of hp tetrahedra, including mixed storage, CUDA and Metal."""

from importlib.util import find_spec

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.hp import transfer
from gprMax.dgtd.user_objects import _DegreePolicy
from testing.dgtd.hp_refinement.controls import OrderSolver, with_orders

pytestmark = pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")


def _run(
    path, method, order, orders, *, precision="native", gpu=None, metal=None, debye=False, wall=False,
    iterations=40,
):
    scene = g.Scene()
    scene.add(g.OMPThreads(n=1))
    scene.add(g.TimeWindow(iterations=iterations))
    domain = g.DGTDDomain((0, 0, 0), (0.06, 0.05, 0.06))
    scene.add(domain)
    policy = orders
    if orders is not None and not isinstance(orders, _DegreePolicy):
        policy = _DegreePolicy(orders=orders)
    domain.add(
        OrderSolver(
            field_order=order, time_integrator=method, precision=precision, hp_refinement=policy
        )
    )
    domain.add(g.DGTDMesh(preset="coarser", max_frequency=3e9, geometry_order=1))
    domain.add(g.Waveform(wave_type="sine", amp=1, freq=3e9, id="drive"))
    if wall:
        domain.add(g.SurfaceImpedance(id="skin", preset="copper", fit_frequency_range=(1e9, 4e9)))
        domain.add(g.Plate(p1=(0.045, 0, 0), p2=(0.045, 0.05, 0.06), material_id="skin"))
    if debye:
        domain.add(g.Material(er=2, se=0.001, mr=1, sm=0, id="soil"))
        domain.add(g.AddDebyeDispersion(poles=1, er_delta=[1], tau=[4e-11], material_ids=["soil"]))
        domain.add(g.Box(p1=(0, 0, 0), p2=(0.03, 0.05, 0.06), material_id="soil"))
    domain.add(g.HertzianDipole(p1=(0.026, 0.022, 0.022), polarisation="z", waveform_id="drive"))
    domain.add(g.Rx(p1=(0.032, 0.026, 0.022), outputs=["Ez"]))
    g.run(
        scenes=[scene], outputfile=path, gpu=gpu, metal=metal, hide_progress_bars=True,
        gpu_precision="single" if metal else "double", log_level=40,
    )
    with h5py.File(path.with_suffix(".h5")) as h:
        dg = h["dgtd"]
        fields = dg["final_fields"][:].reshape(-1, (order + 1) * (order + 2) * (order + 3) // 6, 6)
        trace = h["rxs/rx1/Ez"][:]
        assert np.linalg.norm(trace) > 0 and np.isfinite(fields).all()
        if orders is None:
            assert "hp" not in dg
        else:
            hp = dg["hp"]
            degrees = hp["orders"][:]
            if policy.selector == "cost":
                assert hp.attrs["strategy"] == "pilot"
                assert hp.attrs["predicted_work"] <= hp.attrs["work_budget"] * (1 + 1e-12)
                assert hp.attrs["predicted_error"] <= hp.attrs["legacy_error"]
            else:
                assert hp.attrs["strategy"] == "explicit"
            assert hp.attrs["order_ceiling"] == order
            assert hp.attrs["order_floor"] == (policy.minimum(order) if policy.orders is None else 1)
            assert hp.attrs["protected_elements"] == np.sum(hp["protected"])
            assert hp.attrs["full_dofs"] == fields.size
            assert hp.attrs["active_dofs"] == 6 * hp["node_offsets"][-1]
            assert hp.attrs["dof_ratio"] < 1
            if (gpu or metal) and precision == "native" and not wall:
                assert hp.attrs["storage"] == "compact"
                assert hp.attrs["maxwell_table_bytes"] > hp.attrs["transfer_bytes"]
                itemsize = 4 if metal else 8
                vectors = 3 if method == "rk4" else 6
                assert hp.attrs["volume_bytes"] == itemsize * vectors * hp.attrs["active_dofs"]
                assert hp.attrs["full_volume_bytes"] == itemsize * vectors * fields.size
                if method != "rk4":
                    assert hp.attrs["tier_bytes"] > 0
                    assert hp.attrs["register_bytes"] >= 0
                assert hp.attrs["history_storage"] == "compact"
                assert hp.attrs["history_bytes"] < hp.attrs["full_history_bytes"]
                assert hp.attrs["transfer_bytes"] > 0
            if wall:
                assert hp["protected"][:].any()
                np.testing.assert_array_equal(degrees[hp["protected"][:]], order)
            else:
                assert not hp["protected"][:].any()
            for p in np.unique(degrees):
                if p < order:
                    B, R = transfer(3, int(p), order)
                    values = fields[degrees == p]
                    defect = np.linalg.norm(values - B @ (R @ values))
                    assert defect < np.linalg.norm(fields) * (
                        2e-6 if metal or precision == "mixed" else 1e-12
                    )
            if orders is _split:
                np.testing.assert_array_equal(np.unique(degrees), [1, 2])
                if method == "lts-ab3":
                    assert np.max(dg["element_time_stride"][:]) > 1
        return dg.attrs["integration_dt"], fields, trace


def _split(xyz):
    return np.where(xyz[:, 0] < 0.03, 1, 2)


@pytest.mark.parametrize("method", ["rk4", "ab3", "lts-ab3"])
def test_all_p1_matches_native(tmp_path, method):
    dt, u, v = _run(tmp_path / "p1", method, 1, None)
    h, w, y = _run(tmp_path / "hp", method, 2, lambda xyz: np.ones(len(xyz), int))
    np.testing.assert_allclose(h, dt, rtol=1e-13, atol=0)
    B, _ = transfer(3, 1, 2)
    assert np.linalg.norm(w - B @ u) < 1e-11 * np.linalg.norm(w)
    assert np.linalg.norm(y - v) < 1e-11 * np.linalg.norm(v)


@pytest.mark.parametrize("method", ["rk4", "ab3", "lts-ab3"])
def test_mixed_precision_volume(tmp_path, method):
    _, u, v = _run(tmp_path / "full", method, 2, _split, debye=True)
    _, w, y = _run(tmp_path / "mixed", method, 2, _split, debye=True, precision="mixed")
    assert np.linalg.norm(w - u) < 5e-6 * np.linalg.norm(u)
    assert np.linalg.norm(y - v) < 5e-6 * np.linalg.norm(v)


@pytest.mark.gpu
@pytest.mark.parametrize("method", ["rk4", "ab3", "lts-ab3"])
@pytest.mark.parametrize("precision", ["native", "mixed"])
def test_hp_volume_cuda(tmp_path, gpu_device, method, precision):
    _, u, v = _run(tmp_path / "cpu", method, 2, _split, debye=True)
    _, w, y = _run(
        tmp_path / "cuda", method, 2, _split, debye=True, gpu=[gpu_device], precision=precision
    )
    tol = 1e-10 if precision == "native" else 5e-6
    assert np.linalg.norm(w - u) < tol * np.linalg.norm(u)
    assert np.linalg.norm(y - v) < tol * np.linalg.norm(v)


@pytest.mark.parametrize("planar", [False, True])
def test_order_preview(tmp_path, planar):
    scene = g.Scene()
    scene.add(g.TimeWindow(iterations=3))
    scene.add(g.OMPThreads(n=1))
    if planar:
        scene.add(g.DomainMode("TM"))
    domain = g.DGTDDomain((0, 0, 0), (0.06, 0.05, np.inf if planar else 0.06))
    scene.add(domain)
    domain.add(g.DGTDMesh("coarser", max_frequency=3e9, geometry_order=1))
    domain.add(OrderSolver(field_order=2, hp_refinement=_DegreePolicy(orders=_split)))
    g.run(scenes=[scene], outputfile=tmp_path / "preview", geometry_only=True, log_level=40)
    with h5py.File(tmp_path / "preview.dgtd.vtkhdf") as f:
        data = f["VTKHDF/CellData"]
        degrees = data["FieldOrder"][:]
        body = data["CellRole"][:] == 0
        np.testing.assert_array_equal(np.unique(degrees[body]), [1, 2])
        assert np.all(degrees[~body] == 0)
        assert not data["OrderProtected"][:].any()


@pytest.mark.gpu
@pytest.mark.parametrize("method", ["rk4", "lts-ab3"])
@pytest.mark.parametrize("wall", [False, True])
def test_cuda_direct_fp32_or_dynamic_wall(tmp_path, gpu_device, method, wall):
    # Exercise the FP32 tile without an ADE operating buffer, then force
    # expanded FP64 histories by inserting a dynamic impedance wall.
    precision = "native" if wall else "mixed"

    def orders(xyz):
        return np.where(xyz[:, 0] > 0.024, 1, 2)

    _, u, v = _run(tmp_path / "cpu", method, 2, orders, wall=wall)
    _, w, y = _run(
        tmp_path / "device", method, 2, orders, wall=wall, gpu=[gpu_device], precision=precision
    )
    with h5py.File(tmp_path / "device.h5") as h:
        if wall:
            assert "history_storage" not in h["dgtd/hp"].attrs
        else:
            assert h["dgtd"].attrs["mixed_operator_buffer"] == "none"
    tol = 1e-9 if wall else 5e-6
    assert np.linalg.norm(w - u) < tol * np.linalg.norm(u)
    assert np.linalg.norm(y - v) < tol * np.linalg.norm(v)


def test_graded_cube_error_and_step_budget():
    """Give P3 to the larger third of a graded mesh for a smooth TM110 mode."""
    from testing.dgtd.hp_refinement.volume.run import run

    small = run(2, "small", 1)
    large = run(2, "large", 1)
    check = run(2, "large", 2)
    assert large["active_dofs"] == small["active_dofs"]
    assert large["steps"] < small["steps"]
    assert large["field_error"] < 0.7 * small["field_error"]
    assert 0.98 < large["energy_ratio"] < 1.0
    assert check["field_error"] == pytest.approx(large["field_error"], rel=1e-5)


@pytest.mark.gpu
@pytest.mark.parametrize("method", ["rk4", "lts-ab3"])
def test_compact_p5_p6_standalone(tmp_path, method, gpu_device):
    def order_map(xyz):
        return np.where(xyz[:, 0] < 0.03, 5, 6)

    dt, u, v = _run(tmp_path / "cpu", method, 6, order_map, iterations=10)
    h, w, y = _run(tmp_path / "device", method, 6, order_map, gpu=[gpu_device], iterations=10)
    assert dt == h
    assert np.linalg.norm(w - u) < 2e-10 * np.linalg.norm(u)
    assert np.linalg.norm(y - v) < 2e-10 * np.linalg.norm(v)


@pytest.mark.skipif(not (find_spec("OCP") or find_spec("OCC")), reason="requires STEP extras")
def test_step_section_scan_keeps_hp_map(tmp_path):
    from tests.dgtd.fixtures.step_assembly import scene

    model = scene("TM", cache_dir=tmp_path / "cache")
    region = model.dgtd_domain
    region.solver = with_orders(
        region.solver,
        field_order=3,
        hp_refinement=True,
        mesh_refinement=True,
        time_integrator="lts-ab3",
    )
    region.add(g.Waveform(wave_type="sine", amp=1.0, freq=10e9, id="pulse"))
    region.add(g.HertzianDipole(p1=(0.021, 0.023, np.inf), polarisation="z", waveform_id="pulse"))
    region.add(g.Rx(p1=(0.021, 0.0232, np.inf), outputs=["Ez"]))
    model.add(g.SrcSteps(p1=(0, 0.0001, 0)))
    g.run(
        scenes=[model],
        outputfile=tmp_path / "scan",
        geometry_fixed=True,
        n=2,
        log_level=40,
        hide_progress_bars=True,
    )
    with h5py.File(tmp_path / "scan1.h5") as first, h5py.File(tmp_path / "scan2.h5") as second:
        a, b = first["dgtd"], second["dgtd"]
        assert a.attrs["mesh_sha256"] == b.attrs["mesh_sha256"]
        assert a.attrs["geometry_order"] == 2
        assert a["hp"].attrs["strategy"] == "pilot"
        np.testing.assert_array_equal(np.unique(a["hp/orders"][:]), [2, 3])
        np.testing.assert_array_equal(a["hp/orders"][:], b["hp/orders"][:])
        assert np.any(first["rxs/rx1/Ez"][:] != second["rxs/rx1/Ez"][:])


@pytest.mark.gpu
@pytest.mark.integration
@pytest.mark.parametrize("method,wall", [("rk4", False), ("lts-ab3", False), ("lts-ab3", True)])
def test_hp_volume_metal(tmp_path, metal_dgtd_device, method, wall):
    """Exercise compact dispersive loads and the expanded dynamic wall path."""
    options = dict(debye=True, wall=wall)
    dt, fields, trace = _run(tmp_path / "cpu", method, 2, _split, **options)
    h, actual, samples = _run(tmp_path / "metal", method, 2, _split, metal=True, **options)
    assert dt == h
    for expected, got in ((fields, actual), (trace, samples)):
        assert np.linalg.norm(got - expected) < 2e-5 * np.linalg.norm(expected)


@pytest.mark.gpu
@pytest.mark.integration
@pytest.mark.parametrize("method", ["rk4", "lts-ab3"])
def test_hp_mixed_direct_metal(tmp_path, metal_dgtd_device, method):
    """Use FP32 on both sides of a degree and time-tier change."""
    options = dict(precision="mixed")
    dt, fields, trace = _run(tmp_path / "cpu", method, 2, _split, **options)
    h, actual, samples = _run(tmp_path / "metal", method, 2, _split, metal=True, **options)
    assert dt == h
    with h5py.File(tmp_path / "metal.h5") as f:
        assert f["dgtd"].attrs["mixed_operator_buffer"] == "none"
    for expected, got in ((fields, actual), (trace, samples)):
        assert np.linalg.norm(got - expected) < 2e-6 * np.linalg.norm(expected)

"""Metal main and fine Yee port banks at unity and refining HSG interfaces."""

import h5py
import numpy as np
import pytest

import gprMax
from tests.subgrids.test_cuda_subgrid_parity import compare_fields, scene
from tests.subgrids.test_cuda_virtual_waveguide_solve import _compare, _read, _run, _scene

pytestmark = [pytest.mark.gpu, pytest.mark.integration]


@pytest.fixture(autouse=True)
def metal_device():
    metal = pytest.importorskip("Metal")
    if metal.MTLCreateSystemDefaultDevice() is None:
        pytest.skip("No Apple Metal device available")
    return metal


@pytest.mark.parametrize(
    "ratio,order,filtered",
    [(1, 1, False), (3, 1, True), (3, 2, True), (3, 3, False), (3, 4, False), (5, 5, True)],
)
def test_metal_two_way_hsg_transfer(tmp_path, ratio, order, filtered):
    """Exercise both directions with a source and receiver on each grid."""
    for backend in ("cpu", "metal"):
        model = scene(ratio, order, filtered)
        options = {"metal": True} if backend == "metal" else {}
        _run(model, tmp_path / backend, precision="single", **options)
    with h5py.File(tmp_path / "cpu.h5") as cpu, h5py.File(tmp_path / "metal.h5") as gpu:
        for key in ("rxs/rx1", "subgrids/fine/rxs/rx1"):
            assert max(np.max(abs(x[:])) for x in cpu[key].values()) > 0
            assert gpu[key]["Ex"].dtype == np.float32
            expected = {n: x[:] for n, x in cpu[key].items()}
            observed = {n: x[:] for n, x in gpu[key].items()}
            # Count fine steps explicitly. Allow accumulated float32 roundoff
            # in individual samples of longer traces while keeping the full
            # vector waveform error below 5e-5 at every refinement ratio.
            samples = len(expected["Ex"])
            limit = max(5e-5, 1.5 * samples * np.finfo(np.float32).eps)
            compare_fields(expected, observed, rtol=limit)
            for family in ("E", "H"):
                x, y = (
                    np.stack([data[family + axis] for axis in "xyz"])
                    for data in (expected, observed)
                )
                assert np.linalg.norm(x - y) <= 5e-5 * np.linalg.norm(x)


@pytest.mark.parametrize("placement", ["main", "fine"])
@pytest.mark.parametrize("ratio", [1, 3])
def test_metal_virtual_guides_match_cpu(tmp_path, placement, ratio):
    results = []
    for backend in ("cpu", "metal"):
        model, _, prefix = _scene(placement, ratio=ratio)
        options = {"metal": True} if backend == "metal" else {}
        _run(model, tmp_path / backend, precision="single", **options)
        results.append(_read(tmp_path / f"{backend}.h5", prefix))
    _compare(*results, rtol=5e-5, atol_scale=5e-5)


@pytest.mark.parametrize("placement,virtual", [("main", True), ("fine", True), ("fine", False)])
def test_metal_active_port_switch(tmp_path, placement, virtual):
    results = []
    for backend in ("cpu", "metal"):
        model, owner, prefix = _scene(placement, virtual=virtual)
        objects = owner.grid_objects if placement == "main" else owner.children_grid
        for obj in objects:
            if isinstance(obj, gprMax.EigenmodePort):
                obj.kwargs["mode_solver"] = backend
        drive = next(obj for obj in objects if isinstance(obj, gprMax.EigenmodeExcitation))
        study = gprMax.EigenmodeStudy(
            [gprMax.StudyCase(f"p{i}", [gprMax.ObjectState(drive, port=i, mode=1)]) for i in (1, 2)]
        )
        options = {"metal": True} if backend == "metal" else {}
        _run(model, tmp_path / backend, precision="single", study=study, **options)
        results.append(study.result)
    assert results[0].coefficient_valid_s.any()
    np.testing.assert_array_equal(results[1].coefficient_valid_s, results[0].coefficient_valid_s)
    np.testing.assert_allclose(results[1].s, results[0].s, rtol=5e-5, atol=5e-5)
    for i in (1, 2):
        _compare(
            _read(tmp_path / f"cpu{i}.h5", prefix),
            _read(tmp_path / f"metal{i}.h5", prefix),
            rtol=5e-5,
            atol_scale=5e-5,
        )


@pytest.mark.unit
@pytest.mark.parametrize("ratio,order,filtered", [(1, 1, False), (3, 1, False), (5, 5, True)])
def test_metal_hsg_interface_on_random_fields(metal_device, coupled_grids, ratio, order, filtered):
    """Check the device mappings separately from Yee time integration."""
    from types import SimpleNamespace

    from gprMax.subgrids.metal_hsg import _Interface, _Kernels
    from gprMax.updates.metal_updates import MetalCommandQueue

    dev = metal_device.MTLCreateSystemDefaultDevice()
    gpu = _Kernels(
        SimpleNamespace(
            dev=dev,
            metal=metal_device,
            cmdqueue=MetalCommandQueue(dev.newCommandQueue()),
            opts=metal_device.MTLCompileOptions.new(),
        )
    )
    model = coupled_grids(ratio=ratio, interpolation=order, filtered=filtered, filter=filtered)
    main, fine, cpu = model.main, model.sub, model.precursors
    rng = np.random.default_rng(137)
    fields = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")
    for grid in (main, fine):
        grid.ID[:] = rng.integers(0, 2, size=grid.ID.shape)
        for table in (grid.updatecoeffsE, grid.updatecoeffsH):
            table[:] = rng.uniform(0.05, 0.2, size=table.shape)
        for name in fields:
            values = getattr(grid, name)
            values[:] = rng.normal(size=values.shape)
            setattr(grid, name + "_dev", gpu.upload(values))
    interface = _Interface(gpu, main, fine)
    for kind, electric in (("electric", True), ("magnetic", False)):
        for solver in (cpu, interface):
            getattr(solver, "update_" + kind)()
            getattr(solver, "interpolate_" + kind + "_in_time")(1)
        getattr(fine, "update_" + ("magnetic" if electric else "electric") + "_is")(cpu)
        interface.correct_inner(not electric)
    for kind, electric in (("electric", True), ("magnetic", False)):
        getattr(fine, "update_" + kind + "_os")(main)
        interface.correct_outer(electric)
    gpu.queue.synchronise()
    for grid in (main, fine):
        for name in fields:
            expected = getattr(grid, name)
            data = getattr(grid, name + "_dev").contents().as_buffer(4 * expected.size)
            actual = np.frombuffer(data, np.float32).reshape(expected.shape)
            np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


def test_metal64_fine_matched_guide(tmp_path):
    """OpenMP HSG interpolation and software binary64 kernels share the same Yee fields."""
    results = []
    for backend in ("cpu", "metal"):
        model, _, prefix = _scene("fine", normal_axis=2, ratio=3)
        options = {"metal": True} if backend == "metal" else {}
        _run(model, tmp_path / backend, precision="double", **options)
        results.append(_read(tmp_path / f"{backend}.h5", prefix))
    assert results[1]["Ex"].dtype == np.float64
    _compare(*results)

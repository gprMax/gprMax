"""Power pairing, planar Yee ownership and through-patch pulse propagation."""

from importlib.util import find_spec
from math import inf
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from scipy.constants import c

import gprMax as g
from gprMax.dgtd import _RegionSpec
from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.coupling2d import YeeCoupling2D
from gprMax.dgtd.operator2d import DGOperator2D
from gprMax.dgtd.subgrid2d import DGTDRuntime2D, _coupled_rate
from gprMax.grid.fdtd_grid import FDTDGrid
from gprMax.materials import Material
from gprMax.mode2d import mode2d_geometry


def _patch(mode, axis, profile=None, origin=(0, 0, 0)):
    """Five triangles with an off-lattice cut on the lower side."""
    w = "xyz".index(axis)
    grid = FDTDGrid()
    shape = [12, 11, 1] if profile is None else [16, 15, 2]
    spacing = [0.5, 0.75] if profile is None else [0.5, 0.5]
    grid.size = np.roll(shape, w + 1)
    grid.dl = np.roll([*spacing, 2.0], w + 1)
    grid.dt = 0.3 if profile is None else spacing[0] / (np.sqrt(2) * c)
    grid.pmls["thickness"].update({key: 0 for key in grid.pmls["thickness"]})
    grid.Ex = np.zeros(grid.size + 1)
    grid.Hx = np.zeros_like(grid.Ex)
    grid.solid = np.zeros(grid.size, dtype=np.uint32)
    grid.ID = np.zeros((6, *grid.Ex.shape), dtype=np.uint32)
    grid.materials = [Material(0, "free_space")]
    grid.dgtd = _RegionSpec(
        None,
        order=3 if profile is None else 2,
        time_integrator="verlet",
        solid_cad={},
        interface_matching=profile or "auto",
        mode=mode2d_geometry(f"2D {mode}{axis}"),
    )
    points = np.array([[3, 3], [4.7, 3], [8, 3], [8, 7], [3, 7], [5, 5]])
    grid.domain_origin = np.asarray(origin)
    u, v = (w + 1) % 3, (w + 2) % 3
    points = (points + (2 if profile else 0)) * spacing + grid.domain_origin[[u, v]]
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 0]])
    tri = np.column_stack((edges, np.full(len(edges), 5)))
    mesh = SimpleNamespace(
        points=points,
        tri=tri,
        tri_nodes=tri,
        bary=np.eye(3),
        geometry_order=1,
        tri_group=np.full(len(tri), "free_space"),
        edge=edges,
        edge_group=np.full(len(edges), "yee"),
    )
    op = DGOperator2D(mesh, grid.dgtd, grid.materials, {}, 1.0, 1.0)
    return grid, op


@pytest.mark.parametrize("mode, axis", [("TM", "x"), ("TE", "y"), ("TM", "z")])
def test_world_translation_preserves_planar_exchange(mode, axis):
    def build(origin):
        grid, op = _patch(mode, axis, origin=origin)
        return YeeCoupling2D(op, grid)

    original = build((0, 0, 0))
    shifted = build((-3.25, 1.5, -5.75))
    for name in ("edge_ids", "h_ids", "lo", "hi"):
        np.testing.assert_array_equal(getattr(original, name), getattr(shifted, name))
    for name in ("sample_e", "sample_h"):
        indices, matrix = getattr(original, name)
        shifted_indices, shifted_matrix = getattr(shifted, name)
        np.testing.assert_array_equal(indices, shifted_indices)
        np.testing.assert_allclose(matrix.toarray(), shifted_matrix.toarray(), atol=2e-13)


@pytest.mark.parametrize("axis", list("xyz"))
@pytest.mark.parametrize("mode", ["TM", "TE"])
@pytest.mark.parametrize("profile", [None, "compact", "broadband"])
def test_nonmatching_trace_power_and_constant_fields(mode, axis, profile):
    grid, op = _patch(mode, axis, profile)
    link = YeeCoupling2D(op, grid)
    assert len(np.unique(link.edge_ids)) == len(link.edge_ids) == 18
    assert len(np.unique(link.h_ids)) == len(link.h_ids)
    assert link.profile == (profile or "none")
    if profile is None:
        assert np.count_nonzero(link.e_mass == 0.75 * 0.5 * 0.75) == (4 if op.tm else 0)
    else:
        for ids, storage, masses in (
            (link.edge_ids, link.storage.e, link.e_mass),
            (link.h_ids, link.storage.h, link.h_mass),
        ):
            np.testing.assert_allclose(masses, 0.25 * storage.mass[storage.indices(ids)])
    for ids in (link.edge_ids, link.h_ids, link.outer_e_ids, link.sample_e[0], link.sample_h[0]):
        xyz = np.unravel_index(ids, (3, *grid.Ex.shape))[1:]
        assert np.all(xyz[op.axes[-1]] == op.mode.live_index)

    # Includes the clipped Yee dual areas at the four corners and the
    # physical (non-diagonal) DG mass for both sides of an internal edge.
    rng = np.random.default_rng(183)
    rate = _coupled_rate(op, link)
    state = rng.normal(size=rate.shape[0])
    volume = state[: op.size].reshape(op.k, op.n, 3)
    edge = state[op.size : op.size + len(link.edge_ids)]
    magnetic = state[op.size + len(link.edge_ids) :]
    energy_gradient = np.r_[
        ((op.mass @ volume) / op.inverse_mass[:, None, :]).ravel(),
        link.e_mass * edge,
        link.h_mass * magnetic,
    ]
    assert abs(energy_gradient @ (rate @ state)) < 2e-12

    # Power pairing alone cannot catch an incorrect common sign. A uniform
    # field across the entire patch must give zero curl on every owned row.
    residual = rate @ np.ones(rate.shape[1])
    residual[-len(link.h_ids) :] += link.faraday_exterior @ np.ones(len(link.outer_e_ids))
    np.testing.assert_allclose(residual, 0, atol=2e-12)


@pytest.mark.parametrize("mode", ["TM", "TE"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("metal", marks=pytest.mark.gpu)])
def test_nested_verlet_is_reversible_across_missing_tiers(mode, device, request):
    grid, op = _patch(mode, "y")
    link = YeeCoupling2D(op, grid)
    if device == "metal":
        from gprMax.dgtd.metal import Metal

        backend = Metal.standalone(op, request.getfixturevalue("metal_dgtd_device"))
        tolerance = 2e-6
    else:
        backend = OpenMP(1)
        tolerance = 1e-13
    runtime = DGTDRuntime2D.__new__(DGTDRuntime2D)
    runtime.geometry = SimpleNamespace(op=op, link=link, strides=np.array([1, 1, 4, 4, 8]))
    runtime.sources, runtime.histories = (), []
    runtime.dt, runtime.tick = op.dt_limit / 8, 0
    n = op.size + len(link.edge_ids) + len(link.h_ids)
    initial = np.random.default_rng(91).normal(size=n)
    runtime.state, runtime.rhs = backend.buffer(initial.copy()), backend.zeros(n)
    runtime._bind_verlet(backend)
    magnetic = np.r_[
        np.tile([name.startswith("H") for name in op.components], op.n * op.k),
        np.zeros(len(link.edge_ids), bool),
        np.ones(len(link.h_ids), bool),
    ]
    for index in range(2):
        runtime._block(8)
        # On Metal this is a synchronized, writable view of the live shared buffer.
        state = np.asarray(runtime.state)
        if index == 0:
            assert np.linalg.norm(state - initial) > 0.01 * np.linalg.norm(initial)
        state[magnetic] *= -1
    assert runtime.tick == 16
    np.testing.assert_allclose(state, initial, atol=tolerance, rtol=tolerance)


def test_physical_axes_ownership_and_moving_source():
    grid, op = _patch("TE", "x")
    grid.pmls["thickness"]["x0"] = 20  # Invariant-axis clearance is immaterial.
    link = YeeCoupling2D(op, grid)
    assert link.can_reuse(grid)
    grid.magneticdipoles.append(SimpleNamespace(coord=np.array([1, 2, 4])))
    with pytest.raises(ValueError, match="Place Yee sources"):
        link.can_reuse(grid)
    grid.magneticdipoles.clear()
    grid.pmls["thickness"]["z0"] = 3
    with pytest.raises(ValueError, match="boundary or PML"):
        YeeCoupling2D(op, grid)
    grid.pmls["thickness"]["z0"] = 0
    grid.solid[0, 2, 4] = 4
    with pytest.raises(ValueError, match="homogeneous"):
        YeeCoupling2D(op, grid)


@pytest.mark.parametrize("mode", ["TM", "TE"])
def test_matching_tracks_clearance_and_source_on_reuse(mode):
    grid, op = _patch(mode, "z", "auto")
    grid.pmls["thickness"]["z0"] = 20
    link = YeeCoupling2D(op, grid)
    assert link.profile == "broadband" and link.can_reuse(grid)
    source = SimpleNamespace(coord=np.array([1, 7, op.mode.live_index]))
    grid.hertziandipoles.append(source)
    assert not link.can_reuse(grid)
    link = YeeCoupling2D(op, grid)
    assert link.profile == "compact" and not link.can_reuse(grid)
    source.coord[0] = 2
    assert YeeCoupling2D(op, grid).profile == "none"
    grid.hertziandipoles.clear()
    grid.pmls["thickness"]["x0"] = 2
    assert YeeCoupling2D(op, grid).profile == "compact"
    grid.pmls["thickness"]["x0"] = 3
    assert YeeCoupling2D(op, grid).profile == "none"
    grid.pmls["thickness"]["x0"] = 0
    grid.solid[1, 7, :] = 4
    assert YeeCoupling2D(op, grid).profile == "compact"
    grid.solid[2, 7, :] = 4
    assert YeeCoupling2D(op, grid).profile == "none"


@pytest.mark.parametrize("profile", ["compact", "broadband"])
def test_explicit_profile_never_silently_falls_back(profile):
    grid, op = _patch("TE", "x", profile)
    grid.pmls["thickness"]["y0"] = 3
    with pytest.raises(ValueError, match="exterior Yee cells required at y-min"):
        YeeCoupling2D(op, grid)
    grid.pmls["thickness"]["y0"] = 0
    grid.dt *= 0.99
    with pytest.raises(ValueError, match="full 2D Yee Courant step"):
        YeeCoupling2D(op, grid)


def _run(
    path,
    mode,
    axis,
    *,
    coupled=True,
    matched=False,
    debye=False,
    soil=False,
    method="lts-verlet",
    target=False,
    native=False,
    refine=False,
    gpu=None,
    metal=None,
    local=False,
    scan=False,
    monitors=(),
    profile="auto",
    frequency=1.5e9,
):
    def xyz(u, v, axial=inf):
        return tuple(np.roll([u, v, axial], "xyz".index(axis) + 1))

    s = g.Scene()
    s.add(g.DomainMode(mode=mode))
    upper = xyz(0.34, 0.28)
    s.add(g.Domain(p1=upper))
    s.add(g.Discretisation(p1=(0.005,) * 3))
    s.add(g.TimeWindow(time=2.5e-9))
    s.add(g.OMPThreads(n=2))
    s.add(g.PMLThickness(thickness=6))
    if debye:
        s.add(g.Material(id="soil", er=3, mr=1, se=0.005, sm=0.1))
        s.add(g.AddDebyeDispersion(poles=1, er_delta=[1], tau=[4e-11], material_ids=["soil"]))
    elif soil:
        s.add(g.Material(id="soil", er=4, mr=1, se=0.01, sm=0))
    if debye or soil:
        s.add(g.Box(p1=xyz(0, 0, 0), p2=upper, material_id="soil"))
    component = ("E" if mode == "TM" else "H") + axis
    if coupled:
        lo, hi = xyz(0.12, 0.10, 0), xyz(0.22, 0.18)
        patch = g.SubGridDGTD(p1=lo, p2=hi, id="target", interface_matching=profile)
        if debye or soil:
            patch.add(g.Box(p1=lo, p2=hi, material_id="soil"))
        if target:
            patch.add(
                g.Cylinder(p1=xyz(0.17, 0.14, 0), p2=xyz(0.17, 0.14), r=0.015, material_id="pec")
            )
        patch.add(g.DGTDMesh(max_frequency=2 * frequency, geometry_order=2, match_yee=matched))
        patch.add(
            g.DGTDSolver(
                field_order=2,
                time_integrator=method,
                mesh_refinement=refine,
                backend="metal" if metal else "auto",
            )
        )
        if native:
            patch.add(g.Rx(p1=xyz(0.18, 0.14), id="native", outputs=[component]))
        for monitor in monitors:
            patch.add(monitor)
        s.add(patch)
    s.add(
        g.Waveform(wave_type="ricker", amp=0.005 if mode == "TE" else 1, freq=frequency, id="pulse")
    )
    source = g.HertzianDipole if mode == "TM" else g.MagneticDipole
    if local:
        patch.add(source(p1=xyz(0.16, 0.14), polarisation=axis, waveform_id="pulse"))
    else:
        s.add(source(p1=xyz(0.08, 0.14), polarisation=axis, waveform_id="pulse"))
    s.add(g.Rx(p1=xyz(0.26, 0.14), id="through", outputs=[component]))
    s.add(g.Rx(p1=xyz(0.18, 0.14), id="inside", outputs=[component]))
    s.add(g.Rx(p1=xyz(0.095, 0.14), id="upstream", outputs=[component]))
    if scan:
        s.add(g.RxSteps(p1=xyz(0.005, 0, 0)))
    g.run(
        scenes=[s],
        outputfile=path,
        cpu_precision="double",
        gpu_precision="single" if metal else "double",
        gpu=gpu,
        metal=metal,
        hide_progress_bars=True,
        log_level=40,
        geometry_fixed=scan,
        n=2 if scan else 1,
    )
    if scan:
        path = path.with_name(path.name + "2")
    with h5py.File(path.with_suffix(".h5")) as out:
        if coupled:
            attrs = out["dgtd"].attrs
            assert attrs["backend"] == ("Metal" if metal else "CUDA" if gpu else "OpenMP")
            assert attrs["field_precision"] == ("single" if metal else "double")
            assert attrs["mode"] == f"2D {mode}{axis}"
            assert attrs["time_integrator"] == method
            selected = ("none" if debye else "broadband") if profile == "auto" else profile
            assert attrs["interface_matching_requested"] == profile
            assert attrs["interface_matching"] == selected
            assert attrs["interface_matching_reason"]
            assert ("yee_storage" in out["dgtd"]) == (selected != "none")
            if selected != "none":
                storage = out["dgtd/yee_storage"]
                assert storage["rows"].shape == (attrs["interface_matching_rows"], 4)
                assert (storage.attrs["trace_weight"] != 0) == (selected == "broadband")
            assert attrs["yee_electric_poles"] == int(debye)
            assert attrs["host_dt"] == pytest.approx(
                attrs["integration_dt"] * 2 * attrs["substeps_per_half_step"], abs=1e-22
            )
        return np.array([out[f"rxs/rx{i}/{component}"][:] for i in (1, 2, 3)])


requires_gmsh = pytest.mark.skipif(find_spec("gmsh") is None, reason="requires DGTD mesher")


@pytest.mark.integration
@requires_gmsh
@pytest.mark.parametrize(
    "mode,axis,matched,debye,method",
    [
        ("TM", "x", True, False, "verlet"),
        ("TE", "y", False, True, "lts-verlet"),
        ("TM", "z", False, False, "lts-verlet"),
        ("TE", "z", False, False, "verlet"),
    ],
)
def test_yee_pulse_crosses_dg_patch(tmp_path, mode, axis, matched, debye, method):
    reference = _run(tmp_path / "yee", mode, axis, coupled=False, debye=debye)
    actual = _run(tmp_path / "dg", mode, axis, matched=matched, debye=debye, method=method)
    # Check both the transmitted pulse and the staggered interior sample.
    error = np.linalg.norm(actual - reference, axis=1) / np.linalg.norm(reference, axis=1)
    assert error.max() < 0.10
    if not debye:
        # Forty cells per wavelength. The source is only eight cells from
        # the insert, so the near-field residual need not decrease monotonically.
        assert error[2] < 0.006


@pytest.mark.integration
@requires_gmsh
@pytest.mark.parametrize("mode", ["TM", "TE"])
@pytest.mark.parametrize("soil", [False, True])
def test_empty_insert_reduces_upstream_residual(tmp_path, mode, soil):
    """Compare at 20 host cells per wavelength in both media."""

    def trace(name):
        return _run(
            tmp_path / name,
            mode,
            "z",
            coupled=name != "yee",
            soil=soil,
            profile=name,
            frequency=1.5e9 if soil else 3e9,
        )[2]

    incident = trace("yee")
    geometric = np.linalg.norm(trace("none") - incident)
    assert geometric > 0
    for profile in ("compact", "broadband"):
        assert np.linalg.norm(trace(profile) - incident) < 0.9 * geometric


@pytest.mark.integration
@requires_gmsh
@pytest.mark.parametrize("profile", ["auto", "compact", "broadband"])
def test_local_steps_native_receiver_and_refinement(tmp_path, profile):
    host = _run(tmp_path / "pilot", "TM", "z", native=True, refine=True, scan=True, profile=profile)
    with h5py.File(tmp_path / "pilot1.h5") as first, h5py.File(tmp_path / "pilot2.h5") as out:
        dg = out["dgtd"]
        assert first["dgtd"].attrs["mesh_sha256"] == dg.attrs["mesh_sha256"]
        np.testing.assert_allclose(dg["rxs/rx1"].attrs["Position"], (0.185, 0.14, 0.0))
        assert dg["mesh_refinement/pass_1"].attrs["samples"] > 0
        stride = dg["element_time_stride"][:]
        assert np.isin(stride, [1, 2, 4, 8]).all()
        assert dg.attrs["substeps_per_half_step"] % stride.max() == 0
        np.testing.assert_allclose(dg["rxs/rx1/Ez"][:], host[1], rtol=1e-10, atol=1e-10)


@pytest.mark.integration
@requires_gmsh
def test_local_line_source_radiates_into_yee(tmp_path):
    actual = _run(tmp_path / "line", "TM", "z", native=True, local=True)
    assert np.max(abs(actual[0])) > 0
    with h5py.File(tmp_path / "line.h5") as out:
        assert out["dgtd/line_sources/src1"].attrs["component"] == "Ez"
        np.testing.assert_allclose(out["dgtd/rxs/rx1/Ez"][:], actual[1], atol=1e-10)


@pytest.mark.integration
@requires_gmsh
def test_pec_hole_has_no_interior_yee_field(tmp_path):
    actual = _run(tmp_path / "disk", "TE", "z", target=True)
    assert np.max(abs(actual[0])) > 0
    np.testing.assert_array_equal(actual[1], 0)


coupled_cases = pytest.mark.parametrize(
    "mode,method,debye,profile",
    [
        ("TM", "lts-verlet", False, "auto"),
        ("TE", "verlet", True, "auto"),
        ("TE", "verlet", False, "broadband"),
        ("TM", "verlet", False, "compact"),
        ("TE", "lts-verlet", False, "compact"),
    ],
)


@pytest.mark.integration
@pytest.mark.gpu
@requires_gmsh
@coupled_cases
def test_coupled_cpu_cuda_parity(tmp_path, gpu_device, mode, method, debye, profile):
    kwargs = dict(
        mode=mode, axis="z", method=method, debye=debye, profile=profile, soil=profile == "compact"
    )
    host = _run(tmp_path / "cpu", **kwargs)
    device = _run(tmp_path / "cuda", gpu=[gpu_device], **kwargs)
    np.testing.assert_allclose(device, host, rtol=1e-8, atol=1e-10 * np.max(abs(host)))


@pytest.mark.integration
@pytest.mark.gpu
@requires_gmsh
@pytest.mark.parametrize("mode,component", [("TM", "Ez"), ("TE", "Hz")])
def test_coupled_cuda_line_and_receiver(tmp_path, gpu_device, mode, component, monkeypatch):
    """Require sparse injection and resident receiver projection on a local-step mesh."""
    from gprMax.dgtd.monitors2d import LineSources

    kwargs = dict(mode=mode, axis="z", local=True, native=True)
    cpu = _run(tmp_path / "cpu", **kwargs)

    def host_load(*args):
        pytest.fail("CUDA line source used the full host forcing array")

    monkeypatch.setattr(LineSources, "add", host_load)
    gpu = _run(tmp_path / "gpu", gpu=[gpu_device], **kwargs)
    with h5py.File(tmp_path / "cpu.h5") as a, h5py.File(tmp_path / "gpu.h5") as b:
        path = "dgtd/rxs/rx1/" + component
        assert np.linalg.norm(a[path][:]) > 0
        np.testing.assert_allclose(
            b[path][:], a[path][:], rtol=1e-8, atol=1e-10 * abs(a[path][:]).max()
        )
    np.testing.assert_allclose(gpu, cpu, rtol=1e-8, atol=1e-10 * abs(cpu).max())


def _compare_metal(tmp_path, mode, axis, method, **kwargs):
    options = dict(mode=mode, axis=axis, method=method, **kwargs)
    host = _run(tmp_path / "cpu", **options)
    device = _run(tmp_path / "metal", metal=True, **options)
    assert device.dtype == np.float32
    with h5py.File(tmp_path / "cpu.h5") as cpu, h5py.File(tmp_path / "metal.h5") as gpu:
        assert cpu["dgtd"].attrs["mesh_sha256"] == gpu["dgtd"].attrs["mesh_sha256"]
        if method == "lts-verlet":
            strides = gpu["dgtd/element_time_stride"][:]
            np.testing.assert_array_equal(strides, cpu["dgtd/element_time_stride"][:])
            assert gpu["dgtd"].attrs["slow_triangles"] == np.count_nonzero(strides > 1)
        if kwargs.get("native"):
            component = ("E" if mode == "TM" else "H") + axis
            path = f"dgtd/rxs/rx1/{component}"
            host = np.vstack((host, cpu[path][:]))
            device = np.vstack((device, gpu[path][:]))
    # The through, interior and upstream signals have different scales.
    # A large direct pulse must not hide an error on the other side of the patch.
    norms = np.linalg.norm(host, axis=1)
    assert np.all(norms > 0)
    assert np.all(np.linalg.norm(device - host, axis=1) < 1e-5 * norms)


@pytest.mark.integration
@pytest.mark.gpu
@requires_gmsh
@coupled_cases
def test_coupled_cpu_metal_parity(tmp_path, metal_dgtd_device, mode, method, debye, profile):
    _compare_metal(
        tmp_path, mode, "z", method, debye=debye, profile=profile, soil=profile == "compact"
    )


@pytest.mark.integration
@pytest.mark.gpu
@requires_gmsh
@pytest.mark.parametrize(
    "mode,axis,options",
    [("TM", "x", dict(debye=True)), ("TE", "y", dict(local=True, profile="none"))],
)
def test_metal_rotated_native_receiver(tmp_path, metal_dgtd_device, mode, axis, options):
    """Measure both a host drive through Debye soil and a line radiating out of the patch."""
    _compare_metal(tmp_path, mode, axis, "lts-verlet", native=True, **options)


@pytest.mark.integration
@requires_gmsh
@pytest.mark.parametrize("mode", ("TM", "TE"))
@pytest.mark.parametrize("device", ("cpu", pytest.param("cuda", marks=pytest.mark.gpu)))
def test_centered_coupled_ntff(tmp_path, request, mode, device):
    monitors = [
        g.NTFFSurface(p1=(0.14, 0.12, inf), p2=(0.2, 0.16, inf), id="box"),
        g.NTFFFrequencyTransform("box", "band", [1.5e9]),
    ]
    gpu = [request.getfixturevalue("gpu_device")] if device == "cuda" else None
    _run(tmp_path / "coupled", mode, "z", local=True, monitors=monitors, gpu=gpu)
    with h5py.File(tmp_path / "coupled.h5") as out:
        xf = out["dgtd/ntff/box/frequency/band"]
        assert xf.attrs["trace"] == "centered"
        assert xf.attrs["sample_count"] == out.attrs["Iterations"]
        assert xf.attrs["sampling_interval"] == out.attrs["dt"]
        assert np.max(np.abs(xf["surface_dft/scalar"][:])) > 0


@pytest.mark.integration
@pytest.mark.gpu
@requires_gmsh
def test_metal_coupled_ntff(tmp_path, metal_dgtd_device):
    """Check complex spectra at the DG contour and after cylindrical projection."""
    for name, metal in (("cpu", None), ("metal", True)):
        monitors = [
            g.NTFFSurface(p1=(0.14, 0.12, inf), p2=(0.2, 0.16, inf), id="box"),
            g.NTFFFrequencyTransform("box", "band", [1.0e9, 1.5e9, 2.0e9], window="hann"),
            g.NTFFFarField(theta=90, phi=[0, 45, 90], transform_id="band", outputs=["Ez"]),
        ]
        _run(tmp_path / name, "TM", "z", metal=metal, local=True, monitors=monitors)
    with h5py.File(tmp_path / "cpu.h5") as cpu, h5py.File(tmp_path / "metal.h5") as gpu:
        for key in (
            "surface_dft/scalar",
            "surface_dft/normal_derivative",
            "far_field/ff1/fields/Ez",
        ):
            path = "dgtd/ntff/box/frequency/band/" + key
            expected, actual = cpu[path][:], gpu[path][:]
            norm = np.linalg.norm(expected, axis=1)
            assert np.all(norm > 0)
            assert np.all(np.linalg.norm(actual - expected, axis=1) < 1e-5 * norm)

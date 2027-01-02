"""Check the transverse shift-invert identity and the native GPU port solvers."""

import sys
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from tests.dgtd.gmsh_support import require_gmsh
from scipy import linalg
from scipy.constants import epsilon_0, mu_0

import gprMax as g
from gprMax.dgtd.cuda_port_modes import DIRECT_LIMIT, _TransverseOperator
from gprMax.dgtd.line_modes import LineApertureFEM
from gprMax.dgtd.mode_output import export_port_fields
from gprMax.mode2d import mode2d_geometry
from tests.dgtd.test_dgtd_vector_modes import _second_mode_guide, rectangle


def test_transverse_basis_full_residual():
    # The axial block is singular. Explicit elimination via Q^-1 would fail.
    a = np.array([[4, 0, 0], [1, 3, 0], [2, 0, 0]], complex)
    b = np.array([[2, 1, 2], [0, 1, 0], [0, 0, 0]], complex)
    shift = 2 + 0.01j
    lu = linalg.lu_factor(a - shift * b)
    op = _TransverseOperator(a, b[:2], lambda v: linalg.lu_solve(lu, v))
    matrix = np.column_stack([op.matvec(v) for v in np.eye(2)])
    roots, loads = linalg.eig(matrix)
    keep = abs(roots) > 1e-10
    values = shift + 1 / roots[keep]
    expected = linalg.eigvals(a, b)
    np.testing.assert_allclose(values, expected[np.isfinite(expected)])
    # At cutoff both terms in the relative residual vanish. Check the
    # absolute equation there, and the relative residual for nonzero roots.
    fields = op.fields(loads[:, keep])
    np.testing.assert_allclose(a @ fields, (b @ fields) * values, atol=1e-13)
    nonzero = abs(values) > 1e-10
    assert np.max(op.residual(fields[:, nonzero], values[nonzero])) < 1e-12
    assert np.linalg.norm(fields[-1]) > 0


def test_port_solver_selection():
    with pytest.raises(ValueError, match="mode_solver"):
        g.EigenmodePort(mode_solver="invalid")
    fem = LineApertureFEM([[0.0, 0.1]], (epsilon_0, mu_0), mode2d_geometry("2D TEz"), 2)
    with pytest.raises(ValueError, match="mode_solver"):
        fem.solve(1e9, 1, mode_solver="invalid")


@pytest.mark.parametrize("impedance", [0.02 + 0.02j, 1 - 100j, 7 - 10j, 1 + 2000j])
@pytest.mark.parametrize("solver", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu), pytest.param("metal", marks=pytest.mark.gpu)])
def test_vector_reactive_rim_mode_order(solver, impedance, monkeypatch, request):
    """A capacitive or inductive rim can move modes far beyond the bulk shift."""
    from gprMax.dgtd import cuda_port_modes

    if solver == "cuda":
        request.getfixturevalue("aperture_context")
    elif solver == "metal":
        request.getfixturevalue("metal_dgtd_device")
    fem = rectangle(6, 4, resistance=impedance)
    assert np.searchsorted(fem.free, fem.ne) > DIRECT_LIMIT

    # Capture the assembled pencil before applying any shift. Solving this
    # small dense reference directly also covers the unshifted axial poles.
    def dense(lhs, rhs, *args):
        return linalg.eig(lhs.toarray(), rhs.toarray())

    with monkeypatch.context() as patch:
        patch.setattr(cuda_port_modes, "solve_port_modes", dense)
        reference = fem.solve(10e9, 4, mode_solver="cuda")
    actual = fem.solve(10e9, 4, mode_solver=solver)
    np.testing.assert_allclose(actual.beta, reference.beta, rtol=1e-7)
    assert np.max(actual.residual) < 1e-7


@pytest.mark.parametrize(
    "size,epsilon",
    [(4, (12 - 16j, 2.25, 2.25)), (5, (11 - 50j, 10, 10)), (6, (12 - 16j, 2.25, 2.25))],
)
@pytest.mark.parametrize("solver", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu), pytest.param("metal", marks=pytest.mark.gpu)])
def test_anisotropic_loss_mode_order(solver, size, epsilon, monkeypatch, request):
    """The first and third branches can be farther from a real shift than nine other roots."""
    import gprMax.dgtd.vector_modes as vector_modes

    if solver == "cuda":
        request.getfixturevalue("aperture_context")
    elif solver == "metal":
        request.getfixturevalue("metal_dgtd_device")

    def tensors(frequency):
        eps = np.tile(epsilon, (len(fem.tri), 1))
        return epsilon_0 * eps, mu_0 * np.ones_like(eps)

    fem = rectangle(size, size - 1, tensors=tensors)

    # Force a complete generalized solve as an independent reference even
    # above the default dense threshold.
    def dense(operator, **kwargs):
        matrix = operator @ np.eye(operator.shape[0])
        return linalg.eig(matrix)

    with monkeypatch.context() as patch:
        patch.setattr(vector_modes, "eigs", dense)
        expected = fem.solve(10e9, 5)
    actual = fem.solve(10e9, 5, mode_solver=solver)
    np.testing.assert_allclose(actual.beta, expected.beta, rtol=1e-7)
    assert np.max(actual.residual) < 1e-8


@pytest.fixture
def aperture_context(gpu_device, monkeypatch):
    """Run isolated solves inside a caller-owned, non-primary CUDA context."""
    import pycuda.driver as driver

    import gprMax.config as config

    # Keep the native solve independent of a previous model's device selection
    # and exercise it even on machines that have the old adapter installed.
    monkeypatch.setattr(config, "sim_config", None, raising=False)
    for package in ("cupy", "fem"):
        monkeypatch.setitem(sys.modules, package, None)
    previous = driver.Context.get_current()
    context = driver.Device(gpu_device).make_context()
    try:
        yield context
        assert driver.Context.get_current() == context
    finally:
        context.pop()
        context.detach()
    assert driver.Context.get_current() == previous


@pytest.mark.gpu
def test_cuda_modules_reused_only_within_port_bank(monkeypatch, aperture_context):
    from pycuda import compiler

    from gprMax.dgtd.cuda_port_basis import _KERNELS
    from gprMax.dgtd.cuda_port_modes import _runtime_context, port_context
    from gprMax.dgtd.cuda_port_sparse import _GATHER

    compiled = []
    compile_module = compiler.SourceModule

    def record(source, *args, **kwargs):
        # PyCUDA may also compile its own elementwise fill kernel here.
        if source in (_GATHER, _KERNELS):
            compiled.append(source)
        return compile_module(source, *args, **kwargs)

    monkeypatch.setattr(compiler, "SourceModule", record)
    fem = rectangle(3, 2, lossy=True)
    ports = [g.EigenmodePort(mode_solver="cpu"), g.EigenmodePort(mode_solver="cuda")]
    with port_context(ports):
        fem.solve(10e9, 2, mode_solver="cuda")
        with _runtime_context():
            fem.solve(11e9, 2, mode_solver="cuda")
        assert compiled == [_GATHER, _KERNELS]
    with port_context(ports):
        fem.solve(10e9, 2, mode_solver="cuda")
    assert compiled == [_GATHER, _KERNELS] * 2


@pytest.mark.gpu
def test_cuda_context_restored_after_failure(gpu_device, aperture_context):
    import pycuda.driver as driver

    from gprMax.dgtd.cuda_port_modes import _runtime_context

    inner = driver.Device(gpu_device).make_context()
    try:
        with pytest.raises(RuntimeError, match="probe"):
            with _runtime_context():
                assert driver.Context.get_current() == inner
                raise RuntimeError("probe")
        assert driver.Context.get_current() == inner
    finally:
        inner.pop()
        inner.detach()
    assert driver.Context.get_current() == aperture_context


@pytest.mark.gpu
def test_configured_cuda_context_released_after_failure(gpu_device, monkeypatch):
    import pycuda.driver as driver

    import gprMax.config as config
    from gprMax.dgtd.cuda_port_modes import _runtime_context

    model = SimpleNamespace(device={"deviceID": gpu_device})
    simulation = SimpleNamespace(general={"solver": "cuda"})
    monkeypatch.setattr(config, "sim_config", simulation, raising=False)
    monkeypatch.setattr(config, "get_model_config", lambda: model)
    previous = driver.Context.get_current()
    with pytest.raises(RuntimeError, match="probe"):
        with _runtime_context():
            assert driver.Context.get_device() == driver.Device(gpu_device)
            raise RuntimeError("probe")
    assert driver.Context.get_current() == previous


@pytest.fixture(params=["cuda", "metal"])
def backend(request):
    request.getfixturevalue("aperture_context" if request.param == "cuda" else "metal_dgtd_device")
    return request.param


@pytest.mark.gpu
@pytest.mark.parametrize("options", [{"lossy": True}, {"resistance": 0.025}, {"square": True}])
def test_mixed_port_modes(options, backend):
    fem = rectangle(8, 8 if "square" in options else 4, order=2, **options)
    assert np.searchsorted(fem.free, fem.ne) > DIRECT_LIMIT
    reference = fem.solve(10e9, 4)
    device = fem.solve(10e9, 4, mode_solver=backend)
    assert np.max(device.residual) < 1e-8
    np.testing.assert_allclose(device.beta, reference.beta, rtol=1e-7)

    # Compare the span, allowing arbitrary complex phase and degenerate basis changes.
    def basis(frame):
        fields = np.column_stack([v.reshape(4, -1) for v in (frame.electric, frame.longitudinal_e)])
        return linalg.orth(fields.T)

    singular = linalg.svdvals(basis(device).conj().T @ basis(reference))
    np.testing.assert_allclose(singular, np.ones(4), atol=1e-7)


@pytest.mark.gpu
def test_direct_solve_all_transverse_roots(backend):
    fem = rectangle(1, 1)
    assert np.searchsorted(fem.free, fem.ne) <= DIRECT_LIMIT
    reference = fem.solve(10e9, 4)
    result = fem.solve(10e9, 4, mode_solver=backend)
    np.testing.assert_allclose(result.beta, reference.beta, rtol=1e-7)
    assert max(result.residual) < 1e-8


@pytest.mark.gpu
@pytest.mark.parametrize("family", ["TE", "TM"])
@pytest.mark.parametrize("cells", [12, 42])
def test_gpu_line_modes(family, cells, backend):
    from gprMax.impedance_surfaces import SurfaceImpedanceModel

    x = np.linspace(0, 0.2, cells + 1)
    edges = np.column_stack((x[:-1], x[1:]))
    mode = mode2d_geometry(f"2D {family}z")
    for lossy in (False, True):
        media = (epsilon_0, mu_0)
        walls = ("pec", "pec")
        if lossy:
            wall = SurfaceImpedanceModel(
                "rim", A=[[-4e9]], B=[1], C=[4e10], D=40, fit_fmin_hz=0.5e9, fit_fmax_hz=2e9
            )
            walls = (wall, wall)
            media = (epsilon_0 * (2 - 0.2j), mu_0)
        fem = LineApertureFEM(edges, media, mode, 3, walls=walls)
        cpu = fem.solve(1e9, 4)
        device = fem.solve(1e9, 4, mode_solver=backend)
        np.testing.assert_allclose(device.beta, cpu.beta, rtol=1e-8)
        np.testing.assert_allclose(device.electric, cpu.electric, rtol=1e-7, atol=1e-8)
        np.testing.assert_allclose(device.magnetic, cpu.magnetic, rtol=1e-7, atol=1e-8)
        np.testing.assert_array_equal(device.power_valid, cpu.power_valid)
        np.testing.assert_array_equal(device.mirror_parity, cpu.mirror_parity)
        assert max(device.residual) < 1e-8


@pytest.mark.gpu
def test_gpu_line_keeps_lossy_surface_branch(backend):
    from gprMax.impedance_surfaces import SurfaceImpedanceModel

    # The first root is a capacitive-rim mode. Searching only near the bulk
    # wavenumber returns three well-converged but incorrectly numbered modes.
    wall = SurfaceImpedanceModel("rim", A=[[-1e7]], B=[1], C=[6e10], D=7)
    x = np.linspace(0, 0.2, 81)
    fem = LineApertureFEM(
        np.column_stack((x[:-1], x[1:])), (epsilon_0, mu_0), mode2d_geometry("2D TMz"), 3,
        walls=(wall, "pec"),
    )
    cpu = fem.solve(1e9, 3)
    assert cpu.beta[0].real > 500
    device = fem.solve(1e9, 3, mode_solver=backend)
    np.testing.assert_allclose(device.beta, cpu.beta, rtol=1e-8)


@pytest.mark.gpu
def test_gpu_line_port_verification(tmp_path, monkeypatch, backend):
    require_gmsh()
    solves = []
    solve = LineApertureFEM.solve

    def record(self, *args, **kwargs):
        solves.append((self.ndof, kwargs.get("mode_solver")))
        return solve(self, *args, **kwargs)

    monkeypatch.setattr(LineApertureFEM, "solve", record)
    scene = g.Scene()
    scene.add(g.OMPThreads(n=1))
    scene.add(g.DomainMode(mode="TE"))
    scene.add(g.TimeWindow(iterations=2))
    guide = g.DGTDDomain(p1=(0, 0, 0), p2=(np.inf, 0.24, 0.08))
    scene.add(guide)
    guide.add(g.DGTDMesh(max_frequency=1e9, geometry_order=3))
    guide.add(g.DGTDSolver(field_order=2))
    guide.add(g.EigenmodeBand(id="band", fmin=0.8e9, fmax=1e9, points=2))
    guide.add(g.EigenmodePort(
        port=1, p1=(np.inf, 0.1, 0), p2=(np.inf, 0.1, 0.08), direction="+",
        modes=1, mode_solver=backend, verification="full", anchors=(0.9e9,),
    ))
    guide.add(g.EigenmodeFieldOutput(filename="guide_modes"))
    g.run(scenes=[scene], geometry_only=True, outputfile=tmp_path / "run", log_level=40)
    assert {backend for _, backend in solves} == {backend}
    assert len({size for size, _ in solves}) == 2
    assert len(solves) >= 5
    with h5py.File(tmp_path / "guide_modes.modes.h5") as output:
        port = output["ports/1"]
        assert port.attrs["CrossSectionModeSolver"] == backend
        assert port["verification/passed"][:].all()
        np.testing.assert_array_equal(port["power_wave_valid"][:], True)


@pytest.mark.gpu
def test_gpu_vector_port_fields(tmp_path, backend):
    op, objects, *_ = _second_mode_guide(False)
    band = g.EigenmodeBand(id="test", fmin=14.5e9, fmax=14.55e9, points=2)
    port = g.EigenmodePort(**objects[0].kwargs, mode_solver=backend, verification="full")
    export_port_fields(
        [band, port, g.EigenmodeFieldOutput("basis", (1,))],
        op,
        1 / (16 * 15e9),
        tmp_path / "run.h5",
    )
    with h5py.File(tmp_path / "basis.modes.h5") as h:
        group = h["ports/1"]
        assert group.attrs["CrossSectionModeSolver"] == backend
        assert group["verification/passed"][:].all()
        transverse = group.attrs["CrossSectionTransverseUnknowns"]
        algorithm = (
            "transverse-direct" if transverse <= DIRECT_LIMIT else "transverse-refined-arnoldi"
        )
        assert group.attrs["CrossSectionModeAlgorithm"] == algorithm
        assert group.attrs["CrossSectionUnknowns"] > transverse
        assert np.all(np.isfinite(group["beta_rad_per_m"][:]))


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.slow
def test_cuda_mode_and_time_domain_contexts(tmp_path, gpu_device):
    """Compare CPU and native CUDA mode solves across fresh time-stepping contexts."""
    import pycuda.driver as driver

    from tests.dgtd.test_probes_and_studies import _coupled_guide

    previous = driver.Context.get_current()
    options = dict(method="lts-verlet", geometry_only=False, order=2, gpu=gpu_device)
    expected = _coupled_guide(tmp_path, **options)
    assert driver.Context.get_current() == previous
    for _ in range(2):
        actual = _coupled_guide(tmp_path, mode_solver="cuda", **options)
        assert driver.Context.get_current() == previous
        for result, control in zip(actual, expected):
            np.testing.assert_allclose(result, control, rtol=1e-7, atol=1e-9 * np.max(abs(control)))

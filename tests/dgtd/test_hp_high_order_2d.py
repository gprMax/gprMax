"""High-degree planar fields with independent line-aperture FEM order."""

import h5py
import numpy as np
import pytest
from scipy.linalg import block_diag

import gprMax as g
from gprMax.dgtd.geometry import quadrature
from gprMax.dgtd.operator2d import ReferenceTri
from gprMax.dgtd.ports2d import _line_fem, _profiles, _reciprocal_rows
from gprMax.dgtd.traces2d import LineTrace
from gprMax.dgtd.user_objects import _DegreePolicy
from gprMax.dgtd.vector_modes import port_order
from testing.dgtd.hp_refinement.controls import OrderSolver
from testing.dgtd.hp_refinement.planar.run import build, cavity

from .test_hp_planar import _system
from .test_standalone2d import _pair, requires_gmsh


@pytest.mark.parametrize("p", [5, 6])
def test_planar_high_order_mass_and_physical_derivatives(p):
    op = _pair("TM", "rk4", p)
    bary, w = quadrature(2, 2 * p + 2)
    basis = op.ref.basis(bary)
    ref = basis.T @ (w[:, None] * basis)
    np.testing.assert_allclose(op.mass, np.stack([ref, ref]), atol=2e-14)
    x, y = op.uv.transpose(2, 0, 1)
    dx, dy = op._volume()
    values = (x ** (p - 1) * y)[..., None]
    np.testing.assert_allclose((dx @ values)[..., 0], (p - 1) * x ** (p - 2) * y, atol=1e-12)
    np.testing.assert_allclose((dy @ values)[..., 0], x ** (p - 1), atol=1e-12)


@pytest.mark.parametrize("family", ["TM", "TE"])
def test_planar_hp_sixth_order_flux(family):
    op = _pair(family, "rk4", 6)
    for degrees in ([1, 6], [5, 6]):
        system = _system(op, degrees)
        lift = system.space.prolong.toarray()
        mass = lift.T @ np.kron(block_diag(*op.mass), np.eye(3)) @ lift
        work = mass @ system.matrix
        power = np.linalg.eigvalsh(work + work.T)
        assert power[-1] < 2e-12 and power[0] < -1e-3
    reduced = _system(op, [5, 5])
    native = _pair(family, "rk4", 5)
    np.testing.assert_allclose(reduced.matrix.toarray(), native.curl.toarray(), atol=1e-10)
    np.testing.assert_allclose(op.dt_limits, native.dt_limits)


def test_line_aperture_order_limit(monkeypatch):
    from types import SimpleNamespace

    import gprMax.config as config

    monkeypatch.setattr(
        config, "sim_config", SimpleNamespace(em_consts=config.SimulationConfig.em_consts)
    )
    with pytest.raises(ValueError, match="triangular order"):
        ReferenceTri(7)
    for p in (5, 6):
        op = build(np.linspace(0, 1, 3), np.linspace(0, 1, 5), "TM", (p, p), "rk4").op
        trace = LineTrace(op, np.array([0.5, 0]), np.array([0.5, 1]), 1)
        assert port_order("auto", p) == 2
        for order in ("match", 5):
            with pytest.raises(ValueError, match="element_order.*1 to 4"):
                _line_fem(trace, {"element_order": order})
        # A P4 line FEM mode sampled on a P5/P6 trace must recover unit
        # voltage and current under the reciprocal port projection.
        fem = _line_fem(trace, {"element_order": 4})
        frame = fem.solve(1.0, 1)
        np.testing.assert_allclose(frame.beta, np.pi * np.sqrt(3), rtol=1e-7)
        owners, weights = fem.interpolation(trace.uv[..., trace.transverse])
        fields = _profiles(
            trace,
            *((v[0][owners] * weights).sum(-1) for v in (frame.electric, frame.magnetic)),
        )
        bary, _ = quadrature(1, 2 * p + 4 * trace.q + 5)
        rows = _reciprocal_rows(trace, frame, fem.ref.basis(bary), fem.mass, [0])
        np.testing.assert_allclose(np.einsum("mveqc,eqc->mv", rows, fields), 1, atol=1e-12)


def test_smooth_cavity_high_degree_on_large_cells():
    results = {}
    for row in cavity(2, "TM", "rk4", 1, high_order=True):
        results.setdefault((row["left"], row["right"]), row)
    fourth, fifth, sixth = (results[p, p]["quarter_l2"] for p in (4, 5, 6))
    assert sixth < fifth / 3 < fourth / 9
    larger, smaller = results[4, 6], results[6, 4]
    assert larger["dofs"] == smaller["dofs"]
    assert larger["steps"] < smaller["steps"]
    assert larger["quarter_l2"] < smaller["quarter_l2"] / 3
    assert 0.999 < larger["energy_ratio"] < 1.000001


def _run(path, family, method, order, mixed, gpu=None, metal=None):
    scene = g.Scene()
    scene.add(g.DomainMode(mode=family))
    scene.add(g.OMPThreads(n=1))
    scene.add(g.TimeWindow(iterations=36))
    region = g.DGTDDomain((0, 0, 0), (0.03, 0.02, np.inf))
    scene.add(region)
    region.add(g.DGTDMesh("coarser", max_frequency=2e9, max_size=0.007, geometry_order=2))
    policy = None
    if mixed:
        policy = _DegreePolicy(orders=lambda xyz: np.where(xyz[:, 0] > 0.015, 6, 3))
    region.add(OrderSolver(field_order=order, time_integrator=method, hp_refinement=policy))
    region.add(g.PMLThickness(thickness_m=(0.002, 0, 0, 0, 0, 0)))
    region.add(g.Waveform(wave_type="sine", amp=1, freq=2e9, id="drive"))
    kind = g.HertzianDipole if family == "TM" else g.MagneticDipole
    region.add(kind((0.012, 0.011, np.inf), "z", "drive"))
    region.add(g.Rx((0.014, 0.011, np.inf)))
    g.run(
        scenes=[scene], outputfile=path, gpu=gpu, metal=metal, log_level=40,
        gpu_precision="single" if metal else "double", hide_progress_bars=True,
    )
    with h5py.File(path.with_suffix(".h5")) as h:
        field = h["dgtd/final_fields"][:]
        assert field.shape[1:] == ((order + 1) * (order + 2) // 2, 3)
        if mixed:
            hp = h["dgtd/hp"]
            np.testing.assert_array_equal(np.unique(hp["orders"][:]), [3, 6])
            assert hp.attrs["storage"] == "compact"
            assert hp.attrs["active_dofs"] < hp.attrs["full_dofs"]
        return field, h["rxs/rx1/" + ("Ez" if family == "TM" else "Hz")][:]


@requires_gmsh
@pytest.mark.gpu
@pytest.mark.parametrize(
    "family,method,order,mixed",
    [("TM", "rk4", 5, False), ("TE", "lts-ab3", 6, True), ("TM", "ab3", 6, True)],
)
def test_high_order_planar_cuda(tmp_path, gpu_device, family, method, order, mixed):
    reference = _run(tmp_path / "cpu", family, method, order, mixed)
    actual = _run(tmp_path / "gpu", family, method, order, mixed, gpu=[gpu_device])
    for expected, got in zip(reference, actual):
        assert np.linalg.norm(expected) > 0
        assert np.linalg.norm(expected - got) < 2e-10 * np.linalg.norm(expected)

@requires_gmsh
@pytest.mark.gpu
@pytest.mark.integration
@pytest.mark.parametrize(
    "family,method,order,mixed",
    [("TM", "rk4", 5, False), ("TE", "lts-ab3", 6, True), ("TM", "ab3", 6, True)],
)
def test_high_order_planar_metal(tmp_path, metal_dgtd_device, family, method, order, mixed):
    reference = _run(tmp_path / "cpu", family, method, order, mixed)
    actual = _run(tmp_path / "metal", family, method, order, mixed, metal=True)
    for expected, got in zip(reference, actual):
        assert np.linalg.norm(expected) > 0
        assert np.linalg.norm(expected - got) < 2e-5 * np.linalg.norm(expected)

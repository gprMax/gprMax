"""Bulk polarization constitutive response and end-to-end diagonal media."""

from importlib.util import find_spec
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.bulk import BulkMedia, pole_matrices
from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.rk4 import RK_A, RK_B
from gprMax.materials import DispersiveMaterial


def test_modal_material_identity_and_polynomial_resolution():
    from gprMax.materials import Material
    from gprMax.dgtd.reference import ReferenceTet

    air, slow = Material(0, "air"), Material(1, "slow")
    slow.er = 16
    x, y, alias = (Material(i, name) for i, name in enumerate(("x", "y", "alias"), 2))
    x.directional_materials = alias.directional_materials = (slow, air, air)
    y.directional_materials = (air, slow, air)
    poles = [DispersiveMaterial(i, "debye" + str(i)) for i in (5, 6)]
    for i, m in enumerate(poles):
        m.type, m.poles, m.deltaer, m.tau = "debye", 1, [1], [1 + i]
    media = [x, y, alias, *poles]
    def make(records):
        return BulkMedia(dict(tet_names=[m.ID for m in records], tet_group=np.arange(len(records))),
                         SimpleNamespace(materials={}), records, 1, 1)

    bulk = make(media)
    np.testing.assert_array_equal(bulk.medium[0], bulk.medium[1])
    assert bulk.law_ids[0] == bulk.law_ids[2] != bulk.law_ids[1]
    np.testing.assert_array_equal(bulk.medium[3], bulk.medium[4])
    assert bulk.law_ids[3] != bulk.law_ids[4]
    xyz = np.concatenate((np.zeros((1, 3)), np.eye(3)))[None]
    for order in (1, 2, 4):
        op = SimpleNamespace(xyz=xyz, ref=ReferenceTet(order))
        np.testing.assert_allclose(make([x]).wavelength_resolution(op, [0, 1]),
                                   [np.inf, order / (4 * np.sqrt(2))])


def test_modal_backing_rejects_buried_axial_material_jump():
    from gprMax.dgtd.vector_port import validate_uniform_backing
    # Four tetrahedra in a chain. The first face is the reference plane.
    op = SimpleNamespace(bulk=SimpleNamespace(law_ids=np.array([0, 0, 1, 0])), n=1,
                         plus=np.array([[[1], [-1]], [[0], [2]], [[1], [3]], [[2], [-1]]]),
                         faces=np.zeros((4, 2, 4)))
    def check():
        validate_uniform_backing(op, [0], [0], np.arange(1, 4), 2)
    check()  # longitudinal interface with a transverse normal
    op.faces[1, 1, 2] = 1
    with pytest.raises(ValueError, match="axially uniform"):
        check()
    op.bulk.law_ids[0] = 1
    with pytest.raises(ValueError, match="reference plane"):
        check()


@pytest.mark.parametrize("law", ["debye", "lorentz", "drude"])
def test_polarization_transfer_matches_continuum(law):
    m = DispersiveMaterial(1, "dielectric")
    m.er, m.type, m.poles = 2.1, law, 2
    m.tau = [1.2e-10, 3e-11] if law == "debye" else [1.5e9, 3e9]
    m.deltaer, m.alpha = [0.9, 0.2], [1.1e8, 4.3e8]
    frequency = np.array([3e8, 1.5e9, 3e9, 4e9])
    result = np.ones(len(frequency), dtype=complex)
    for c in pole_matrices(m):
        matrix = np.array([[c[1], c[2]], [c[4], c[5]]])
        for i, f in enumerate(frequency):
            result[i] += np.linalg.solve(2j * np.pi * f * np.eye(2) - matrix, c[[0, 3]])[0]
    np.testing.assert_allclose(m.er * result, m.calculate_er(frequency), rtol=1e-12)


@pytest.mark.parametrize("method", ["rk4", "ab3"])
def test_debye_relaxation_at_constant_displacement(method):
    # At zero curl the displacement remains fixed. An initially unpolarized
    # Debye dielectric then has an exact, nontrivial electric field transient.
    m = DispersiveMaterial(1, "debye")
    m.type, m.poles, m.er, m.deltaer, m.tau = "debye", 1, 2, [3], [0.7]
    bulk = BulkMedia(dict(tet_names=["debye"], tet_group=[0]), SimpleNamespace(materials={}), [m], 1, 1)
    cpu = OpenMP(1)
    e, rhs, res = (cpu.zeros(6) for _ in range(3))
    e[:3] = 1
    dt = 0.001
    plan = SimpleNamespace(strides=np.ones(1), dt=dt)
    bound = bulk.bind(cpu, SimpleNamespace(n=1), e, rhs, plan)
    integrator = cpu.integrator(e, res, rhs)
    stepper = SimpleNamespace(save_history={1: lambda: None}, mean=cpu.zeros(6), groups={1: (None, [])})
    bound.bind_ab(cpu, stepper, plan, rhs)
    old = e.copy()
    older = e.copy()
    for i in range(200):
        if method == "rk4" or i < 2:
            older[:], old[:] = old.copy(), e
            stepper.save_history[1]()
            for a, b in zip(RK_A, RK_B):
                rhs.fill(0)
                bound.stage(a, b, dt)
                integrator(a, b, dt)
        else:
            stepper.mean[:] = (23 * e - 16 * old + 5 * older) / 12
            older[:], old[:] = old.copy(), e
            rhs.fill(0)
            for action in stepper.groups[1][1]:
                action()
            e += dt * rhs
    exact = (m.er + m.deltaer[0] * np.exp(-(1 + m.deltaer[0] / m.er) * 200 * dt / m.tau[0])) / (m.er + m.deltaer[0])
    np.testing.assert_allclose(e[:3], exact, rtol=2e-8)


def run_block(path, method, gpu):
    dims = (0.01,) * 3
    region = g.DGTDDomain((0,) * 3, dims)
    for i in range(3):
        region.add(g.Material(id=f"axis{i}", er=2 + i, se=0.003 * i, mr=1 + 0.1 * i, sm=0))
    region.add(g.AddDebyeDispersion(poles=1, er_delta=[2], tau=[4e-11], material_ids=["axis0"]))
    region.add(g.AddLorentzDispersion(poles=1, er_delta=[1], omega=[2e9], delta=[3e8], material_ids=["axis1"]))
    region.add(g.AddDrudeDispersion(poles=1, omega=[1e9], alpha=[3e8], material_ids=["axis2"]))
    region.add(g.Box(p1=(0,) * 3, p2=dims, material_ids=["axis0", "axis1", "axis2"]))
    region.add(g.Waveform(wave_type="sine", amp=1, freq=1e9, id="pulse"))
    region.add(g.VoltageSource(p1=(0.005,) * 3, polarisation="x", resistance=200, waveform_id="pulse", id="feed"))
    region.add(g.DGTDMesh(max_frequency=2.2e9, max_size=0.004))
    region.add(g.PMLThickness(thickness_m=0.001))
    region.add(g.DGTDSolver(time_integrator=method))
    scene = g.Scene()
    scene.add(g.OMPThreads(n=2))
    scene.add(g.TimeWindow(iterations=30))
    scene.add(region)
    g.run(
        scenes=[scene],
        outputfile=path,
        gpu=gpu,
        cpu_precision="double",
        gpu_precision="double",
        hide_progress_bars=True,
        log_level=40,
    )
    with h5py.File(path.with_suffix(".h5")) as h:
        field = h["dgtd/final_fields"][:]
        assert np.isfinite(field).all() and np.max(abs(field)) > 0
        return field


@pytest.mark.parametrize("method", ["rk4", "lts-ab3"])
def test_anisotropic_dispersive_solve(tmp_path, method):
    if find_spec("gmsh") is None:
        pytest.skip("requires Gmsh")
    run_block(tmp_path / method, method, None)


@pytest.mark.gpu
@pytest.mark.parametrize("method", ["rk4", "lts-ab3"])
def test_anisotropic_dispersive_cuda_parity(tmp_path, method, gpu_device):
    if find_spec("gmsh") is None:
        pytest.skip("requires Gmsh")
    expected = run_block(tmp_path / "cpu", method, None)
    actual = run_block(tmp_path / "gpu", method, [gpu_device])
    np.testing.assert_allclose(actual, expected, rtol=5e-10, atol=np.max(abs(expected)) * 1e-12)


def coupled_trace(tmp_path, gpu):
    # Fill a DG subgrid from an externally tagged CAD volume. Only its
    # x-directed pole sees the electrical drive. The host remains vacuum.
    geo = tmp_path / "layer.geo"
    geo.write_text(
        'SetFactory("OpenCASCADE");\nBox(1)={0,0,0,12,12,12};\n'
        's()=Boundary{Volume{1};};\nPhysical Volume("layer")={1};\nPhysical Surface("yee")={s()};\n'
    )
    scene = g.Scene()
    for obj in (
        g.Domain(p1=(0.09,) * 3),
        g.Discretisation(p1=(0.003,) * 3),
        g.TimeWindow(iterations=24),
        g.PMLThickness(thickness=4),
        g.OMPThreads(2),
    ):
        scene.add(obj)
    region = g.SubGridDGTD(p1=(0.036,) * 3, p2=(0.048,) * 3)
    region.add(
        g.GmshGeometry(
            geo, length_scale=0.001, origin=(0.036,) * 3, materials={"layer": ("relax", "free_space", "free_space")}
        )
    )
    region.add(g.Material(id="relax", er=2, se=0.001, mr=1, sm=0))
    region.add(g.AddDebyeDispersion(poles=1, er_delta=[2], tau=[1e-9], material_ids=["relax"]))
    region.add(g.DGTDMesh("coarse", max_frequency=2e9, match_yee=True))
    region.add(g.DGTDSolver(time_integrator="lts-ab3"))
    scene.add(g.Waveform(wave_type="sine", freq=2e9, amp=1, id="s"))
    scene.add(g.HertzianDipole(p1=(0.042, 0.024, 0.042), polarisation="x", waveform_id="s"))
    region.add(g.Rx(p1=(0.042,) * 3, id="inside"))
    scene.add(region)
    path = tmp_path / ("host_cpu" if gpu is None else "host_gpu")
    g.run(
        scenes=[scene],
        outputfile=path,
        gpu=gpu,
        cpu_precision="double",
        gpu_precision="double",
        hide_progress_bars=True,
        log_level=40,
    )
    with h5py.File(path.with_suffix(".h5")) as h:
        data = h["dgtd/rxs/rx1/Ex"][:]
        assert np.isfinite(data).all() and np.max(abs(data)) > 0
        return data


def test_coupled_dispersive_medium(tmp_path):
    if find_spec("gmsh") is None:
        pytest.skip("requires Gmsh")
    coupled_trace(tmp_path, None)


@pytest.mark.gpu
def test_coupled_dispersive_cuda_parity(tmp_path, gpu_device):
    if find_spec("gmsh") is None:
        pytest.skip("requires Gmsh")
    expected = coupled_trace(tmp_path, None)
    np.testing.assert_allclose(coupled_trace(tmp_path, [gpu_device]), expected, rtol=5e-9, atol=1e-11)

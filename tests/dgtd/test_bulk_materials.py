"""Bulk polarization constitutive response and end-to-end diagonal media."""

import json
from importlib.util import find_spec
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from scipy.constants import epsilon_0

import gprMax as g
from gprMax.dgtd.backends import OpenMP
from gprMax.dgtd.bulk import BulkMedia, pole_matrices
from gprMax.dgtd.rk4 import RK_A, RK_B
from gprMax.materials import DispersiveMaterial


def test_dg_local_poles_override_only_the_dg_axes(monkeypatch):
    from gprMax import config
    from gprMax.dgtd.bulk import register_axes
    from gprMax.dgtd.runtime import _local_materials
    from gprMax.materials import Material, create_directional_material

    settings = SimpleNamespace(dispersive_averaging=False, materials={"maxpoles": 0})
    monkeypatch.setattr(config, "get_model_config", lambda: settings)
    x, y = Material(0, "x"), Material(1, "y")
    grid = SimpleNamespace(materials=[x, y], surface_impedance_models={})
    host = create_directional_material(grid, (x, y, y))
    region = g.SubGridDGTD()
    region.add(g.AddDebyeDispersion(poles=1, er_delta=[2], tau=[4e-11], material_ids=["x"]))
    materials = _local_materials(grid, region)
    spec = SimpleNamespace(solid_cad=None, materials={"core": ("x", "y", "y")})
    register_axes(spec, materials)
    local = next(m for m in materials if m.ID == host.ID)
    assert local.directional_materials[0].tau == [4e-11]
    assert host.directional_materials[0] is x and not isinstance(x, DispersiveMaterial)
    assert settings.materials["maxpoles"] == 0


def test_modal_material_identity_and_polynomial_resolution():
    from gprMax.dgtd.reference import ReferenceTet
    from gprMax.materials import Material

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
        return BulkMedia(
            dict(tet_names=[m.ID for m in records], tet_group=np.arange(len(records))),
            SimpleNamespace(materials={}),
            records,
            1,
            1,
        )

    bulk = make(media)
    np.testing.assert_array_equal(bulk.medium[0], bulk.medium[1])
    assert bulk.law_ids[0] == bulk.law_ids[2] != bulk.law_ids[1]
    np.testing.assert_array_equal(bulk.medium[3], bulk.medium[4])
    assert bulk.law_ids[3] != bulk.law_ids[4]
    xyz = np.concatenate((np.zeros((1, 3)), np.eye(3)))[None]
    for order in (1, 2, 4):
        op = SimpleNamespace(xyz=xyz, ref=ReferenceTet(order))
        np.testing.assert_allclose(
            make([x]).wavelength_resolution(op, [0, 1]), [np.inf, order / (4 * np.sqrt(2))]
        )


def test_modal_backing_rejects_buried_axial_material_jump():
    from gprMax.dgtd.vector_port import validate_uniform_backing

    # Four tetrahedra in a chain. The first face is the reference plane.
    op = SimpleNamespace(
        bulk=SimpleNamespace(law_ids=np.array([0, 0, 1, 0])),
        n=1,
        plus=np.array([[[1], [-1]], [[0], [2]], [[1], [3]], [[2], [-1]]]),
        faces=np.zeros((4, 2, 4)),
    )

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
    bulk = BulkMedia(
        dict(tet_names=["debye"], tet_group=[0]), SimpleNamespace(materials={}), [m], 1, 1
    )
    cpu = OpenMP(1)
    e, rhs, res = (cpu.zeros(6) for _ in range(3))
    e[:3] = 1
    dt = 0.001
    plan = SimpleNamespace(strides=np.ones(1), dt=dt)
    bound = bulk.bind(cpu, SimpleNamespace(n=1), e, rhs, plan)
    integrator = cpu.integrator(e, res, rhs)
    stepper = SimpleNamespace(
        save_history={1: lambda: None}, mean=cpu.zeros(6), groups={1: (None, [])}
    )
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
    exact = (m.er + m.deltaer[0] * np.exp(-(1 + m.deltaer[0] / m.er) * 200 * dt / m.tau[0])) / (
        m.er + m.deltaer[0]
    )
    np.testing.assert_allclose(e[:3], exact, rtol=2e-8)


def add_axes(region, *, dispersive=True):
    for i in range(3):
        region.add(g.Material(id=f"axis{i}", er=2 + i, se=0.003 * i, mr=1 + 0.1 * i, sm=0))
    if not dispersive:
        return
    region.add(g.AddDebyeDispersion(poles=1, er_delta=[2], tau=[4e-11], material_ids=["axis0"]))
    region.add(
        g.AddLorentzDispersion(
            poles=1, er_delta=[1], omega=[2e9], delta=[3e8], material_ids=["axis1"]
        )
    )
    region.add(g.AddDrudeDispersion(poles=1, omega=[1e9], alpha=[3e8], material_ids=["axis2"]))


def run_block(path, method, gpu, *, metal=None):
    dims = (0.01,) * 3
    region = g.DGTDDomain((0,) * 3, dims)
    add_axes(region)
    axes = ["axis0", "axis1", "axis2"]
    region.add(g.Box(p1=(0,) * 3, p2=dims, material_ids=axes))
    region.add(g.Box(p1=(0.003,) * 3, p2=(0.007,) * 3, material_ids=axes, tag="drive"))
    region.add(g.Waveform(wave_type="sine", amp=1, freq=1e9, id="pulse"))
    region.add(
        g.VoltageSource(
            gap="drive", polarisation="x", resistance=200, waveform_id="pulse", id="feed"
        )
    )
    # Exercise all four terminal types at once. The two finite resistances
    # share x, while the constraint and dynamic load act on independent axes.
    region.add(g.TransmissionLine(gap="drive", polarisation="x", resistance=500, waveform_id="pulse"))
    region.add(g.VoltageSource(gap="drive", polarisation="y", resistance=0, waveform_id="pulse", id="hard"))
    region.add(
        g.RationalNetwork(
            "circuit", conductance=0.004, capacitance=1e-14, poles=(-2e10,), residues=(2e7,)
        )
    )
    region.add(g.NetworkTerminal(gap="drive", polarisation="z", network_id="circuit", id="load"))
    region.add(g.NetworkExcitation("load", "pulse"))
    region.add(g.NetworkPort("load", spectrum_limit="nyquist"))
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
        metal=metal,
        cpu_precision="double",
        gpu_precision="single" if metal else "double",
        hide_progress_bars=True,
        log_level=40,
    )
    with h5py.File(path.with_suffix(".h5")) as h:
        field = h["dgtd/final_fields"][:]
        if metal:
            assert h["dgtd"].attrs["backend"] == "Metal"
            assert h["dgtd"].attrs["field_precision"] == "single"
            assert field.dtype == np.float32
        assert np.isfinite(field).all() and np.max(abs(field)) > 0
        traces = [
            h[name][:]
            for name in (
                "ports/feed/Vtotal",
                "tls/tl1/Vtotal",
                "ports/hard/Vtotal",
                "ports/hard/Itotal",
                "ports/load/Vtotal",
                "ports/load/Inetwork",
            )
        ]
        for trace in traces:
            assert trace.shape == (30,) and np.isfinite(trace).all() and np.any(trace)
        np.testing.assert_array_equal(traces[0], traces[1])
        t = np.arange(30) * h.attrs["dt"]
        np.testing.assert_allclose(traces[2], np.sin(2 * np.pi * 1e9 * t), atol=1e-6 if metal else 1e-14)
        assert h["dgtd"].attrs["time_integrator"] == method
        return [field, *traces]


@pytest.mark.parametrize("method", ["rk4", "ab3", "lts-ab3"])
def test_anisotropic_dispersive_solve(tmp_path, method):
    if find_spec("gmsh") is None:
        pytest.skip("requires Gmsh")
    run_block(tmp_path / method, method, None)


@pytest.mark.gpu
@pytest.mark.parametrize("method", ["rk4", "ab3", "lts-ab3"])
def test_anisotropic_dispersive_cuda_parity(tmp_path, method, gpu_device):
    if find_spec("gmsh") is None:
        pytest.skip("requires Gmsh")
    expected = run_block(tmp_path / "cpu", method, None)
    actual = run_block(tmp_path / "gpu", method, [gpu_device])
    for result, reference in zip(actual, expected):
        np.testing.assert_allclose(
            result, reference, rtol=5e-10, atol=np.max(abs(reference)) * 1e-12
        )


@pytest.mark.gpu
@pytest.mark.integration
@pytest.mark.usefixtures("metal_dgtd_device")
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize("method", ["rk4", "ab3", "lts-ab3"])
def test_metal_standalone_dispersive_ports(tmp_path, method):
    """Exercise three polarization laws, a PML, and four interacting terminal types."""
    expected = run_block(tmp_path / "cpu", method, None)
    actual = run_block(tmp_path / "metal", method, None, metal=True)
    for result, reference in zip(actual, expected):
        np.testing.assert_allclose(result, reference, rtol=2e-5, atol=2e-5 * np.max(abs(reference)))


def coupled_trace(tmp_path, gpu, mixed, *, dispersive=True, terminal=None, lts=False, metal=None):
    # Use a tagged CAD volume so the material mapping is exercised independently
    # of standalone solid generation. The main grid stays in vacuum.
    geo = tmp_path / "layer.geo"
    local = terminal == "drive"
    # For the local multilevel test, partition a 2 mm drive cube adjacent
    # to the short edge. All four branches must use the same physical gap.
    volumes = (
        'Box(3)={0,0,0,12,12,12}; Box(2)={3,5,5,2,2,2};\n'
        'BooleanDifference(1)={Volume{3}; Delete;}{Volume{2};};\n'
        'Physical Volume("drive")={2}; s()=CombinedBoundary{Volume{1,2};};\n'
        if local else 'Box(1)={0,0,0,12,12,12}; s()=Boundary{Volume{1};};\n'
    )
    geo.write_text(
        'SetFactory("OpenCASCADE");\n'
        + volumes
        + 'Physical Volume("layer")={1};\nPhysical Surface("yee")={s()};\n'
    )
    if lts or local:
        # Force a short interior edge so the bulk can use larger time steps.
        with geo.open("a") as cad:
            x = "6.2" if local else "6.4"
            cad.write(
                "Point(99)={6,6,6}; Point(100)={" + x + ",6,6}; Point{99,100} In Volume{1};\n"
            )
    scene = g.Scene()
    for obj in (
        g.Domain(p1=(0.09,) * 3),
        g.Discretisation(p1=(0.003,) * 3),
        g.TimeWindow(iterations=56),
        g.PMLThickness(thickness=4),
        g.OMPThreads(2),
    ):
        scene.add(obj)
    region = g.SubGridDGTD(p1=(0.036,) * 3, p2=(0.048,) * 3)
    if mixed:
        axes = ("axis0", "axis1", "axis2")
        add_axes(region, dispersive=dispersive)
    else:
        axes = ("relax", "free_space", "free_space")
        region.add(g.Material(id="relax", er=2, se=0.001, mr=1, sm=0))
        if dispersive:
            region.add(
                g.AddDebyeDispersion(poles=1, er_delta=[2], tau=[1e-9], material_ids=["relax"])
            )
    materials = {"layer": axes}
    if local:
        materials["drive"] = axes
    region.add(g.GmshGeometry(geo, length_scale=0.001, origin=(0.036,) * 3, materials=materials))
    # Keep the tetrahedra fixed when switching the poles on and off.
    region.add(g.DGTDMesh(preset=None, match_yee=True))
    if not lts:
        region.add(g.DGTDSolver(time_integrator="verlet"))
    scene.add(g.Waveform(wave_type="sine", freq=2e9, amp=1, id="s"))
    if terminal:
        region.add(
            g.VoltageSource(
                polarisation="x",
                resistance=0,
                waveform_id="s",
                id="feed",
                gap=terminal,
            )
        )
        # A shared finite source/line and a dynamic load exercise the simultaneous
        # solve in the Lorentz and Drude axes of the same dispersive gap.
        shared = dict(gap=terminal, polarisation="y", waveform_id="s")
        region.add(g.VoltageSource(**shared, resistance=200, id="finite"))
        region.add(g.TransmissionLine(**shared, resistance=500))
        region.add(
            g.RationalNetwork(
                "circuit", conductance=0.004, capacitance=1e-14, poles=(-2e10,), residues=(2e7,)
            )
        )
        region.add(g.NetworkTerminal(gap=terminal, polarisation="z", network_id="circuit", id="load"))
        region.add(g.NetworkExcitation("load", "s"))
        region.add(g.NetworkPort("load", spectrum_limit="nyquist"))
    else:
        scene.add(g.HertzianDipole(p1=(0.042, 0.024, 0.042), polarisation="x", waveform_id="s"))
    # Offset the probe from the symmetry planes to observe all three components.
    region.add(g.Rx(p1=(0.043, 0.042, 0.044), id="inside", outputs=["Ex", "Ey", "Ez"]))
    scene.add(region)
    path = tmp_path / ("host_metal" if metal else "host_cpu" if gpu is None else "host_gpu")
    if not dispersive:
        path = tmp_path / "no_poles"
    g.run(
        scenes=[scene],
        outputfile=path,
        gpu=gpu,
        metal=metal,
        cpu_precision="double",
        gpu_precision="single" if metal else "double",
        hide_progress_bars=True,
        log_level=40,
    )
    with h5py.File(path.with_suffix(".h5")) as h:
        dg = h["dgtd"]
        assert dg.attrs["time_integrator"] == ("lts-verlet" if lts else "verlet")
        if lts:
            # Only the layer-wide gap spans the entire mesh with one voltage.
            strides = set(dg["element_time_stride"][:])
            if terminal == "layer":
                assert strides == {1}
            elif local:
                assert {1, 8} <= strides <= {1, 2, 4, 8}
            else:
                assert {1, 2} <= strides <= {1, 2, 4, 8}
        groups = json.loads(dg.attrs["constitutive_axes_xyz"])
        assert len(groups) == len(materials)
        if dispersive:
            expected_laws = ["debye", "lorentz", "drude"] if mixed else ["debye", None, None]
        else:
            expected_laws = [None] * 3
        for group in groups:
            assert tuple(m["id"] for m in group) == axes
            assert [m.get("law") for m in group] == expected_laws
        data = np.stack([dg[f"rxs/rx1/E{axis}"][:] for axis in "xyz"])
        assert np.isfinite(data).all() and np.all(np.max(abs(data), axis=1) > 0)
        if terminal:
            # At t=0 the field and all polarizations vanish, so
            # I = epsilon_inf * volume/L^2 * dV/dt.
            port = dg["ports/feed"]
            fine_dt = dg.attrs["dt"]
            substeps = 2 * int(dg.attrs["substeps_per_half_step"])
            host_dt = h.attrs["dt"]
            np.testing.assert_allclose(substeps * fine_dt, host_dt, rtol=1e-15)
            time = np.arange(56) * host_dt
            np.testing.assert_array_equal(port["time_current"][:], time)
            omega = 2 * np.pi * 2e9
            np.testing.assert_allclose(port["Vtotal"][:], np.sin(omega * time), atol=2e-13)
            current = port["Itotal"][:]
            scale = 0.002 if local else 0.012  # volume / L^2 for the drive cube.
            if local and lts:
                xyz = dg["vertices"][:][dg["tet"][:]]
                drive = (abs(xyz.mean(axis=1) - (0.040, 0.042, 0.042)) < 0.001).all(axis=1)
                assert drive.any() and np.all(dg["element_time_stride"][:][drive] == 1)
            np.testing.assert_allclose(current[0], 2 * epsilon_0 * scale * omega, rtol=1e-8)
            np.testing.assert_array_equal(dg["ports/finite/Vtotal"], dg["tls/tl1/Vtotal"])
            traces = np.column_stack(
                (
                    current,
                    dg["ports/finite/Vtotal"][:],
                    dg["ports/finite/Itotal"][:],
                    dg["tls/tl1/Itotal"][:],
                    dg["ports/load/Vtotal"][:],
                    dg["ports/load/Inetwork"][:],
                )
            )
            assert np.isfinite(traces).all() and np.all(np.max(abs(traces), axis=0) > 0)
            return traces, dg.attrs["mesh_sha256"]
        return data, dg.attrs["mesh_sha256"]


@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize("mixed", [False, True], ids=["debye", "debye-lorentz-drude"])
def test_coupled_dispersive_medium(tmp_path, mixed):
    control, control_mesh = coupled_trace(tmp_path, None, mixed, dispersive=False)
    actual, mesh = coupled_trace(tmp_path, None, mixed)
    assert mesh == control_mesh
    assert np.linalg.norm(actual - control) > 1e-4 * np.linalg.norm(control)


@pytest.mark.gpu
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize("mixed", [False, True], ids=["debye", "debye-lorentz-drude"])
@pytest.mark.parametrize("lts", [False, True])
def test_coupled_dispersive_cuda_parity(tmp_path, gpu_device, mixed, lts):
    expected, cpu_mesh = coupled_trace(tmp_path, None, mixed, lts=lts)
    actual, gpu_mesh = coupled_trace(tmp_path, [gpu_device], mixed, lts=lts)
    assert gpu_mesh == cpu_mesh
    np.testing.assert_allclose(actual, expected, rtol=5e-9, atol=1e-11)


@pytest.mark.gpu
@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.usefixtures("metal_dgtd_device")
def test_coupled_dispersive_metal_parity(tmp_path):
    """Each axis follows a different material law on a multilevel mesh."""
    expected, cpu_mesh = coupled_trace(tmp_path, None, True, lts=True)
    actual, metal_mesh = coupled_trace(tmp_path, None, True, lts=True, metal=True)
    assert metal_mesh == cpu_mesh
    # A single-precision Yee host introduces similar absolute errors on all
    # axes. Ez is nearly a null here, so compare the full E vector at each step.
    peak = np.linalg.norm(expected, axis=0).max()
    assert np.linalg.norm(actual - expected, axis=0).max() < 1e-5 * peak


@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize("lts", [False, True])
def test_dgtd_subgrid_hard_port_with_mixed_dispersion(tmp_path, monkeypatch, lts):
    from gprMax.dgtd.verlet import VerletTerminals

    control, control_mesh = coupled_trace(
        tmp_path, None, True, terminal="layer", dispersive=False, lts=lts
    )
    calls = []
    advance = VerletTerminals.advance

    def record(ports, start, end):
        calls.append((start, end))
        advance(ports, start, end)

    monkeypatch.setattr(VerletTerminals, "advance", record)
    traces, mesh = coupled_trace(tmp_path, None, True, terminal="layer", lts=lts)
    assert mesh == control_mesh
    change = np.linalg.norm(traces - control, axis=0)
    assert np.all(change > 1e-3 * np.linalg.norm(control, axis=0))
    with h5py.File(tmp_path / "host_cpu.h5") as h:
        dt = h["dgtd"].attrs["dt"]
        n = 2 * int(h["dgtd"].attrs["substeps_per_half_step"])
    start, end = np.asarray(calls).T
    expected = np.arange(len(traces) * n + 1) * dt
    np.testing.assert_allclose(start, expected[:-1], rtol=1e-15)
    np.testing.assert_allclose(end, expected[1:], rtol=1e-15)


@pytest.mark.gpu
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize("lts, gap", [(False, "layer"), (True, "layer"), (True, "drive")])
def test_dgtd_subgrid_hard_port_with_mixed_dispersion_cuda(tmp_path, gpu_device, lts, gap):
    cpu, cpu_mesh = coupled_trace(tmp_path, None, True, terminal=gap, lts=lts)
    gpu, gpu_mesh = coupled_trace(tmp_path, [gpu_device], True, terminal=gap, lts=lts)
    assert cpu_mesh == gpu_mesh
    np.testing.assert_allclose(gpu, cpu, rtol=5e-9, atol=1e-11)


@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
def test_multilevel_dispersive_terminal_traces(tmp_path):
    """Check all four terminal types next to slower dispersive elements."""
    reference, mesh = coupled_trace(tmp_path, None, True, terminal="drive")
    local, local_mesh = coupled_trace(tmp_path, None, True, terminal="drive", lts=True)
    assert local_mesh == mesh
    # The larger step changes propagation. Limit the relative L2 error on
    # each terminal separately so a large voltage cannot mask a current error.
    error = np.linalg.norm(local - reference, axis=0) / np.linalg.norm(reference, axis=0)
    assert (error < 0.01).all(), error

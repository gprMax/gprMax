"""Public declarations, signed CAD and native DG outputs on each Yee host."""

import json
from importlib.util import find_spec
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from scipy.constants import c

import gprMax as g
import gprMax.config as config
from gprMax.dgtd import BROADBAND_PROFILES
from gprMax.dgtd.feed import automatic_width
from gprMax.dgtd.operator import read_mesh
from gprMax.materials import Material

BOX = """
SetFactory("OpenCASCADE");
Box(1)={36,36,36,12,12,12};
s()=Boundary{Volume{1};};
Physical Volume("free_space")={1}; Physical Surface("yee")={s()};
"""


@pytest.mark.parametrize("value", [1, np.nan, np.inf, -np.inf, None, "off", False])
def test_invalid_rcs_floor(value):
    with pytest.raises(ValueError, match="rcs_incident_floor_db"):
        g.DGTDSolver(rcs_incident_floor_db=value)


@pytest.mark.parametrize("field", ["state", "boundary_h", "polarization"])
def test_nonfinite_coupled_state_is_rejected(field):
    from gprMax.dgtd.runtime import DGTDRuntime

    state = np.zeros((1 << 20) + 1)
    fields = {"state": state, "boundary_h": np.zeros(3), "polarization": np.zeros(4)}
    runtime = SimpleNamespace(
        state=state, boundary_h=fields["boundary_h"], histories=[fields["polarization"]]
    )
    DGTDRuntime.validate_final_fields(runtime)
    fields[field][-1] = np.inf
    with pytest.raises(FloatingPointError, match="coupled DGTD"):
        DGTDRuntime.validate_final_fields(runtime)


@pytest.mark.parametrize("owner", [g.DGTDDomain, g.SubGridDGTD])
def test_region_classifies_children_without_comparing_declarations(owner, monkeypatch):
    mesh = g.DGTDMesh(max_frequency=3e9)
    solver = g.DGTDSolver(backend="cython")
    region = owner((0,) * 3, (0.03,) * 3, mesh=mesh, solver=solver)
    medium = g.Material(id="glass", er=3, mr=1, se=0, sm=0)
    wave = g.Waveform(wave_type="ricker", amp=1, freq=1e9, id="pulse")
    receiver = g.Rx((0.01,) * 3)
    source = g.HertzianDipole((0.02,) * 3, "z", "pulse")
    for obj in (receiver, medium, source, wave):
        region.add(obj)
    assert region.mesh is mesh and region.solver is solver
    assert region.host_children == [wave] and region.bulk_children == [medium]
    monkeypatch.setattr(g.Material, "__eq__", lambda *_: pytest.fail("linear definition search"))
    assert region.runtime_children == [receiver, source]
    if owner is g.SubGridDGTD:
        region.attach(SimpleNamespace(), "cpu", ())


def test_solver_defaults_are_resolved_by_the_domain():
    bounds = dict(p1=(0.03,) * 3, p2=(0.06,) * 3)
    solver = g.DGTDSolver(field_order=3)
    for cls, integrator, courant in (
        (g.SubGridDGTD, "lts-verlet", 0.75),
        (g.DGTDDomain, "lts-ab3", 0.25),
    ):
        region = cls(**bounds)
        region.add(g.Box(**bounds, material_id="free_space"))
        region.add(g.DGTDMesh(max_frequency=3e9))
        region.add(solver)
        spec = region.make_spec()
        assert spec.order == 3 and spec.time_integrator == integrator
        assert spec.courant == courant and spec.lts_levels == 4


def test_implicit_patch_names_are_local_to_each_scene():
    shared = g.SubGridDGTD()
    model = g.Scene()
    for patch in (g.SubGridDGTD(), shared, g.SubGridDGTD(id="dgtd2")):
        model.add(patch)
    model.dgtd_regions[1].add(g.DGTDSolver(field_order=1))
    patches = model.resolve_dgtd_regions()
    assert [p.id for p in patches] == ["dgtd", "dgtd3", "dgtd2"]
    assert patches[1].solver.field_order == 1
    with pytest.raises(ValueError, match="Duplicate subgrid"):
        model.add(shared)
    with pytest.raises(ValueError, match="Duplicate subgrid"):
        model.add(g.SubGridDGTD(id="dgtd2"))
    other = g.Scene()
    other.add(shared)
    assert other.dgtd_region.id == "dgtd"


def test_implicit_patch_names_reserve_explicit_and_hsg_ids():
    model = g.Scene()
    model.add(g.SubGridDGTD())
    model.add(g.SubGridDGTD(id="dgtd"))
    model.add(g.SubGridHSG(p1=(0.02,) * 3, p2=(0.04,) * 3, ratio=3, id="dgtd2"))
    model.validate_subgrids(enabled=True)
    assert [p.id for p in model.resolve_dgtd_regions()] == ["dgtd3", "dgtd"]
    with pytest.raises(ValueError, match="Duplicate subgrid"):
        model.add(g.SubGridDGTD(id="dgtd"))


@pytest.mark.parametrize("value", [True, False, 0, 1.1, np.inf, np.nan, "auto"])
def test_invalid_courant(value):
    with pytest.raises(ValueError, match="courant"):
        g.DGTDSolver(courant=value)


@pytest.mark.parametrize("bad", [0, 5, -2, 2.5, True, False, "4", None])
def test_invalid_lts_levels(bad):
    with pytest.raises(ValueError, match="lts_levels"):
        g.DGTDSolver(lts_levels=bad)


@pytest.mark.parametrize("levels", [1, 2, 3, 4])
@pytest.mark.parametrize("method", ["lts-ab3", "lts-verlet"])
def test_lts_configuration(method, levels):
    owner = g.DGTDDomain if method == "lts-ab3" else g.SubGridDGTD
    region = owner((0,) * 3, (0.03,) * 3)
    region.add(g.Box(p1=region.p1, p2=region.p2, material_id="free_space"))
    region.add(g.DGTDMesh(max_frequency=3e9))
    region.add(g.DGTDSolver(time_integrator=method, lts_levels=np.int64(levels)))
    assert region.make_spec().lts_levels == levels


@pytest.mark.parametrize("method", ["rk4", "ab3", "lts-ab3", "verlet", "lts-verlet"])
def test_integrator_dependent_courant(method):
    owner = g.SubGridDGTD if method.endswith("verlet") else g.DGTDDomain
    for value in (None, 0.32):
        region = owner((0.03,) * 3, (0.06,) * 3)
        region.add(g.Box(p1=region.p1, p2=region.p2, material_id="free_space"))
        region.add(g.DGTDMesh(max_frequency=3e9))
        region.add(g.DGTDSolver(time_integrator=method, courant=value))
        default = 0.25 if method.endswith("ab3") else 0.75
        assert region.make_spec().courant == (default if value is None else value)


@pytest.mark.parametrize("integrator", ["rk4", "ab3", "lts-ab3"])
def test_dgtd_subgrid_rejects_standalone_only_integrators(integrator):
    region = g.SubGridDGTD((0.03,) * 3, (0.06,) * 3)
    region.add(g.DGTDMesh(max_frequency=3e9))
    with pytest.raises(ValueError, match="DGTD subgrid"):
        region.add(g.DGTDSolver(time_integrator=integrator))
        region.make_spec()


@pytest.fixture
def short_tet(tmp_path):
    if find_spec("gmsh") is None:
        pytest.skip("Reading the .msh fixture requires Gmsh")
    mesh = tmp_path / "short.msh"
    mesh.write_text(
        """$MeshFormat
2.2 0 8
$EndMeshFormat
$PhysicalNames
2
2 1 "pec"
3 2 "free_space"
$EndPhysicalNames
$Nodes
4
1 0 0 0
2 10 0 0
3 0 10 0
4 0 0 5
$EndNodes
$Elements
5
1 2 2 1 1 1 2 3
2 2 2 1 1 1 2 4
3 2 2 1 1 1 3 4
4 2 2 1 1 2 3 4
5 4 2 2 2 1 2 3 4
$EndElements
"""
    )
    return mesh


@pytest.mark.integration
def test_standalone_geometry_preview_in_global_metres(tmp_path, short_tet):
    scene = g.Scene()
    scene.add(g.TimeWindow(iterations=2))
    scene.add(g.OMPThreads(n=1))
    region = g.DGTDDomain()
    origin = (0.02, -0.01, 0.03)
    source = short_tet.rename(tmp_path / "short.dgtd.msh")
    original = source.read_bytes()
    region.add(g.GmshGeometry(source, origin=origin, length_scale=1e-3, boundaries={"pec": "pmc"}))
    scene.add(region)
    g.run(scenes=[scene], outputfile=tmp_path / "short", geometry_only=True, log_level=40)
    assert source.read_bytes() == original
    assert not (tmp_path / "short.h5").exists()
    with h5py.File(tmp_path / "short.dgtd.vtkhdf") as h:
        grid = h["VTKHDF"]
        assert grid.attrs["Type"] == b"UnstructuredGrid"
        assert "yee_grid_size" not in grid["FieldData"]
        np.testing.assert_allclose(
            grid["Points"][:], origin + np.vstack(([0, 0, 0], np.diag([0.01, 0.01, 0.005])))
        )
        np.testing.assert_array_equal(grid["Types"], [10, 5, 5, 5, 5])
        np.testing.assert_array_equal(grid["Offsets"], [0, 4, 7, 10, 13, 16])
        np.testing.assert_array_equal(
            grid["Connectivity"], [0, 1, 2, 3, 0, 1, 2, 0, 1, 3, 0, 2, 3, 1, 2, 3]
        )
        np.testing.assert_array_equal(grid["CellData/CellDimension"], [3, 2, 2, 2, 2])
        # Three faces of the imported tetrahedron lie on bounding planes,
        # but the mesh has no enclosing box.
        np.testing.assert_array_equal(grid["CellData/CellRole"], [0, 1, 1, 1, 1])
        np.testing.assert_array_equal(grid["CellData/Material"], [0, 1, 1, 1, 1])
        np.testing.assert_array_equal(grid["CellData/TagID"], [1, 2, 2, 2, 2])
        assert grid["FieldData/material_ids"].asstr()[:].tolist() == ["free_space", "pmc"]
        assert grid["FieldData/geometry_tag_names"].asstr()[:].tolist() == ["free_space", "pec"]


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize("coupled", [False, True])
def test_dgtd_preview_separates_object_and_outer_faces(tmp_path, coupled):
    """Both sides of a PEC sheet and excluded PEC solids belong to the device."""
    for stage in ("native", "imported"):
        scene = g.Scene()
        scene.add(g.TimeWindow(iterations=2))
        scene.add(g.OMPThreads(n=2))
        if coupled:
            scene.add(g.Domain(p1=(0.08,) * 3))
            scene.add(g.Discretisation(p1=(0.002,) * 3))
            scene.add(g.PMLThickness(thickness=3))
        owner = g.SubGridDGTD if coupled else g.DGTDDomain
        region = owner(p1=(0.03,) * 3, p2=(0.05,) * 3)
        if stage == "native":
            region.add(g.Box(p1=(0.037,) * 3, p2=(0.043,) * 3, material_id="pec"))
            region.add(
                g.Plate(p1=(0.037, 0.037, 0.045), p2=(0.043, 0.043, 0.045), material_id="pec")
            )
            region.add(g.DGTDMesh("coarse", max_frequency=3e9, max_size=0.005))
        else:
            region.add(g.GmshGeometry(tmp_path / "native.dgtd.msh"))
        scene.add(region)
        g.run(scenes=[scene], outputfile=tmp_path / stage, geometry_only=True, log_level=40)
        with h5py.File(tmp_path / f"{stage}.dgtd.vtkhdf") as h:
            grid = h["VTKHDF"]
            role = grid["CellData/CellRole"][:]
            assert set(role) == {0, 1, 2}
            np.testing.assert_array_equal(role == 0, grid["Types"][:] == 24)
            np.testing.assert_array_equal(role != 0, grid["Types"][:] == 22)
            index = grid["Offsets"][:-1][role != 0, None] + np.arange(3)
            triangles = grid["Points"][:][grid["Connectivity"][:][index]]
            device = (abs(triangles - 0.04) < 0.006).all(axis=(1, 2))
            np.testing.assert_array_equal(role[role != 0] == 1, device)
            assert np.any(np.isclose(triangles[device, :, 2], 0.045).all(axis=1))
            assert np.any(np.isclose(triangles[device, :, 2], 0.037).all(axis=1))
            names = grid["FieldData/material_ids"].asstr()[:]
            labels = names[grid["CellData/Material"][:]]
            assert set(labels[role == 1]) == {"pec"}
            assert set(labels[role == 2]) == {"yee" if coupled else "pec"}


@pytest.mark.parametrize("method", ["ab3", "lts-ab3"])
def test_ab3_default_courant_damps_a_short_pec_tet(tmp_path, method, short_tet):
    """A 2:2:1 P1 PEC tet has a negative mode beyond the old AB3 step."""
    scene = g.Scene()
    scene.add(g.TimeWindow(time=4e-10))
    scene.add(g.OMPThreads(n=1))
    region = g.DGTDDomain()
    region.add(g.GmshGeometry(short_tet, length_scale=1e-3))
    region.add(g.DGTDSolver(field_order=1, time_integrator=method))
    point = (0.002, 0.002, 0.001)
    region.add(g.Waveform(wave_type="ricker", amp=1, freq=20e9, id="pulse"))
    # Excite the same full tetrahedron used to calibrate this decay test.
    region.add(
        g.VoltageSource(
            gap="free_space", polarisation="x", waveform_id="pulse", resistance=1000,
            start=0, stop=1.5e-10
        )
    )
    region.add(g.Rx(p1=point, outputs=["Ex"]))
    scene.add(region)
    g.run(
        scenes=[scene],
        outputfile=tmp_path / "pulse",
        cpu_precision="double",
        hide_progress_bars=True,
        log_level=40,
    )
    with h5py.File(tmp_path / "pulse.h5") as h:
        ex = abs(h["rxs/rx1/Ex"][:])
        t = np.arange(len(ex)) * h.attrs["dt"]
        assert ex[t < 1.5e-10].max() > 1
        assert ex[t >= 3e-10].max() < 1e-5


@pytest.mark.parametrize(
    "method,levels",
    [("rk4", 4), ("ab3", 4), ("lts-ab3", 1), ("lts-ab3", 2), ("lts-ab3", 3), ("auto", 4)],
)
def test_standalone_output_records_fitted_walls_and_fine_step(tmp_path, method, levels, short_tet):
    scene = g.Scene()
    scene.add(g.TimeWindow(iterations=12))
    scene.add(g.OMPThreads(n=1))
    region = g.DGTDDomain(id="coated")
    region.add(g.GmshGeometry(short_tet, length_scale=1e-3, boundaries={"pec": "film"}))
    region.add(
        g.SurfaceImpedance(id="film", preset="copper", fit_frequency_range=(1e9, 10e9), fit_order=3)
    )
    region.add(g.DGTDSolver(field_order=1, time_integrator=method, lts_levels=levels))
    region.add(g.Waveform(wave_type="sine", amp=1, freq=4e9, id="tone"))
    region.add(g.VoltageSource((0.002, 0.002, 0.001), "x", 0, "tone", id="gap"))
    scene.add(region)
    g.run(scenes=[scene], outputfile=tmp_path / "wall", hide_progress_bars=True, log_level=40)
    with h5py.File(tmp_path / "wall.h5") as h:
        dg = h["dgtd"]
        assert dg.attrs["id"] == "coated" and dg.attrs["mesh_mode"] == "imported"
        assert json.loads(dg.attrs["boundaries"]) == {"pec": "film"}
        assert len(json.loads(dg.attrs["impedance_sha256"])["pec"]) == 64
        assert len(json.loads(dg["impedance_models"].asstr()[()])["pec"]["A"]) == 3
        np.testing.assert_array_equal(dg["volume_properties"][0], [1, 0, 1, 0])
        resolved = "lts-ab3" if method == "auto" else method
        assert dg.attrs["time_integrator"] == resolved
        expected = levels if resolved == "lts-ab3" else 1
        stride = 1 << (expected - 1)
        assert dg.attrs["lts_levels"] == expected
        assert dg.attrs["integration_dt"] * stride == h.attrs["dt"]
        current = h["ports/gap/Itotal"][:]
        assert np.isfinite(current).all() and current[-1] != 0


@pytest.mark.parametrize("integrator", ["auto", "verlet", "lts-verlet"])
def test_native_voltage_source_preserves_subgrid_integrator(integrator):
    region = g.SubGridDGTD((0.03,) * 3, (0.06,) * 3)
    region.add(g.DGTDMesh(max_frequency=3e9))
    region.add(
        g.VoltageSource(p1=(0.045,) * 3, polarisation="z", resistance=50, waveform_id="feed")
    )
    region.add(g.DGTDSolver(time_integrator=integrator))
    resolved = "lts-verlet" if integrator == "auto" else integrator
    assert region.make_spec().time_integrator == resolved


@pytest.mark.parametrize("method", ["verlet", "lts-verlet"])
def test_verlet_requires_a_dgtd_subgrid(method):
    bounds = dict(p1=(0.03,) * 3, p2=(0.06,) * 3)
    region = g.SubGridDGTD(**bounds)
    region.add(g.DGTDMesh(max_frequency=3e9))
    region.add(g.DGTDSolver(time_integrator=method))
    assert region.make_spec().time_integrator == method

    standalone = g.DGTDDomain(**bounds)
    standalone.add(g.Box(**bounds, material_id="free_space"))
    standalone.add(g.DGTDMesh(max_frequency=3e9))
    with pytest.raises(ValueError, match="(?i)verlet"):
        standalone.add(g.DGTDSolver(time_integrator=method))
        standalone.make_spec()


def test_dgtd_subgrid_rejects_host_pml():
    region = g.SubGridDGTD((0.03,) * 3, (0.06,) * 3)
    region.add(g.DGTDMesh(max_frequency=3e9))
    with pytest.raises(ValueError, match="PMLThickness"):
        region.add(g.PMLThickness(thickness_m=0.012))
        region.make_spec()


def test_dgtd_subgrid_rejects_coupling_options_and_nesting():
    bounds = dict(p1=(0.03,) * 3, p2=(0.06,) * 3)
    for option in (
        "coupling",
        "exchange",
        "trace",
        "interior_flux",
        "is_os_sep",
        "absorber",
        "magnetic_space",
    ):
        with pytest.raises(TypeError, match="unexpected keyword"):
            g.SubGridDGTD(**bounds, **{option: None})
    region = g.SubGridDGTD(**bounds)
    with pytest.raises(TypeError, match="dgtd"):
        g.SubGridHSG(**bounds, id="fine", dgtd=region)
    with pytest.raises(ValueError):
        g.SubGridHSG(**bounds, id="fine").add(region)


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
def test_dgtd_subgrid_rectangular_mesh_roundtrip(tmp_path):
    spacing = np.array([0.002, 0.003, 0.004])
    bounds = np.array([[9, 8, 10], [15, 17, 14]]) * spacing
    for stage in ("build", "import"):
        scene = g.Scene()
        scene.add(g.Domain(p1=tuple(28 * spacing)))
        scene.add(g.Discretisation(p1=tuple(spacing)))
        scene.add(g.TimeWindow(iterations=2))
        scene.add(g.PMLThickness(thickness=3))
        scene.add(g.OMPThreads(n=2))
        region = g.SubGridDGTD(*bounds)
        if stage == "build":
            region.add(
                g.DGTDMesh(preset="coarse", max_frequency=2e9, max_size=0.008, geometry_order=1)
            )
            scene.add(
                g.GeometryView(
                    p1=(0, 0, 0),
                    p2=tuple(28 * spacing),
                    dl=tuple(spacing),
                    filename="host",
                    output_type="n",
                )
            )
        else:
            region.add(g.GmshGeometry(tmp_path / "build.dgtd.msh"))
        scene.add(region)
        g.run(
            scenes=[scene],
            outputfile=tmp_path / stage,
            geometry_only=(stage == "build"),
            cpu_precision="double",
            hide_progress_bars=True,
        )
    with h5py.File(tmp_path / "host.vtkhdf") as host:
        assert host["VTKHDF"].attrs["Type"] == b"ImageData"
    with h5py.File(tmp_path / "import.h5") as handle:
        result = handle["dgtd"]
        vertices = result["vertices"][:]
        np.testing.assert_allclose([vertices.min(axis=0), vertices.max(axis=0)], bounds)
        assert result.attrs["mesh_mode"] == "imported"
        assert result.attrs["coupling"] == "dgtd_subgrid"
        assert not (tmp_path / "import.dgtd.vtkhdf").exists()
        with h5py.File(tmp_path / "build.dgtd.vtkhdf") as preview:
            grid = preview["VTKHDF"]
            np.testing.assert_array_equal(grid["FieldData/yee_grid_size"], [28, 28, 28])
            np.testing.assert_allclose(grid["FieldData/yee_grid_spacing"], spacing)
            np.testing.assert_array_equal(grid["FieldData/yee_subgrid_lower"], [9, 8, 10])
            np.testing.assert_array_equal(grid["FieldData/yee_subgrid_upper"], [15, 17, 14])
            np.testing.assert_allclose(grid["Points"][:], vertices)
            np.testing.assert_array_equal(
                grid["Connectivity"][:], np.r_[result["tet"][:].ravel(), result["tri"][:].ravel()]
            )
            assert grid["FieldData/material_ids"].asstr()[:].tolist() == ["free_space", "yee"]


def test_nine_presets_and_degree(tmp_path):
    geo = tmp_path / "box.geo"
    geo.write_text(BOX)
    counts = []
    for preset in g.DGTDMesh.presets:
        owner = g.DGTDDomain()
        owner.add(g.GmshGeometry(geo, length_scale=0.001))
        owner.add(g.DGTDMesh(preset))
        owner.add(g.EigenmodeBand(id="band", fmin=1e9, fmax=5e9, points=3))
        spec = owner.make_spec()
        assert spec.order == 2
        assert spec.mesh_sizing.max_frequency == 5e9
        counts.append(spec.mesh_sizing.resolution(spec.order))
    assert len(counts) == 9 and np.all(np.diff(counts) > 0)
    fine = g.DGTDMesh("very fine", growth_rate=1.55)
    assert fine.preset == "extra_fine" and fine.sizing(1e9).growth_rate == 1.55
    owner.add(g.DGTDSolver(field_order=4))
    p4 = owner.make_spec()
    assert p4.order == 4 and p4.mesh_sizing == spec.mesh_sizing
    assert g.DGTDMesh("very coarse").preset == "extra_coarse"


def test_mesh_sizing_includes_receiver_convergence_band(tmp_path):
    geo = tmp_path / "box.geo"
    geo.write_text(BOX)
    owner = g.DGTDDomain()
    owner.add(g.GmshGeometry(geo, length_scale=0.001))
    owner.add(g.Rx(p1=(0.001,) * 3, outputs=["Ex"]))
    owner.add(g.DGTDSolver(convergence=g.Convergence(frequencies=(1e9, 6e9))))
    assert owner.make_spec().mesh_sizing.max_frequency == 6e9
    owner.add(g.Waveform(wave_type="ricker", amp=1, freq=2e9, id="pulse"))
    assert owner.make_spec().mesh_sizing.max_frequency == 8e9
    owner.add(g.DGTDMesh(max_frequency=5e9))
    assert owner.make_spec().mesh_sizing.max_frequency == 5e9


def test_imported_cad_sizing(tmp_path):
    geo = tmp_path / "box.geo"
    geo.write_text(BOX)
    owner = g.SubGridDGTD()
    owner.add(g.GmshGeometry(geo))
    owner.add(g.DGTDMesh(preset=None, match_yee=True))
    spec = owner.make_spec()
    assert spec.mesh_sizing is None and spec.match_yee
    with pytest.raises(ValueError, match="CAD-only"):
        g.DGTDMesh(preset=None, max_size=1e-3)


@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
def test_host_ntff_checks_imported_dgtd_subgrid_without_explicit_bounds(tmp_path):
    geo = tmp_path / "box.geo"
    geo.write_text(BOX)
    region = g.SubGridDGTD(id="device")
    region.add(g.GmshGeometry(geo, length_scale=0.001))
    region.add(g.DGTDMesh(preset=None))
    scene = g.Scene()
    for obj in (
        g.Domain(p1=(0.09,) * 3),
        g.Discretisation(p1=(0.003,) * 3),
        g.TimeWindow(iterations=8),
        g.PMLThickness(thickness=4),
        g.OMPThreads(2),
        region,
        g.NTFFSurface(p1=(0.024,) * 3, p2=(0.042,) * 3, id="cut"),
        g.NTFFFrequencyTransform(surface_id="cut", id="xf", frequencies=[2e9]),
    ):
        scene.add(obj)
    with pytest.raises(ValueError, match="coupling surface of subgrid 'device'"):
        g.run(scenes=[scene], geometry_only=True, outputfile=tmp_path / "cut", log_level=40)


@pytest.mark.parametrize("owner_type", [g.DGTDDomain, g.SubGridDGTD])
@pytest.mark.parametrize("matched", [False, True, {"length_cells": 10, "pml_cells": 4, "source_clearance_cells": 2}])
def test_port_can_use_domain_or_matched_termination(tmp_path, owner_type, matched):
    geo = tmp_path / "box.geo"
    geo.write_text(BOX if owner_type is g.SubGridDGTD else BOX.replace('"yee"', '"pec"'))
    owner = owner_type()
    owner.add(g.GmshGeometry(geo))
    owner.add(g.DGTDMesh(preset=None))
    owner.add(
        g.EigenmodePort(
            port=1, p1=(36, 36, 36), p2=(48, 48, 36), direction="+", modes=1, matched=matched
        )
    )
    owner.make_spec()


@pytest.mark.parametrize("end", [1, np.inf])
@pytest.mark.parametrize("owner_type", [g.DGTDDomain, g.SubGridDGTD])
def test_region_rejects_standalone_virtual_waveguide(owner_type, end):
    region = owner_type((0, 0, 0), (1, 1, end))
    with pytest.raises(ValueError, match=r"VirtualWaveguide.*FDTD.*gprMax 5\.0.*EigenmodePort.*matched=True"):
        region.add(g.VirtualWaveguide(port=1))


@pytest.mark.parametrize("end", [1, np.inf])
def test_scene_level_virtual_waveguide_requires_fdtd(end):
    scene = g.Scene()
    scene.add(g.DGTDDomain((1, 1, end)))
    scene.add(g.TimeWindow(iterations=2))
    scene.add(g.OMPThreads(1))
    scene.add(g.VirtualWaveguide(port=1))
    with pytest.raises(ValueError, match=r"VirtualWaveguide.*FDTD.*gprMax 5\.0.*EigenmodePort.*matched=True"):
        scene.validate()


def test_closed_yee_ntff_requires_the_driven_dg_volume_inside():
    from gprMax.ntff.closures import ResolvedKSIRClosure
    from gprMax.ntff.interface import validate_ntff_source_enclosure
    from gprMax.ntff.surfaces import build_component_surface

    region = g.SubGridDGTD((0.06,) * 3, (0.09,) * 3, id="device")
    link = SimpleNamespace(lo=np.full(3, 6), hi=np.full(3, 9))
    feed = SimpleNamespace(ID="feed", amp=1)
    grid = SimpleNamespace(
        dl=(0.01,) * 3, dgtd_region=region, dgtd_geometry=SimpleNamespace(link=link), waveforms=[feed]
    )
    model = SimpleNamespace(G=grid, subgrids=[])
    closure = ResolvedKSIRClosure("closed", (), (), True, True)

    def check(lower, upper):
        surface = build_component_surface("Ez", (lower,) * 3, (upper,) * 3, grid.dl, (25,) * 3)
        grid.ntff_monitors = [
            SimpleNamespace(name="box", surfaces={"Ez": surface}, closure=closure)
        ]
        validate_ntff_source_enclosure(model, grid)

    check(12, 18)  # A passive box can be disjoint.
    region.add(
        g.VoltageSource(p1=(0.075,) * 3, polarisation="x", resistance=50, waveform_id="feed")
    )
    check(3, 12)
    with pytest.raises(ValueError, match="device"):
        check(12, 18)
    feed.amp = 0
    check(12, 18)  # A terminated port no longer drives the patch.


@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
def test_signed_domain_measured_bounds(tmp_path, monkeypatch):
    geo = tmp_path / "negative.geo"
    geo.write_text(BOX.replace("36,36,36", "-6,-6,-6").replace('"yee"', '"pec"'))
    monkeypatch.setattr(
        config, "sim_config", SimpleNamespace(em_consts=config.SimulationConfig.em_consts)
    )
    origin = (-0.010, 0.020, 0.001)
    owner = g.DGTDDomain(p1=np.subtract(origin, 0.006), p2=np.add(origin, 0.006))
    owner.add(g.GmshGeometry(geo, length_scale=0.001, origin=origin))
    owner.add(g.DGTDMesh(max_frequency=1e9, max_size=0.006, boundary_size=0.003))
    mesh = read_mesh(owner.make_spec(), materials=[Material(0, "free_space")], export=True)
    np.testing.assert_allclose(mesh["vertices"].min(axis=0), owner.p1)
    np.testing.assert_allclose(mesh["vertices"].max(axis=0), owner.p2)
    preview = tmp_path / "preview.msh"
    preview.write_bytes(mesh["msh_file"])
    local = g.DGTDDomain()
    local.add(g.GmshGeometry(preview, length_scale=0.001))
    unplaced = read_mesh(local.make_spec())
    np.testing.assert_allclose(unplaced["vertices"] + origin, mesh["vertices"])
    saved = g.DGTDDomain(owner.p1, owner.p2)
    saved.add(g.GmshGeometry(preview, length_scale=0.001, origin=origin))
    imported = read_mesh(saved.make_spec())
    for key in ("vertices", "tet", "tri", "tet_group", "tri_group", "tet_names", "tri_names"):
        np.testing.assert_array_equal(imported[key], mesh[key])
    assert json.loads(str(mesh["mesh_sizing"]))["boundary_size"] == 0.003
    wrong = g.DGTDDomain(p1=(0,) * 3, p2=(0.012,) * 3)
    wrong.add(owner.geometry)
    wrong.add(owner.mesh)
    with pytest.raises(ValueError, match="mesh bounds"):
        read_mesh(wrong.make_spec(), materials=[Material(0, "free_space")])


@pytest.mark.parametrize(
    "origin", [1, (1, 2), (1, 2, 3, 4), (0, np.nan, 0), (np.inf, 0, 0), ("a", "b", "c")]
)
def test_invalid_geometry_origin(origin):
    with pytest.raises(ValueError, match="origin"):
        g.GmshGeometry("box.geo", origin=origin)


def _run_coupled(
    tmp_path,
    drive,
    gpu=None,
    order=2,
    method="auto",
    precision="double",
    *,
    interface_matching="none",
    host_courant=0.5,
    metal=None,
    segment=False,
):
    geo = tmp_path / "dk.geo"
    geo.write_text(BOX.replace("36,36,36", "-6,-6,-6") + """
Box(2)={-4,-4,-4,8,8,8};
obs()=Boundary{Volume{2};};
Delete{ Volume{2}; }
Surface{obs()} In Volume{1};
""")
    scene = g.Scene()
    for obj in (
        g.Domain(p1=(0.09,) * 3),
        g.Discretisation(p1=(0.003,) * 3),
        g.TimeWindow(iterations=32),
        g.TimeStepStabilityFactor(f=host_courant),
        g.PMLThickness(thickness=4),
        g.OMPThreads(2),
        g.Rx(p1=(0.057, 0.042, 0.042), outputs=["Ez"]),
    ):
        scene.add(obj)
    region = g.SubGridDGTD(
        (0.036,) * 3, (0.048,) * 3, id="core", interface_matching=interface_matching
    )
    resolved = "lts-verlet" if method == "auto" else method
    if resolved == "lts-verlet":
        with geo.open("a") as cad:
            cad.write("Point(99)={2,2,2}; Point(100)={2.5,2,2}; Point{99,100} In Volume{1};\n")
    region.add(
        g.DGTDSolver(field_order=order, time_integrator=method, backend="metal" if metal else "auto")
    )
    region.add(g.GmshGeometry(geo, length_scale=0.001, origin=(0.042,) * 3))
    region.add(g.DGTDMesh("coarse", match_yee=True))
    waveform = g.Waveform(wave_type="sine", freq=2e9, amp=1, id="drive")
    native = drive != "host"
    (region if native else scene).add(waveform)
    placement = dict(p1=(0.042,) * 3, polarisation="z")
    if segment:
        placement = dict(p1=(0.042, 0.042, 0.040), p2=(0.042, 0.042, 0.044))
    if drive in ("voltage", "hard"):
        region.add(
            g.VoltageSource(
                **placement,
                resistance=0 if drive == "hard" else 500,
                waveform_id="drive",
                id="feed",
            )
        )
        signal = "ports/feed/Vtotal"
    elif drive == "line":
        region.add(g.TransmissionLine(**placement, resistance=500, waveform_id="drive"))
        signal = "tls/tl1/Vtotal"
    elif drive == "network":
        region.add(
            g.RationalNetwork(
                "load",
                conductance=0.002,
                capacitance=1e-14,
                poles=(-1e10 + 2e10j, -1e10 - 2e10j),
                residues=(1e7, 1e7),
            )
        )
        region.add(g.NetworkTerminal(**placement, network_id="load", id="feed"))
        region.add(g.NetworkExcitation("feed", "drive"))
        region.add(g.NetworkPort("feed", spectrum_limit="nyquist"))
        signal = "ports/feed/Vtotal"
    else:
        # Keep the source outside all four exterior rows of a broadband profile.
        x = 0.021 if interface_matching in BROADBAND_PROFILES else 0.024
        scene.add(g.HertzianDipole(p1=(x, 0.042, 0.042), polarisation="z", waveform_id="drive"))
        region.add(g.Rx(p1=(0.042,) * 3, outputs=["Ez"]))
        signal = "rxs/rx1/Ez"
    region.add(g.NTFFSurface(p1=(0.038,) * 3, p2=(0.046,) * 3, id="box"))
    region.add(g.NTFFFrequencyTransform(surface_id="box", id="xf", frequencies=[2e9]))
    region.add(g.NTFFFarField(theta=90, phi=0, transform_id="xf", id="broadside"))
    scene.add(region)
    device = "metal" if metal else ("cpu" if gpu is None else "gpu")
    output = tmp_path / (device + "_" + precision)
    g.run(
        scenes=[scene],
        outputfile=output,
        autotranslate=True,
        gpu=None if gpu is None else [gpu],
        metal=metal,
        cpu_precision=precision,
        gpu_precision=precision,
        hide_progress_bars=True,
        log_level=40,
    )
    with h5py.File(output.with_suffix(".h5")) as h5:
        group = h5["dgtd"]
        assert group.attrs["id"] == "core"
        assert group.attrs["coupling"] == "dgtd_subgrid"
        assert group.attrs["yee_exchange"] == "dgtd_subgrid"
        trace = "transverse-whitney" if interface_matching in BROADBAND_PROFILES else "whitney"
        assert group.attrs["yee_trace"] == trace
        assert group.attrs["interface_matching"] == interface_matching
        assert ("yee_storage" in group) == (interface_matching != "none")
        assert group.attrs["interior_flux"] == "centered"
        assert group.attrs["magnetic_space"] == "nodal"
        assert group.attrs["time_integrator"] == resolved
        assert group.attrs["integration_dt"] == group.attrs["dt"]
        if resolved == "lts-verlet":
            strides = group["element_time_stride"][:]
            # A graded mesh may skip an intermediate level.
            assert {1} < set(strides) <= {1, 2, 4, 8}
            assert group.attrs["lts_levels"] == 4
            assert group.attrs["substeps_per_half_step"] % int(strides.max()) == 0
            assert group.attrs["slow_tetrahedra"] == np.count_nonzero(strides > 1)
        np.testing.assert_array_equal(group.attrs["origin"], (0.042,) * 3)
        np.testing.assert_allclose(group["vertices"][:].min(axis=0), region.p1)
        assert group.attrs["order"] == order
        assert json.loads(group.attrs["mesh_sizing"])["preset"] == "coarse"
        received = group[signal][:]
        if native:
            attrs = group[signal].parent.attrs
            np.testing.assert_allclose(attrs["Position"], (0.042,) * 3)
            length = 0.004 if segment else c / (10 * 8e9)
            np.testing.assert_allclose(attrs["P1"], (0.042, 0.042, 0.042 - length / 2))
            np.testing.assert_allclose(attrs["P2"], (0.042, 0.042, 0.042 + length / 2))
            assert attrs["GapLength"] == pytest.approx(length)
            assert attrs["FeedFrequency"] == 8e9
            assert attrs["FeedModel"] == "square"
            assert attrs["FeedWidth"] == pytest.approx(automatic_width(8e9))
            assert attrs["FeedArea"] == pytest.approx(automatic_width(8e9)**2)
        transmitted = h5["rxs/rx1/Ez"][:]
        if metal:
            assert group.attrs["backend"] == "Metal"
            assert group.attrs["field_precision"] == "single"
            assert received.dtype == np.float32
        else:
            assert group.attrs["field_precision"] == "double"
            assert received.dtype == np.float64
        assert transmitted.dtype == (np.float32 if precision == "single" else np.float64)
        far_field = group["ntff/box/frequency/xf/far_field/broadside/fields/Etheta"][:]
        assert len(received) == 32 and np.isfinite(received).all() and np.max(abs(received)) > 0
        assert np.isfinite(transmitted).all() and np.max(abs(transmitted)) > 0
        assert np.isfinite(far_field).all() and np.max(abs(far_field)) > 0
        traces = [received, transmitted, far_field]
        if drive == "network":
            traces.append(group["ports/feed/Inetwork"][:])
        if drive == "hard":
            time = np.arange(32) * h5.attrs["dt"]
            np.testing.assert_allclose(received, np.sin(2 * np.pi * 2e9 * time), atol=1e-6 if metal else 1e-14)
            traces.append(group["ports/feed/Itotal"][:])
        return traces


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize("drive", ["host", "voltage", "hard", "line", "network"])
@pytest.mark.parametrize("method", ["auto", "verlet"])
def test_coupled_api(tmp_path, drive, method):
    _run_coupled(tmp_path, drive, method=method)


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize("drive", ["voltage", "hard", "line", "network"])
def test_coupled_segment_with_local_time_stepping(tmp_path, drive):
    _run_coupled(tmp_path, drive, segment=True)


@pytest.mark.gpu
@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize(
    "drive,order",
    [("host", 2), ("voltage", 2), ("voltage", 4), ("network", 2), ("hard", 2), ("line", 2)],
)
@pytest.mark.parametrize("method", ["verlet", "lts-verlet"])
def test_coupled_api_cuda(tmp_path, drive, order, gpu_device, method):
    cpu = _run_coupled(tmp_path, drive, order=order, method=method)
    gpu = _run_coupled(tmp_path, drive, gpu_device, order, method)
    for expected, actual in zip(cpu, gpu):
        np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=np.max(abs(expected)) * 1e-8)


def test_metal_subgrid_requires_matching_host():
    region = g.SubGridDGTD()
    region.add(g.DGTDSolver(backend="metal"))
    with pytest.raises(ValueError, match="requests metal on a cpu host"):
        region.attach(SimpleNamespace(), "cpu", ())


@pytest.mark.gpu
@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.usefixtures("metal_dgtd_device")
@pytest.mark.parametrize("method", ["verlet", "lts-verlet"])
def test_coupled_api_metal(tmp_path, method, monkeypatch):
    """Compare raw DG and Yee traces and the complex DG far field at full Courant."""
    if method == "verlet":
        # Exercise direct dispatch as well as indirect replay on this tiny mesh.
        monkeypatch.setattr("gprMax.dgtd.metal._INDIRECT_NODE_LIMIT", 0)
    options = dict(method=method, interface_matching="broadband-phase", host_courant=1.0)
    cpu = _run_coupled(tmp_path, "host", **options)
    metal = _run_coupled(tmp_path, "host", metal=True, precision="single", **options)
    for expected, actual in zip(cpu, metal):
        # Both the fine steps and the exchange round to float32. Allow for
        # accumulated error near zero crossings relative to each signal's peak.
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5 * np.max(abs(expected)))


@pytest.mark.gpu
@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.usefixtures("metal_dgtd_device")
def test_metal_curved_conductive_sphere(tmp_path):
    """Exercise the curved lift and material midpoint solve with automatic backend selection."""
    from examples.dgtd_subgrid.dielectric_sphere.dgtd_sphere import scene

    traces = []
    for backend, device in (("OpenMP", {}), ("Metal", {"metal": True})):
        model = scene(order=1, mesh_frequency=None, geometry_order=2, conductivity=0.005)
        # Stop after the first transmitted pulse reaches the exterior probe.
        next(o for o in model.single_use_objects if isinstance(o, g.TimeWindow)).iterations = 40
        g.run(
            scenes=[model],
            outputfile=tmp_path / backend,
            cpu_precision="double",
            hide_progress_bars=True,
            log_level=40,
            **device,
        )
        with h5py.File(tmp_path / f"{backend}.h5") as h5:
            group = h5["dgtd"]
            assert group.attrs["backend"] == backend
            assert 0 < group.attrs["curved_tetrahedra"] < group.attrs["tetrahedra"]
            traces.append((group["rxs/rx1/Ez"][:], h5["rxs/rx1/Ez"][:]))
    for expected, actual in zip(*traces):
        assert np.max(abs(expected)) > 0
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5 * np.max(abs(expected)))


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize("method", ["verlet", "lts-verlet"])
@pytest.mark.parametrize("profile", ["none", "compact", *BROADBAND_PROFILES])
@pytest.mark.parametrize("backend", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_single_precision_yee_exchange(tmp_path, request, method, profile, backend):
    """Exercise both directions across a single-precision Yee interface."""
    gpu = request.getfixturevalue("gpu_device") if backend == "cuda" else None
    options = dict(method=method, interface_matching=profile, host_courant=1.0)
    reference = _run_coupled(tmp_path, "network", **options)
    mixed = _run_coupled(tmp_path, "network", gpu=gpu, precision="single", **options)
    for expected, actual in zip(reference, mixed):
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=np.max(abs(expected)) * 1e-5)

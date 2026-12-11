"""Public declarations, signed CAD and native DG outputs on each Yee host."""

import json
from importlib.util import find_spec
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import gprMax as g
import gprMax.config as config
from gprMax.materials import Material
from gprMax.dgtd.operator import read_mesh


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


def test_nonfinite_coupled_state_is_rejected():
    from gprMax.dgtd.runtime import DGTDRuntime

    state = np.zeros((1 << 20) + 1)
    runtime = SimpleNamespace(state=state)
    DGTDRuntime.validate_final_fields(runtime)
    state[-1] = np.inf
    with pytest.raises(FloatingPointError, match="coupled DGTD"):
        DGTDRuntime.validate_final_fields(runtime)


def test_huygens_filter_preserves_linear_fields_and_removes_nyquist_modes():
    from gprMax.dgtd.huygens import _yee_interpolation

    points = np.array([[2, 3, 4], [2.5, 3.125, 4.8], [3.7, 2.1, 4.]])
    ids, sample = _yee_interpolation(points, (8, 8, 8))
    nodes = np.array(np.unravel_index(ids, (8, 8, 8))).T
    np.testing.assert_allclose(sample @ np.ones(len(ids)), 1)
    np.testing.assert_allclose(sample @ nodes, points)
    for coord in nodes.T:
        np.testing.assert_allclose(sample @ (-1.)**coord, 0, atol=2e-16)


@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires the optional DGTD mesher")
@pytest.mark.parametrize("object_type", ["terminal", "ntff"])
def test_huygens_rejects_objects_in_local_absorber(tmp_path, object_type):
    dx = 0.003
    scene = g.Scene()
    for obj in (g.Domain(p1=(20 * dx,) * 3), g.Discretisation(p1=(dx,) * 3),
                g.PMLThickness(thickness=0), g.TimeWindow(iterations=2), g.OMPThreads(n=1)):
        scene.add(obj)
    region = g.SubGridDGTD((9 * dx,) * 3, (11 * dx,) * 3, coupling="huygens", is_os_sep=2, pml_separation_m=dx)
    region.add(g.PMLThickness(thickness_m=3 * dx))
    region.add(g.DGTDMesh("coarser", max_frequency=2e9, min_size=dx, max_size=2 * dx))
    if object_type == "terminal":
        region.add(g.Waveform(wave_type="sine", amp=1, freq=2e9, id="s"))
        region.add(g.VoltageSource(p1=(4.5 * dx, 10 * dx, 10 * dx), polarisation="y", resistance=50, waveform_id="s"))
        message = "port elements overlap"
    else:
        region.add(g.NTFFSurface(p1=(4.5 * dx,) * 3, p2=(12 * dx,) * 3, id="box"))
        region.add(g.NTFFFrequencyTransform("box", "f", [2e9]))
        message = "NTFF traces overlap"
    scene.add(region)
    with pytest.raises(ValueError, match=message):
        g.run(scenes=[scene], outputfile=tmp_path / "invalid", hide_progress_bars=True, log_level=40)


@pytest.mark.parametrize("integrator", ["ab3", "lts-ab3"])
def test_subgrid_integrator_selection(integrator):
    opts = dict(p1=(0.03,) * 3, p2=(0.06,) * 3)
    for coupling in ("direct", "huygens"):
        region = g.SubGridDGTD(**opts, coupling=coupling)
        region.add(g.DGTDMesh(max_frequency=3e9))
        region.add(g.DGTDSolver(time_integrator=integrator))
        if coupling == "huygens":
            with pytest.raises(ValueError, match="Huygens.*rk4"):
                region.make_spec()
        else:
            assert region.make_spec().time_integrator == integrator
            region.add(
                g.VoltageSource(
                    p1=(0.045,) * 3, polarisation="z", resistance=50, waveform_id="feed"
                )
            )
            with pytest.raises(ValueError, match="VoltageSource.*rk4"):
                region.make_spec()


def test_method_specific_subgrid_options():
    bounds = dict(p1=(0.03,) * 3, p2=(0.06,) * 3)
    direct = g.SubGridDGTD(**bounds)
    assert direct.coupling == "direct" and direct.is_os_sep is None and direct.absorber is None
    for option in ({"interface_flux": "characteristic"}, {"interface_time": "held"}, {"filter": False}):
        with pytest.raises(TypeError, match="unexpected keyword"):
            g.SubGridDGTD(**bounds, **option)
    with pytest.raises(ValueError, match="require Huygens"):
        g.SubGridDGTD(**bounds, is_os_sep=2)
    with pytest.raises(ValueError, match="inner-surface corners"):
        g.SubGridDGTD(coupling="huygens")
    for gap in (0, 1, True, 2.5):
        with pytest.raises(ValueError, match="at least two"):
            g.SubGridDGTD(**bounds, coupling="huygens", is_os_sep=gap)
    for absorber in ("upml", "none", "graded_loss"):
        with pytest.raises(ValueError, match="auto"):
            g.SubGridDGTD(**bounds, coupling="huygens", absorber=absorber)
    with pytest.raises(ValueError, match="require Huygens"):
        g.SubGridDGTD(**bounds, absorber="auto")
    region = g.SubGridDGTD(**bounds, coupling="huygens")
    assert (region.is_os_sep, region.absorber) == (2, "auto")
    wider = g.SubGridDGTD(**bounds, coupling="huygens", absorber="auto", is_os_sep=3)
    assert (wider.is_os_sep, wider.absorber) == (3, "auto")
    region.add(g.PMLThickness(thickness_m=0.012))
    with pytest.raises(ValueError, match="one local PML"):
        region.add(g.PMLThickness(thickness_m=0.010))
    with pytest.raises(TypeError, match="dgtd"):
        g.SubGridHSG(**bounds, id="fine", dgtd=region)
    with pytest.raises(ValueError):
        g.SubGridHSG(**bounds, id="fine").add(region)


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
def test_huygens_rectangular_mesh_roundtrip(tmp_path):
    spacing = np.array([0.002, 0.003, 0.004])
    inner = np.array([[9, 8, 10], [15, 17, 14]]) * spacing
    thickness = np.array([0.010, 0.012, 0.016, 0.008, 0.011, 0.014])
    for stage in ("build", "import", "missing_os", "missing_is"):
        scene = g.Scene()
        scene.add(g.Domain(p1=tuple(28 * spacing)))
        scene.add(g.Discretisation(p1=tuple(spacing)))
        scene.add(g.TimeWindow(iterations=2))
        scene.add(g.PMLThickness(thickness=3))
        scene.add(g.OMPThreads(n=2))
        # Keep the imported mesh bounds fixed while moving only one coupling surface.
        sep = 3 if stage.startswith("missing") else 2
        corners = inner + np.array([[1], [-1]]) * spacing if stage == "missing_is" else inner
        pml = thickness - np.tile(spacing, 2) if stage == "missing_os" else thickness
        region = g.SubGridDGTD(*corners, coupling="huygens", is_os_sep=sep, pml_separation_m=0.006)
        region.add(g.PMLThickness(thickness_m=pml))
        if stage == "build":
            region.add(g.DGTDMesh(preset="coarse", max_frequency=2e9, max_size=0.008))
        else:
            region.add(g.GmshGeometry(tmp_path / "build.dgtd.msh"))
        scene.add(region)
        if stage.startswith("missing"):
            label = "outer" if stage == "missing_os" else "inner"
            with pytest.raises(ValueError, match=f"Huygens {label} surface"):
                g.run(
                    scenes=[scene],
                    outputfile=tmp_path / stage,
                    geometry_only=True,
                    cpu_precision="double",
                )
            continue
        g.run(
            scenes=[scene],
            outputfile=tmp_path / stage,
            geometry_only=(stage == "build"),
            cpu_precision="double",
            hide_progress_bars=True,
        )
    with h5py.File(tmp_path / "import.h5") as handle:
        result = handle["dgtd"]
        outer = inner + np.array([[-1], [1]]) * 2 * spacing
        bounds = outer + np.array([[-1], [1]]) * (0.006 + thickness.reshape(2, 3))
        vertices = result["vertices"][:]
        np.testing.assert_allclose([vertices.min(axis=0), vertices.max(axis=0)], bounds)
        np.testing.assert_allclose(result.attrs["outer_bounds_m"], outer)
        assert result.attrs["mesh_mode"] == "imported"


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


def test_imported_cad_sizing_and_required_port_termination(tmp_path):
    geo = tmp_path / "box.geo"
    geo.write_text(BOX)
    owner = g.SubGridDGTD()
    owner.add(g.GmshGeometry(geo))
    owner.add(g.DGTDMesh(preset=None, match_yee=True))
    spec = owner.make_spec()
    assert spec.mesh_sizing is None and spec.match_yee
    with pytest.raises(ValueError, match="CAD-only"):
        g.DGTDMesh(preset=None, max_size=1e-3)

    owner.add(g.EigenmodePort(port=1, p1=(36, 36, 36), p2=(48, 48, 36), direction="+", modes=1))
    with pytest.raises(ValueError, match="VirtualWaveguide or pml_backing"):
        owner.make_spec()
    owner.add(g.VirtualWaveguide(port=1, length_cells=10, pml_cells=4, source_clearance_cells=2))
    owner.make_spec()


@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
def test_signed_domain_measured_bounds(tmp_path, monkeypatch):
    geo = tmp_path / "negative.geo"
    geo.write_text(BOX.replace("36,36,36", "-6,-6,-6").replace('"yee"', '"pec"'))
    monkeypatch.setattr(config, "sim_config", SimpleNamespace(em_consts=config.SimulationConfig.em_consts))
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


@pytest.mark.parametrize("origin", [1, (1, 2), (1, 2, 3, 4), (0, np.nan, 0), (np.inf, 0, 0), ("a", "b", "c")])
def test_invalid_geometry_origin(origin):
    with pytest.raises(ValueError, match="origin"):
        g.GmshGeometry("box.geo", origin=origin)


def _run_coupled(tmp_path, huygens, gpu=None, order=2):
    geo = tmp_path / "dk.geo"
    geo.write_text(BOX.replace("36,36,36", "-6,-6,-6"))
    scene = g.Scene()
    for obj in (
        g.Domain(p1=(0.09,) * 3),
        g.Discretisation(p1=(0.003,) * 3),
        g.TimeWindow(iterations=16),
        g.PMLThickness(thickness=4),
        g.OMPThreads(2),
    ):
        scene.add(obj)
    region = g.SubGridDGTD(
        p1=(0.036,) * 3, p2=(0.048,) * 3, id="core", coupling="huygens" if huygens else "direct",
    )
    if order != 2:
        region.add(g.DGTDSolver(field_order=order))
    if not huygens:
        region.add(g.GmshGeometry(geo, length_scale=0.001, origin=(0.042,) * 3))
    region.add(g.DGTDMesh("coarse", match_yee=not huygens))
    region.add(g.Waveform(wave_type="sine", freq=2e9, amp=1, id="drive"))
    region.add(g.VoltageSource(p1=(0.042,) * 3, polarisation="z", resistance=500, waveform_id="drive", id="feed"))
    region.add(g.NTFFSurface(p1=(0.038,) * 3, p2=(0.046,) * 3, id="box"))
    region.add(g.NTFFFrequencyTransform(surface_id="box", id="xf", frequencies=[2e9]))
    region.add(g.NTFFFarField(theta=90, phi=0, transform_id="xf", id="broadside"))
    scene.add(region)
    output = tmp_path / ("cpu" if gpu is None else "gpu")
    g.run(
        scenes=[scene],
        outputfile=output,
        autotranslate=True,
        gpu=None if gpu is None else [gpu],
        cpu_precision="double",
        gpu_precision="double",
        hide_progress_bars=True,
        log_level=40,
    )
    with h5py.File(output.with_suffix(".h5")) as h5:
        group = h5["dgtd"]
        assert group.attrs["id"] == "core"
        assert group.attrs["coupling"] == region.coupling
        if huygens:
            assert group.attrs["huygens_filter"]
            assert group.attrs["absorber"] == "auto" and group.attrs["local_absorber"] == "graded_loss"
            assert group.attrs["is_os_sep"] == 2
            np.testing.assert_allclose(group.attrs["inner_bounds_m"], (region.p1, region.p2))
            np.testing.assert_allclose(group.attrs["outer_bounds_m"], [(0.030,) * 3, (0.054,) * 3])
            assert "subgrids" not in h5
        else:
            np.testing.assert_array_equal(group.attrs["origin"], (0.042,) * 3)
            np.testing.assert_allclose(group["vertices"][:].min(axis=0), region.p1)
        assert group.attrs["order"] == order
        assert json.loads(group.attrs["mesh_sizing"])["preset"] == "coarse"
        v = group["ports/feed/Vtotal"][:]
        e = group["ntff/box/frequency/xf/far_field/broadside/fields/Etheta"][:]
        assert len(v) == 16 and np.isfinite(v).all() and np.max(abs(v)) > 0
        assert np.isfinite(e).all() and np.max(abs(e)) > 0
        return v, e


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize("huygens", [False, True])
def test_coupled_api(tmp_path, huygens):
    _run_coupled(tmp_path, huygens)


@pytest.mark.gpu
@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize("huygens,order", [(False, 2), (True, 2), (True, 4)])
def test_coupled_api_cuda(tmp_path, huygens, order, gpu_device):
    cpu = _run_coupled(tmp_path, huygens, order=order)
    gpu = _run_coupled(tmp_path, huygens, gpu_device, order)
    for expected, actual in zip(cpu, gpu):
        np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=np.max(abs(expected)) * 1e-8)

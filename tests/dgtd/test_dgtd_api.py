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


def _run_coupled(tmp_path, nested, gpu=None):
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
    region = g.SubGridDGTD(p1=(0.036,) * 3, p2=(0.048,) * 3, id="core")
    region.add(g.GmshGeometry(geo, length_scale=0.001, origin=(0.042,) * 3))
    region.add(g.DGTDMesh("coarse", match_yee=not nested))
    region.add(g.Waveform(wave_type="sine", freq=2e9, amp=1, id="drive"))
    region.add(g.VoltageSource(p1=(0.042,) * 3, polarisation="z", resistance=500, waveform_id="drive", id="feed"))
    region.add(g.NTFFSurface(p1=(0.038,) * 3, p2=(0.046,) * 3, id="box"))
    region.add(g.NTFFFrequencyTransform(surface_id="box", id="xf", frequencies=[2e9]))
    region.add(g.NTFFFarField(theta=90, phi=0, transform_id="xf", id="broadside"))
    if nested:
        host = g.SubGridHSG(p1=(0.030,) * 3, p2=(0.054,) * 3, id="fine", ratio=3)
        host.add(region)
        scene.add(host)
    else:
        scene.add(region)
    output = tmp_path / ("cpu" if gpu is None else "gpu")
    g.run(
        scenes=[scene],
        outputfile=output,
        autotranslate=True,
        subgrid=nested,
        gpu=None if gpu is None else [gpu],
        cpu_precision="double",
        gpu_precision="double",
        hide_progress_bars=True,
        log_level=40,
    )
    with h5py.File(output.with_suffix(".h5")) as h5:
        group = h5["subgrids/fine/dgtd" if nested else "dgtd"]
        assert group.attrs["id"] == "core"
        np.testing.assert_array_equal(group.attrs["origin"], (0.042,) * 3)
        np.testing.assert_allclose(group["vertices"][:].min(axis=0), region.p1)
        assert group.attrs["order"] == 2
        assert json.loads(group.attrs["mesh_sizing"])["preset"] == "coarse"
        v = group["ports/feed/Vtotal"][:]
        e = group["ntff/box/frequency/xf/far_field/broadside/fields/Etheta"][:]
        assert len(v) == (48 if nested else 16) and np.isfinite(v).all() and np.max(abs(v)) > 0
        assert np.isfinite(e).all() and np.max(abs(e)) > 0
        return v, e


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize("nested", [False, True])
def test_coupled_api(tmp_path, nested):
    _run_coupled(tmp_path, nested)


@pytest.mark.gpu
@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize("nested", [False, True])
def test_coupled_api_cuda(tmp_path, nested, gpu_device):
    cpu = _run_coupled(tmp_path, nested)
    gpu = _run_coupled(tmp_path, nested, gpu_device)
    for expected, actual in zip(cpu, gpu):
        np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=np.max(abs(expected)) * 1e-8)

"""Direct STEP-to-DG partitioning, placement and preview diagnostics."""

import json
from importlib.util import find_spec

import h5py
import numpy as np
import pytest

import gprMax as g
from examples.dgtd.step_assembly.dgtd_step import ASSEMBLY, scene
from gprMax.dgtd.operator import read_mesh

STEP = ASSEMBLY / "PROBE_FED.stp"
CSV = ASSEMBLY / "materials.csv"
cad = pytest.mark.skipif(
    not (find_spec("gmsh") and (find_spec("OCP") or find_spec("OCC"))),
    reason="Requires the dgtd and step extras",
)


def test_step_assignments_and_declarations(tmp_path):
    model = g.STEPGeometry(STEP, CSV)
    assert model.assignments()["port1"] == (None, 0)
    assert model.assignments()["PATCH"] == ("pec", 4)
    assert [obj.kwargs["id"] for obj in model.material_objects({"substrate"})] == [
        "coax_dielectric"
    ]
    region = g.DGTDDomain()
    region.add(model)
    with pytest.raises(ValueError, match="Duplicate"):
        region.add(model)
    with pytest.raises(ValueError, match="bounding corners"):
        region.make_spec()
    with pytest.raises(ValueError, match="existing"):
        g.STEPGeometry(tmp_path / "absent.step", CSV)
    with pytest.raises(ValueError, match="sheet_faces"):
        g.STEPGeometry(STEP, CSV, sheet_faces={"PATCH": "bottom"})
    with pytest.raises(ValueError, match="angles"):
        g.STEPGeometry(STEP, CSV, rotate_deg=(0, 90, np.inf))
    with pytest.raises(ValueError, match="finite coordinate"):
        g.STEPGeometry(STEP, CSV, section=True)
    with pytest.raises(ValueError, match="rotate_order"):
        g.STEPGeometry(STEP, CSV, rotate_order="xyx")
    with pytest.raises(ValueError, match="rotate_about"):
        g.STEPGeometry(STEP, CSV, rotate_about="local")


@cad
def test_two_3d_placements_share_one_tetrahedral_mesh():
    region = g.DGTDDomain((0, 0, 0), (0.052, 0.024, 0.008))
    for x in (0.012, 0.038):
        region.add(g.STEPGeometry(STEP, CSV, origin=(x, 0.012, 0.004)))
    region.add(g.DGTDMesh(preset=None, geometry_order=1))
    mesh = read_mesh(region.make_spec())
    report = json.loads(str(mesh["step_assembly"]))
    assert report["min_det_jac"] > 0 and report["elements"] == len(mesh["tet"])
    assert report["cad_measures"]["substrate"] * 1e9 == pytest.approx(2 * 199.84455913448)
    assert report["cad_measures"]["coax_dielectric"] * 1e9 == pytest.approx(2 * 15.17923322435)
    assert {part["placement"] for part in report["parts"]} == {1, 2}


@cad
def test_repeated_assembly_area_markers_and_cache(tmp_path):
    def generate(x):
        region = g.DGTDDomain((0, 0, 0), (0.052, 0.024, np.inf))
        for position in (0.012, x):
            region.add(
                g.STEPGeometry(
                    STEP, CSV, origin=(position, 0.012, 0), section=-0.000254,
                    rotate_about="bbox", rotate_order="zyx", rotate_deg=(0, 0, 90),
                    cache_dir=tmp_path,
                )
            )
        assert len(region.step_materials([])) == 2
        region.add(g.DGTDMesh(preset=None, geometry_order=1))
        return read_mesh(region.make_spec())

    mesh = generate(0.038)
    report = json.loads(mesh.step_assembly)
    assert len(report["placements"]) == 2
    markers = report["markers"]
    assert set(markers) == {"1/port1", "2/port1"}
    positions = [markers[key]["position_m"] for key in ("1/port1", "2/port1")]
    np.testing.assert_allclose(np.subtract(*positions[::-1]), [0.026, 0, 0], atol=1e-10)
    assert report["cad_measures"]["substrate"] == pytest.approx(
        2 * (0.020**2 - np.pi * 0.00145**2)
    )
    assert not mesh.step_cache_hit and generate(0.038).step_cache_hit
    assert not generate(0.039).step_cache_hit


@pytest.mark.parametrize(
    "height,kwargs,reason",
    [
        (np.inf, {}, "requires section"),
        (1, {"section": 0}, "forbids it"),
        (1, {"sheet_faces": {"SUB": "z+"}}, "opaque"),
    ],
)
def test_invalid_geometry(height, kwargs, reason):
    region = g.DGTDDomain((0, 0, 0), (1, 1, height))
    region.add(g.STEPGeometry(STEP, CSV, **kwargs))
    with pytest.raises(ValueError, match=reason):
        region.make_spec()


def run(path, mode, preview, **kwargs):
    g.run(
        scenes=[scene(mode, cache_dir=path.parent / "cache", **kwargs)],
        outputfile=path,
        geometry_only=preview,
        cpu_precision="double",
        log_level=40,
        hide_progress_bars=True,
    )
    if preview:
        return json.loads(path.with_suffix(".dgtd.step.json").read_text())


@cad
def test_inspect_without_materials():
    parts = {p["name"]: p for p in g.STEPGeometry.inspect(STEP)}
    assert parts.keys() == g.STEPGeometry(STEP, CSV).assignments().keys()
    assert parts["port1"]["marker"] == ["port", "1"]
    assert parts["PATCH"]["step_id"] == 42
    assert np.shape(parts["PATCH"]["occurrence_transform_mm"]) == (3, 4)
    np.testing.assert_allclose(
        parts["SUB"]["bounds_m"], [[-0.01, -0.01, -0.000508], [0.01, 0.01, 0]], atol=1e-8
    )


@cad
@pytest.mark.integration
def test_analytic_section_and_cached_solve(tmp_path):
    path = tmp_path / "patch"
    result = run(path, "TM", True)
    assert not result["cache_hit"]
    assert result["dimension"] == 2
    assert result["min_det_jac"] > 0
    assert result["integration_dt_s"] > 0
    assert result["geometry_order"] == 2
    # The axis is inside the substrate, cutting an annulus around a PEC pin.
    assert result["cad_measures"] == pytest.approx(
        {
            "free_space": 0.024**2 - 0.020**2,
            "substrate": 0.020**2 - np.pi * 0.00145**2,
            "coax_dielectric": np.pi * (0.00145**2 - 0.00045**2),
        }
    )
    marker = result["markers"]["port1"]
    assert (marker["kind"], marker["identifier"], marker["normal_axis"]) == ("port", "1", "z")
    np.testing.assert_allclose(marker["position_m"], [0.032, 0.034, 0.021457])
    run(path, "TM", False)
    with h5py.File(path.with_suffix(".h5")) as file:
        attrs = file["dgtd"].attrs
        assert attrs["step_cache_hit"]
        assert attrs["mesh_sha256"] == result["mesh_sha256"]
        assert "port1" not in json.loads(attrs["materials"])
        assert json.loads(attrs["step_assembly"])["markers"] == result["markers"]
    coupled = run(path, "TE", True, coupled=True)
    assert not coupled["cache_hit"]
    assert coupled["host_dt_s"] == pytest.approx(
        2 * coupled["substeps_per_half_step"] * coupled["integration_dt_s"], abs=1e-25
    )
    with h5py.File(path.with_suffix(".dgtd.vtkhdf")) as file:
        assert b"yee" in file["VTKHDF/FieldData/material_ids"][:]


@cad
@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize("sheets", [False, True])
def test_antenna_tetrahedra(tmp_path, sheets):
    path = tmp_path / "antenna"
    result = run(path, "3D", True, sheets=sheets, coupled=not sheets)
    assert result["dimension"] == 3 and result["min_det_jac"] > 0
    assert result["measure_units"] == "m^3"
    assert result["cad_measures"]["substrate"] * 1e9 == pytest.approx(199.84455913448)
    assert result["cad_measures"]["coax_dielectric"] * 1e9 == pytest.approx(15.17923322435)
    patch = next(p for p in result["parts"] if p["name"] == "PATCH")
    assert patch.get("sheet_face") == ("z-" if sheets else None)
    assert patch["material"] == "pec"
    assert patch["step_id"] == 42
    with h5py.File(path.with_suffix(".dgtd.vtkhdf")) as file:
        assert np.count_nonzero(file["VTKHDF/Types"][:] == 24) == result["elements"]
    if not sheets:
        assert result["substeps_per_half_step"] >= 1


def section(materials, **kwargs):
    region = g.DGTDDomain((0, 0, 0), (0.024, 0.024, np.inf))
    region.add(g.STEPGeometry(STEP, materials, **kwargs))
    region.add(g.DGTDMesh(preset=None, geometry_order=1))
    return read_mesh(region.make_spec())


@cad
def test_step_rotation_mapping_and_cache(tmp_path):
    mapping = {name: v[0] for name, v in g.STEPGeometry(STEP, CSV).assignments().items()}
    options = dict(section=-0.000254, origin=(0.012, 0.012, 0), cache_dir=tmp_path)
    mesh = section(mapping, rotate_deg=(0, 0, 90), **options)
    assembly = json.loads(mesh.step_assembly)
    np.testing.assert_allclose(
        assembly["markers"]["port1"]["position_m"], [0.010, 0.012, -0.002543]
    )
    assert not mesh.step_cache_hit
    assert set(mesh.tri_group) == {"coax_dielectric", "free_space", "substrate"}
    assert section(mapping, rotate_deg=(0, 0, 90), **options).step_cache_hit
    assert not section(mapping, **options).step_cache_hit
    mapping["DIE"] = "new_core"
    changed = section(mapping, **options)
    assert not changed.step_cache_hit and "new_core" in changed.tri_group


@cad
@pytest.mark.parametrize(
    "materials,cut,origin,reason",
    [
        ({"PATCH": "pec"}, -0.000254, (0.012, 0.012, 0), "Missing"),
        (CSV, 0.0, (0.012, 0.012, 0), "part boundary"),
        (CSV, -0.000254, (0.0, 0.0, 0), "outside"),
        (CSV, 0.010, (0.012, 0.012, 0), "No included"),
    ],
)
def test_unsafe_import_rejected(materials, cut, origin, reason):
    with pytest.raises(ValueError, match=reason):
        section(materials, section=cut, origin=origin)

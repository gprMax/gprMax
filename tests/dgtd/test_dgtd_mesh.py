"""Physics-controlled Gmsh sizing on CAD volumes, material interfaces, and walls."""

import json
from importlib.util import find_spec
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import gprMax
import gprMax.config as config
from gprMax.materials import Material
from gprMax.dgtd.operator import _sizing_options, read_mesh


@pytest.fixture
def media(monkeypatch):
    monkeypatch.setattr(
        config, "sim_config", SimpleNamespace(em_consts=config.SimulationConfig.em_consts)
    )
    air, glass = Material(0, "free_space"), Material(1, "glass")
    glass.er = 4
    return air, glass


def test_mesh_uses_phase_wavelength_and_field_degree(media):
    geo = Path(__file__).resolve().parents[2] / "examples/features/subgrids/dgtd_sphere.geo"
    air, glass = media
    f = 12e9
    glass.mr, glass.se, glass.sm = 2, 0.1, 3.0
    constants = config.sim_config.em_consts
    omega = 2 * np.pi * f
    eps = glass.er + glass.se / (1j * omega * constants["e0"])
    mu = glass.mr + glass.sm / (1j * omega * constants["m0"])
    wavelength = constants["c"] / (f * np.sqrt(eps * mu).real)
    for order in (1, 2, 3, 4):
        spec = gprMax.DGTDRegionSpec(geo, order=order, mesh_sizing=gprMax.DGTDMeshSizing(f))
        settings = _sizing_options(spec, media)
        record = settings["media"][glass.ID]
        assert record["wavelength_m"] == pytest.approx(wavelength)
        assert record["bulk_target_m"] == pytest.approx(wavelength * order / 10)
        assert settings["media"][air.ID]["wavelength_m"] == pytest.approx(constants["c"] / f)
    assert gprMax.DGTDMeshSizing(f, elements_per_wavelength=7).resolution(4) == 7


@pytest.mark.parametrize(
    "setting",
    [
        dict(max_frequency=0),
        dict(growth_rate=0.95),
        dict(interface_factor=np.nan),
        dict(interface_factor=1.1),
        dict(elements_per_wavelength=-3),
        dict(curvature_points=2),
    ],
)
def test_invalid_mesh_sizing(setting):
    with pytest.raises(ValueError):
        gprMax.DGTDMeshSizing(**{"max_frequency": 10e9, **setting})


TWO_BOXES = """
SetFactory("OpenCASCADE");
Box(1)={0,0,0,24,24,24}; Box(2)={24,0,0,24,24,24};
v()=BooleanFragments{Volume{1}; Delete;}{Volume{2}; Delete;};
left()=Volume In BoundingBox{-0.01,-0.01,-0.01,24.01,24.01,24.01};
right()=Volume In BoundingBox{23.99,-0.01,-0.01,48.01,24.01,24.01};
s()=CombinedBoundary{Volume{v()};};
mid()=Surface In BoundingBox{23.99,-0.01,-0.01,24.01,24.01,24.01};
Physical Volume("left")={left()}; Physical Volume("right")={right()};
Physical Surface("yee")={s()};
Mesh.MeshSizeMin=7; Mesh.MeshSizeMax=12;
"""


@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
def test_realized_material_interface_sizes_and_growth(tmp_path, media):
    geo = tmp_path / "boxes.geo"
    geo.write_text(TWO_BOXES)
    sizes = {}
    for growth in (1.18, 1.8):
        spec = gprMax.DGTDRegionSpec(
            geo,
            length_scale=1e-3,
            materials={"left": "free_space", "right": "glass"},
            mesh_sizing=gprMax.DGTDMeshSizing(8e9, growth_rate=growth),
        )
        mesh = read_mesh(spec, np.ones(3) * 1e-3, materials=media)
        report = json.loads(str(mesh["mesh_sizing"]))
        assert report["material_interface_surfaces"] == 1 and report["wall_surfaces"] == 0
        assert report["materials"]["right"]["bulk_target_m"] == pytest.approx(
            report["materials"]["left"]["bulk_target_m"] / 2
        )
        xyz = mesh["vertices"][mesh["tet"]] * 1e3
        cell = np.cbrt(np.sqrt(2) * np.abs(np.linalg.det(xyz[:, 1:] - xyz[:, :1])))
        x = xyz[:, :, 0].mean(axis=1)
        air_bulk, interface, glass_bulk = (
            np.median(cell[sel]) for sel in (x < 10, abs(x - 24) < 2, x > 38)
        )
        assert interface < glass_bulk < air_bulk
        # Compare the transition band on the air side, before either size field
        # saturates at the bulk wavelength cap.
        sizes[growth] = np.median(cell[(x > 16) & (x < 21)])
    assert sizes[1.18] < 0.9 * sizes[1.8]


@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize(
    "condition,wall_count", [("interface", 0), ("pec", 1), ("pmc", 1), ("copper", 1)]
)
def test_same_material_seam_and_tagged_wall(tmp_path, media, condition, wall_count):
    geo = tmp_path / "sheet.geo"
    geo.write_text(TWO_BOXES + 'Physical Surface("sheet")={mid()};')
    spec = gprMax.DGTDRegionSpec(
        geo,
        length_scale=1e-3,
        materials={"left": "glass", "right": "glass"},
        boundaries={"sheet": condition},
        mesh_sizing=gprMax.DGTDMeshSizing(4e9),
    )
    mesh = read_mesh(spec, np.ones(3) * 1e-3, materials=media)
    report = json.loads(str(mesh["mesh_sizing"]))
    assert report["material_interface_surfaces"] == 0 and report["wall_surfaces"] == wall_count
    tris = mesh["tri"][mesh["tri_names"][mesh["tri_group"]] == "sheet"]
    assert len(tris) > 0 and np.allclose(mesh["vertices"][tris, 0], 0.024)


@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
def test_physics_mesh_keeps_embedded_sheet_and_finer_cad_field(tmp_path, media):
    geo = tmp_path / "foil.geo"
    geo.write_text(
        """
    SetFactory("OpenCASCADE"); Box(1)={0,0,0,30,30,30};
    Rectangle(50)={9,9,18,12,12}; Surface{50} In Volume{1};
    s()=Boundary{Volume{1};}; Physical Volume("free_space")={1};
    Physical Surface("yee")={s()}; Physical Surface("foil")={50};
    Field[1]=Ball; Field[1].XCenter=8; Field[1].YCenter=8; Field[1].ZCenter=6;
    Field[1].Radius=5; Field[1].Thickness=2; Field[1].VIn=0.8; Field[1].VOut=20;
    Background Field=1; Mesh.MeshSizeFactor=1.5;
    """
    )
    spec = gprMax.DGTDRegionSpec(
        geo,
        length_scale=1e-3,
        boundaries={"foil": "copper"},
        mesh_sizing=gprMax.DGTDMeshSizing(8e9),
    )
    mesh = read_mesh(spec, np.ones(3) * 1e-3, materials=media)
    assert json.loads(str(mesh["mesh_sizing"]))["wall_surfaces"] == 1
    faces = np.sort(mesh["tet"][:, list(combinations(range(4), 3))], axis=2).reshape(-1, 3)
    unique, counts = np.unique(faces, axis=0, return_counts=True)
    interior = {tuple(row) for row in unique[counts == 2]}
    foil = mesh["tri"][mesh["tri_names"][mesh["tri_group"]] == "foil"]
    assert len(foil) and all(tuple(tri) in interior for tri in np.sort(foil, axis=1))
    xyz = mesh["vertices"][mesh["tet"]] * 1e3
    d = np.linalg.norm(xyz.mean(axis=1) - [8, 8, 6], axis=1)
    h = np.cbrt(np.sqrt(2) * abs(np.linalg.det(xyz[:, 1:] - xyz[:, :1])))
    assert np.median(h[d < 4]) < 0.5 * np.median(h[d > 15])

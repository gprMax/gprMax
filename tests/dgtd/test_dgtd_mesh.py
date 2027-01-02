"""Physics-controlled Gmsh sizing on CAD volumes, material interfaces, and walls."""

import json
from importlib.util import find_spec
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tests.dgtd.gmsh_support import run_in_gmsh

import gprMax.config as config
from gprMax.dgtd import _MeshSizing, _RegionSpec
from gprMax.dgtd.operator import _sizing_options, read_mesh
from gprMax.materials import DispersiveMaterial, Material


@pytest.fixture
def media(monkeypatch):
    monkeypatch.setattr(
        config, "sim_config", SimpleNamespace(em_consts=config.SimulationConfig.em_consts)
    )
    air, glass = Material(0, "free_space"), Material(1, "glass")
    glass.er = 4
    return air, glass


def test_mesh_uses_phase_wavelength_and_field_degree(media):
    geo = Path(__file__).parent / "fixtures/dielectric_sphere.geo"
    air, glass = media
    f = 12e9
    glass.mr, glass.se, glass.sm = 2, 0.1, 3.0
    constants = config.sim_config.em_consts
    omega = 2 * np.pi * f
    eps = glass.er + glass.se / (1j * omega * constants["e0"])
    mu = glass.mr + glass.sm / (1j * omega * constants["m0"])
    wavelength = constants["c"] / (f * np.sqrt(eps * mu).real)
    for order in (1, 2, 3, 4):
        spec = _RegionSpec(geo, order=order, mesh_sizing=_MeshSizing(f))
        settings = _sizing_options(spec, media)
        record = settings["media"][glass.ID]
        assert record["wavelength_m"] == pytest.approx(wavelength)
        assert record["bulk_target_m"] == pytest.approx(wavelength * order / 10)
        assert settings["media"][air.ID]["wavelength_m"] == pytest.approx(constants["c"] / f)
    assert _MeshSizing(f, elements_per_wavelength=7).resolution(4) == 7


def test_attenuation_bound_is_opt_in_and_resolves_amplitude_decay(media):
    air, glass = media
    constants = config.sim_config.em_consts
    f = 2e9
    # Equal electric and magnetic loss tangents give k = k0 * sqrt(er * mr) * (1 - j).
    glass.se = glass.er * 2 * np.pi * f * constants["e0"]
    glass.sm = glass.mr * 2 * np.pi * f * constants["m0"]
    wavelength = constants["c"] / (f * np.sqrt(glass.er * glass.mr))
    cad = {"solids": [("Box", {"material_id": glass.ID})]}
    spec = _RegionSpec(None, solid_cad=cad, mesh_sizing=_MeshSizing(f))
    default = _sizing_options(spec, media)["media"][glass.ID]
    assert default["bulk_target_m"] == pytest.approx(wavelength / 5)
    sizing = _MeshSizing(f, elements_per_attenuation_length=4)
    spec = _RegionSpec(None, solid_cad=cad, mesh_sizing=sizing)
    records = _sizing_options(spec, media)["media"]
    assert records[air.ID]["limiting_scale"] == "wavelength"
    assert records[air.ID]["attenuation_length_m"] is None
    assert records[glass.ID]["limiting_scale"] == "attenuation"
    assert records[glass.ID]["bulk_target_m"] == pytest.approx(wavelength / (8 * np.pi))


def test_mesh_diagnoses_undamped_poles_only_in_used_media(media):
    pole = DispersiveMaterial(2, "pole")
    pole.type, pole.poles = "lorentz", 1
    pole.tau, pole.alpha, pole.deltaer = [1e9], [0], [2]
    materials = [*media, pole]

    def size(name):
        cad = {"solids": [("Box", {"material_id": name})]}
        spec = _RegionSpec(None, solid_cad=cad, mesh_sizing=_MeshSizing(2e9))
        return _sizing_options(spec, materials)["media"]

    assert set(size("glass")) == {"free_space", "glass"}
    with pytest.raises(ValueError, match=r"'pole'.*undamped Lorentz.*1e\+09 Hz"):
        size("pole")
    with pytest.raises(ValueError, match="Unknown DGTD material.*missing"):
        size("missing")


@pytest.mark.parametrize(
    "setting",
    [
        dict(max_frequency=0),
        dict(growth_rate=0.95),
        dict(interface_factor=np.nan),
        dict(interface_factor=1.1),
        dict(elements_per_wavelength=-3),
        dict(elements_per_attenuation_length=-1),
        dict(elements_per_attenuation_length=True),
        dict(curvature_points=2),
    ],
)
def test_invalid_mesh_sizing(setting):
    with pytest.raises(ValueError):
        _MeshSizing(**{"max_frequency": 10e9, **setting})


def test_signed_physical_groups_preserve_wall_names_and_sizes(tmp_path, media):
    """Reproduce the reversed surface tags returned by Gmsh 4.11 on a box."""
    geo = tmp_path / "oriented.geo"
    geo.write_text(
        'SetFactory("OpenCASCADE"); Box(1)={0,0,0,10,10,10};\n'
        's()=Boundary{Volume{1};}; Physical Volume("free_space")={1};\n'
        'Physical Surface("wall")={s()};\n'
    )
    spec = _RegionSpec(
        geo, length_scale=1e-3, boundaries={"wall": "pec"}, mesh_sizing=_MeshSizing(4e9)
    )
    mesh = run_in_gmsh(_extract_signed_groups, geo, _sizing_options(spec, media))
    assert json.loads(str(mesh["mesh_sizing"]))["wall_surfaces"] == 6
    np.testing.assert_array_equal(mesh["tri_names"], ["wall"])
    assert len(mesh["tri"]) >= 12


def _extract_signed_groups(geo, sizing):
    import gmsh

    from gprMax.dgtd.gmsh_reader import extract

    lookup = gmsh.model.getPhysicalGroupsForEntity

    def signed_groups(dim, tag):
        groups = lookup(dim, tag)
        return -np.abs(groups) if dim == 2 and tag % 2 else groups

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(gmsh.model, "getPhysicalGroupsForEntity", signed_groups)
        return extract(geo, sizing=sizing)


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
        spec = _RegionSpec(
            geo,
            length_scale=1e-3,
            materials={"left": "free_space", "right": "glass"},
            mesh_sizing=_MeshSizing(8e9, growth_rate=growth),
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
    spec = _RegionSpec(
        geo,
        length_scale=1e-3,
        materials={"left": "glass", "right": "glass"},
        boundaries={"sheet": condition},
        mesh_sizing=_MeshSizing(4e9),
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
    spec = _RegionSpec(
        geo,
        length_scale=1e-3,
        boundaries={"foil": "copper"},
        mesh_sizing=_MeshSizing(8e9),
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


@pytest.mark.parametrize("subgrid", [False, True])
def test_equal_radius_cone_uses_cylinder_geometry(media, subgrid):
    """The equal-radius limit has the same physical group and mesh as a cylinder."""
    import gprMax as g

    ends = dict(p1=(0.003, 0.003, 0.002), p2=(0.003, 0.003, 0.004),
                material_id="glass", tag="core")
    radius = 0.001
    owner = g.SubGridDGTD if subgrid else g.DGTDDomain
    region = owner((0,) * 3, (0.006,) * 3, mesh=g.DGTDMesh(max_frequency=2e9, geometry_order=1))
    cone = g.Cone(**ends, r1=radius, r2=radius)
    region.add(cone)
    spec = region.make_spec()
    reference = owner((0,) * 3, (0.006,) * 3, mesh=region.mesh)
    reference.add(g.Cylinder(**ends, r=radius))
    assert spec.solid_cad == reference.make_spec().solid_cad
    assert spec.materials["core"] == "glass"
    assert cone.kwargs["r1"] == cone.kwargs["r2"] == radius
    if not subgrid and find_spec("gmsh") is not None:
        mesh = read_mesh(spec, materials=media)
        assert "core" in mesh["tet_names"]


@pytest.mark.parametrize("kind,params", [
    ("Cone", dict(p1=(0, 0, 0), p2=(0, 0, 1), r1=0, r2=0)),
    ("Cone", dict(p1=(0, 0, 0), p2=(0, 0, 1), r1=-1, r2=1)),
    ("Cone", dict(p1=(0, 0, 0), p2=(0, 0, 1), r1=[1], r2=[1])),
    ("Sphere", dict(p1=(0, 0, 0), r=np.nan)),
    ("Helix", dict(p1=(0, 0, 0), p2=(0, 0, 1), coil_radius=0.2, wire_radius=np.nan,
                   pitch=0, turns=1, handedness="r")),
    ("Ellipsoid", dict(p1=(0, 0, 0), xr=[1], yr=[1], zr=[1])),
    ("Ellipsoid", dict(p1=(0, 0, 0), xr=-1, yr=1, zr=1)),
    ("CylindricalSector", dict(normal="z", ctr1=0, ctr2=0, extent1=1, extent2=1,
                               r=1, start=0, end=90, tag="gap")),
])
def test_invalid_volume_geometry_fails_before_meshing(kind, params):
    import gprMax as g

    region = g.DGTDDomain((2,) * 3, mesh=g.DGTDMesh(max_frequency=1e9))
    region.add(getattr(g, kind)(**params, material_id="glass"))
    with pytest.raises(ValueError, match="radi(us|i)|semiaxes|volume material"):
        region.make_spec()


def test_tagged_sector_can_span_the_invariant_axis():
    import gprMax as g

    region = g.DGTDDomain((0, 0, 0), (1, 1, np.inf), mesh=g.DGTDMesh(max_frequency=1e9))
    region.add(g.CylindricalSector(
        normal="z", ctr1=0.5, ctr2=0.5, r=0.1, start=0, end=90,
        extent1=np.inf, extent2=np.inf, material_id="glass", tag="sample",
    ))
    assert region.make_spec(mode="TM").materials["sample"] == "glass"


@pytest.mark.parametrize("radius", [-0.001, 0, np.inf, np.nan])
def test_axial_cylinder_feed_rejects_invalid_radius(radius):
    import gprMax as g

    region = g.DGTDDomain((-0.004,) * 3, (0.004,) * 3)
    region.add(g.DGTDMesh(max_frequency=3e9, geometry_order=1))
    region.add(g.Cylinder(p1=(0, 0, 0), p2=(0, 0, 0.002), r=radius, tag="feed", material_id="free_space"))
    region.add(g.TransmissionLine(gap="feed", polarisation="z", resistance=50, waveform_id="wave"))
    with pytest.raises(ValueError, match="positive finite radius"):
        region.make_spec()


@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_axial_cylinder_feed_voltage_and_current(media, axis):
    """The impressed unit current must cross both caps and no side facet."""
    import gprMax as g
    from gprMax.dgtd.operator import DGOperator
    from gprMax.dgtd.terminal import terminal_rows

    radius, length, n = 0.001, 0.004, 16
    lo = -np.eye(3)[axis] * length / 2
    hi = -lo
    region = g.DGTDDomain((-0.004,) * 3, (0.004,) * 3)
    region.add(g.DGTDMesh(max_frequency=3e9, geometry_order=1, curvature_points=n))
    region.add(g.Cylinder(p1=hi, p2=lo, r=radius, tag="feed", material_id="free_space"))
    source = g.TransmissionLine(
        gap="feed", polarisation="xyz"[axis], resistance=50, waveform_id="wave"
    )
    region.add(source)
    spec = region.make_spec()
    mesh = read_mesh(spec, materials=media)
    op = DGOperator(mesh, spec, media, {}, 1.0, 1.0)
    cells, distance, measure, lift, beta = terminal_rows(op, source)
    area = n * radius**2 * np.sin(2 * np.pi / n) / 2
    assert distance == pytest.approx(length)
    assert beta == pytest.approx(length / area)
    assert measure.sum() == pytest.approx(-length)
    # With unit permittivity, the electric source row is -J for one ampere.
    current = -lift.toarray().reshape(op.k, op.n, 6)[cells, :, axis]
    np.testing.assert_allclose(current, 1 / area, rtol=1e-12)
    tet = mesh["tet"][cells]
    facets = tet[:, list(combinations(range(4), 3))].reshape(-1, 3)
    faces, counts = np.unique(np.sort(facets, axis=1), axis=0, return_counts=True)
    xyz = mesh["vertices"][faces[counts == 1]]
    normal = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]) / 2
    flux = np.abs(normal[:, axis]) * current[0, 0]
    ends = np.zeros(len(xyz), dtype=bool)
    for position in (lo[axis], hi[axis]):
        cap = np.all(np.isclose(xyz[:, :, axis], position), axis=1)
        assert flux[cap].sum() == pytest.approx(1.0, abs=1e-12)
        ends |= cap
    assert flux[~ends].sum() < 1e-12

"""Planar DGTD topology, geometry order, feature sizing and mesh publication."""

from dataclasses import replace
from importlib.util import find_spec
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import gprMax as g
import gprMax.config as config
from gprMax.dgtd import _RegionSpec
from gprMax.dgtd.mesh2d import read_mesh_2d, write_mesh_2d, write_preview_2d
from gprMax.materials import Material
from gprMax.mode2d import mode2d_geometry

pytestmark = pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")


@pytest.fixture
def media(monkeypatch):
    monkeypatch.setattr(
        config, "sim_config", SimpleNamespace(em_consts=config.SimulationConfig.em_consts)
    )
    air, soil = Material(0, "free_space"), Material(1, "soil")
    soil.er = 4
    return air, soil


def _area(mesh):
    coordinates = mesh.points[mesh.tri]
    return np.linalg.det(coordinates[:, 1:] - coordinates[:, :1]) / 2


@pytest.mark.parametrize("axis", range(3))
def test_planar_ellipse_and_sector(media, axis):
    axes = [i for i in range(3) if i != axis]
    hi, center = np.ones(3), np.full(3, 0.5)
    hi[axis] = center[axis] = np.inf
    center[axes[0]] = 0.25
    domain = g.DGTDDomain((0, 0, 0), hi)
    domain.add(g.DGTDMesh(max_frequency=1e8, max_size=0.02, geometry_order=2))
    domain.add(g.Ellipsoid(p1=center, xr=0.08, yr=0.14, zr=0.1, material_id="soil"))
    domain.add(g.CylindricalSector(
        normal="xyz"[axis], ctr1=0.75, ctr2=0.5, start=90, end=180, r=0.12,
        extent1=0, extent2=np.inf, material_id="pec",
    ))
    mesh = read_mesh_2d(domain.make_spec(mode="TM"), materials=media)
    area = _area(mesh)
    assert area.sum() == pytest.approx(1 - np.pi * 0.12**2 / 2, abs=2e-4)
    semiaxes = np.array([0.08, 0.14, 0.1])[axes]
    assert area[mesh.tri_group == "soil"].sum() == pytest.approx(np.pi * semiaxes.prod(), rel=0.012)


@pytest.mark.parametrize("axis, degree", [(0, 1), (1, 2), (2, 3)])
def test_ordered_native_regions_and_opaque_disk(media, axis, degree, tmp_path):
    def xyz(u, v, w):
        return tuple(np.roll([u, v, w], axis + 1))

    lo, hi = xyz(-0.12, -0.08, 0), xyz(0.12, 0.08, np.inf)
    domain = g.DGTDDomain(p1=lo, p2=hi)
    domain.add(g.DGTDMesh(max_frequency=1e9, geometry_order=degree))
    domain.add(g.Box(p1=lo, p2=xyz(0.15, 0, np.inf), material_id="soil"))
    domain.add(
        g.Triangle(
            p1=xyz(-0.1, -0.06, np.inf),
            p2=xyz(-0.1, -0.02, np.inf),
            p3=xyz(-0.06, -0.06, np.inf),
            thickness=np.inf,
            material_id="free_space",
        )
    )
    domain.add(
        g.Cylinder(
            p1=xyz(0.05, -0.04, 0),
            p2=xyz(0.05, -0.04, np.inf),
            r=0.02,
            material_id="pmc",
        )
    )
    spec = domain.make_spec(mode="TE")
    mesh = read_mesh_2d(spec, materials=media)
    assert np.all(_area(mesh) > 0)
    assert _area(mesh)[mesh.tri_group == "free_space"].sum() == pytest.approx(
        0.24 * 0.08 + 0.04**2 / 2
    )
    assert _area(mesh).sum() == pytest.approx(0.24 * 0.16 - np.pi * 0.02**2, rel=0.002)
    assert mesh.geometry_order == degree
    assert mesh.tri_nodes.shape[1] == (degree + 1) * (degree + 2) // 2
    assert set(mesh.edge_group) == {"pec", "pmc"}
    disk = mesh.points[mesh.edge_nodes[mesh.edge_group == "pmc"]]
    np.testing.assert_allclose(np.linalg.norm(disk - (0.05, -0.04), axis=-1), 0.02, atol=1e-12)
    assert mesh.mesh_sizing["material_interface_curves"] == 4
    sizing = mesh.mesh_sizing["materials"]
    assert sizing["free_space"]["bulk_target_m"] == pytest.approx(
        2 * sizing["soil"]["bulk_target_m"]
    )

    with h5py.File(tmp_path / "mesh.h5", "w") as root:
        dg = root.create_group("dgtd")
        write_mesh_2d(dg, mesh)
        assert dg.attrs["spatial_dimension"] == 2
        assert dg.attrs["invariant_axis"] == "xyz"[axis]
        np.testing.assert_array_equal(dg["vertices"][:, axis], 0)
        np.testing.assert_array_equal(
            dg["tri_names"].asstr()[:][dg["tri_group"][:]], mesh.tri_group
        )
        np.testing.assert_array_equal(
            dg["edge_names"].asstr()[:][dg["edge_group"][:]], mesh.edge_group
        )
        if degree > 1:
            for kind, nodes in (("tri", mesh.tri_nodes), ("edge", mesh.edge_nodes)):
                saved = dg[f"{kind}{nodes.shape[1]}"]
                np.testing.assert_array_equal(saved[:], nodes)
                bary = saved.attrs["barycentric_nodes"]
                np.testing.assert_allclose(bary.sum(axis=1), 1)
                if kind == "tri":
                    np.testing.assert_allclose(bary, mesh.bary)


def test_planar_cad_placement_and_preview_round_trip(tmp_path):
    path = tmp_path / "cell.geo"
    path.write_text(
        'SetFactory("OpenCASCADE"); Rectangle(1)={0,0,0,20,10};\n'
        'Physical Surface("glass")={1}; Physical Curve("wall")={1,2,3,4};\n'
    )
    spec = _RegionSpec(
        path,
        mode=mode2d_geometry("2D TMz"),
        geometry_order=3,
        bounds=((-0.01, -0.02, 0), (0.01, -0.01, np.inf)),
        length_scale=1e-3,
        origin=(-0.01, -0.02, 0),
        materials={"glass": "soil"},
        boundaries={"wall": "pmc"},
    )
    mesh = read_mesh_2d(spec)
    assert set(mesh.tri_group) == {"soil"}
    assert set(mesh.edge_group) == {"pmc"}
    assert _area(mesh).sum() == pytest.approx(2e-4)
    preview = tmp_path / "cell.msh"
    write_preview_2d(preview, mesh, spec)
    with h5py.File(preview.with_suffix(".vtkhdf")) as vtk:
        np.testing.assert_allclose(vtk["VTKHDF/Points"][:], mesh.vertices)
        np.testing.assert_array_equal(vtk["VTKHDF/Types"][: len(mesh.tri)], 69)
        np.testing.assert_array_equal(vtk["VTKHDF/Types"][len(mesh.tri) :], 68)
    imported = replace(spec, geometry=preview, geometry_order="auto")
    other = read_mesh_2d(imported)
    assert other.geometry_order == 3
    np.testing.assert_allclose(other.points[other.tri_nodes], mesh.points[mesh.tri_nodes])
    with pytest.raises(ValueError, match="does not match element order"):
        read_mesh_2d(replace(imported, geometry_order=2))
    with pytest.raises(ValueError, match="declared DGTD plane"):
        read_mesh_2d(replace(imported, origin=(-0.01, -0.02, 1)))
    with pytest.raises(ValueError, match="Unsupported planar DGTD edge conditions"):
        read_mesh_2d(replace(imported, boundaries={}))


def test_coupled_yee_intervals_embedded_lines_and_local_targets(media):
    region = g.SubGridDGTD(p1=(0, 0, 0), p2=(0.24, 0.18, np.inf))
    region.add(g.DGTDMesh(max_frequency=2e9, match_yee=True))
    region.add(g.Plate(p1=(0.04, 0.09, 0), p2=(0.12, 0.09, np.inf), material_id="pmc"))
    spec = region.make_spec(host_mode="2D TMz")
    lines = [((0.18, 0.04), (0.18, 0.15)), ((0.04, 0.04), (0.18, 0.04))]
    spec = replace(spec, solid_cad=dict(spec.solid_cad, planes=lines))
    spacing = (0.02, 0.015, 0.02)
    coarse = read_mesh_2d(spec, dl=spacing, materials=media)
    fine = read_mesh_2d(
        spec,
        dl=spacing,
        materials=media,
        targets=(np.array([[0.07, 0.13]]), [0.002]),
    )
    for mesh in (coarse, fine):
        assert np.count_nonzero(mesh.edge_group == "yee") == 48
        plate = mesh.points[mesh.edge[mesh.edge_group == "pmc"]]
        assert np.abs(plate[:, 1, 0] - plate[:, 0, 0]).sum() == pytest.approx(0.08)
        tri = mesh.points[mesh.tri]
        for a, b in lines:
            axis = int(a[0] != b[0])
            t = 1 - axis
            on = (
                np.isclose(tri[..., axis], a[axis])
                & (tri[..., t] >= a[t] - 1e-9)
                & (tri[..., t] <= b[t] + 1e-9)
            )
            lengths = [np.ptp(row[mask, t]) for row, mask in zip(tri, on) if mask.sum() == 2]
            assert sum(lengths) == pytest.approx(2 * (b[t] - a[t]))

    def local_count(mesh):
        centres = mesh.points[mesh.tri].mean(axis=1)
        return np.count_nonzero(np.linalg.norm(centres - (0.07, 0.13), axis=1) < 0.03)

    assert local_count(fine) > 2 * local_count(coarse)


def test_coupled_preview_describes_physical_plane_and_yee_cutout(tmp_path):
    scene = g.Scene()
    scene.add(g.DomainMode(mode="TE"))
    scene.add(g.Domain(p1=(0.28, np.inf, 0.34)))
    scene.add(g.Discretisation(p1=(0.005,) * 3))
    scene.add(g.TimeWindow(time=2e-9))
    scene.add(g.OMPThreads(n=1))
    scene.add(g.PMLThickness(thickness=6))
    region = g.SubGridDGTD(p1=(0.10, 0, 0.12), p2=(0.18, np.inf, 0.22))
    region.add(g.DGTDMesh(max_frequency=2e9))
    region.add(g.Cylinder(p1=(0.14, 0, 0.17), p2=(0.14, np.inf, 0.17), r=0.015, material_id="pec"))
    scene.add(region)
    path = tmp_path / "preview"
    g.run(
        scenes=[scene], outputfile=path, geometry_only=True, hide_progress_bars=True, log_level=40
    )
    with h5py.File(path.with_suffix(".dgtd.vtkhdf")) as preview:
        data = preview["VTKHDF"]
        fields = data["FieldData"]
        np.testing.assert_array_equal(fields["invariant_axis_index"][:], [1])
        np.testing.assert_array_equal(fields["yee_grid_size"][:], [56, 2, 68])
        np.testing.assert_array_equal(fields["yee_subgrid_lower"][:], [20, 0, 24])
        np.testing.assert_array_equal(fields["yee_subgrid_upper"][:], [36, 1, 44])
        np.testing.assert_array_equal(data["Points"][:, 1], 0)
        assert set(data["CellData/CellRole"][:]) == {0, 1, 2}


def test_import_reorients_q2_and_rejects_cracked_edge(tmp_path):
    # Both cells initially traverse the common diagonal in the same direction.
    mesh_path = tmp_path / "square.msh"
    text = """$MeshFormat
2.2 0 8
$EndMeshFormat
$PhysicalNames
1
2 1 "free_space"
$EndPhysicalNames
$Nodes
10
1 0 0 0
2 1 0 0
3 1 1 0
4 0 1 0
5 0.5 0 0
6 1 0.5 0
7 0.5 0.5 0
8 0 0.5 0
9 0.5 1 0
10 0.5 0.5 0
$EndNodes
$Elements
2
1 9 2 1 1 1 2 3 5 6 7
2 9 2 1 1 1 4 3 8 9 7
$EndElements
"""
    mesh_path.write_text(text)
    spec = _RegionSpec(
        mesh_path,
        mode=mode2d_geometry("2D TMz"),
        bounds=((0, 0, 0), (1, 1, np.inf)),
    )
    mesh = read_mesh_2d(spec)
    np.testing.assert_allclose(_area(mesh), 0.5)
    np.testing.assert_allclose(mesh.points[mesh.tri_nodes], mesh.bary @ mesh.points[mesh.tri])
    assert mesh.edge_group.tolist() == ["pec"] * 4
    mesh_path.write_text(text.replace("3 8 9 7", "3 8 9 10"))
    with pytest.raises(ValueError, match="inconsistent shared edge nodes"):
        read_mesh_2d(spec)


@pytest.mark.parametrize("end", [(0.1, 0.1, 1), (0.1, 0.2, np.inf)])
def test_reject_finite_or_oblique_cylinder(media, end):
    domain = g.DGTDDomain(p1=(0, 0, 0), p2=(0.3, 0.3, np.inf))
    domain.add(g.Cylinder(p1=(0.1, 0.1, 0), p2=end, r=0.01, material_id="pec"))
    domain.add(g.DGTDMesh(max_frequency=1e9))
    with pytest.raises(ValueError, match="Cylinder.*invariant"):
        read_mesh_2d(domain.make_spec(), materials=media)

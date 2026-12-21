"""Curved Gmsh connectivity, placement, output, guide extrusion and refinement."""

from importlib.util import find_spec
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd import _RegionSpec
from gprMax.dgtd.bulk import BulkMedia
from gprMax.dgtd.geometry import geometry_basis
from gprMax.dgtd.gmsh_reader import _validate_geometry_nodes
from gprMax.dgtd.mesh_output import MeshOutput
from gprMax.dgtd.operator import DGOperator, read_mesh
from gprMax.dgtd.refinement import Z0, Pilot, _pec_triangles, edge_samples, pilot_settings
from gprMax.dgtd.virtual_guide import attach_virtual_guides
from gprMax.materials import Material

requires_gmsh = pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")


@pytest.mark.parametrize("order", [0, True, 1.5, 4, None, "quadratic"])
def test_geometry_order_validation(order):
    with pytest.raises(ValueError, match="geometry_order"):
        g.DGTDMesh(geometry_order=order)


@pytest.mark.parametrize("p,q", [(1, 1), (2, 2), (3, 3), (4, 3)])
def test_auto_geometry_and_pilot_keep_the_requested_map(p, q):
    region = g.SubGridDGTD((0,) * 3, (0.03,) * 3)
    region.add(g.DGTDMesh(max_frequency=2e9))
    region.add(g.DGTDSolver(field_order=p, mesh_refinement=True))
    assert region.make_spec().geometry_order == q
    _, pilot, settings = pilot_settings(region, 2e9)
    assert settings.field_order == 1
    assert pilot.geometry_order == q


@pytest.mark.parametrize("q", [2, 3])
def test_wavelength_resolution_bounds_mapped_stretch(q):
    # z -> z + x*y leaves the corner tetrahedron unchanged. On edge 12
    # the greatest speed along the mapped interval is sqrt(3), not sqrt(2).
    xyz = np.vstack((np.zeros(3), np.eye(3)))[None]
    nodes = geometry_basis(q).nodes @ xyz
    x, y, _ = nodes[0].T
    nodes[0, :, 2] += x * y
    op = SimpleNamespace(
        ref=geometry_basis(2),
        xyz=xyz,
        geometry_order=q,
        geometry_nodes=nodes,
        curved=SimpleNamespace(ids=np.array([0])),
    )
    bulk = BulkMedia(
        dict(tet_names=["air"], tet_group=np.array([0])),
        SimpleNamespace(materials={}),
        [Material(0, "air")],
        1,
        1,
    )
    np.testing.assert_allclose(
        bulk.wavelength_resolution(op, [0, 1, 2]), [np.inf, 2 / np.sqrt(3), 1 / np.sqrt(3)]
    )
    if q == 3:
        # The cubic bubble bows a single face. All six edges remain straight.
        bary = geometry_basis(q).nodes
        nodes[0, :, 2] = 2 * np.prod(bary[:, :3], axis=1) + bary[:, 3]
        np.testing.assert_allclose(bulk.wavelength_resolution(op, [1]), [2 / np.sqrt(3)])


@pytest.mark.parametrize("q", [2, 3])
@pytest.mark.parametrize("edge", [0, 1, 2])
def test_refinement_tracks_the_mapped_pec_edge(q, edge):
    ref = geometry_basis(q).triangle
    mesh = dict(tri_names=["pec"], tri_group=np.array([0]))
    mesh[f"tri{ref.count}"] = np.arange(ref.count)[None]
    faces = _pec_triangles(mesh, SimpleNamespace(boundaries={}))
    a, b, c = np.roll(ref.nodes, -edge, axis=1).T
    vertices = np.column_stack((b, c, a * b * (1 + (q - 2) * b)))
    # This target is on the arc but outside a 1e-3 tube around the node chords.
    t = 0.42
    center = [t, 0, t * (1 - t) * (1 + (q - 2) * t)]
    size = 0.05
    samples = edge_samples(vertices, faces, [center], [1e-3], size)
    x, y, z = samples.T
    np.testing.assert_allclose(x[[0, -1]], [0, 1])
    np.testing.assert_allclose(y, 0)
    np.testing.assert_allclose(z, x * (1 - x) * (1 + (q - 2) * x), atol=1e-14)
    assert np.linalg.norm(np.diff(samples, axis=0), axis=1).max() <= size


def _cad(path, solid):
    path.write_text(
        f'SetFactory("OpenCASCADE");\n{solid}\n'
        's()=Boundary{Volume{1};}; Physical Volume("air")={1};\n'
        'Physical Surface("pec")={s()};\n'
        "Mesh.MeshSizeMin=0.55; Mesh.MeshSizeMax=0.55;\n"
    )
    return path


@requires_gmsh
@pytest.mark.parametrize(
    "q,tet,tri,types", [(2, "tet10", "tri6", [24, 22]), (3, "tet20", "tri10", [71, 69])]
)
def test_mapped_cad_import_preview_and_hdf5(tmp_path, q, tet, tri, types):
    geo = _cad(tmp_path / "ball.geo", "Sphere(1)={0,0,0,1};")
    # The requested map is complete and follows CAD even if the input file
    # previously selected incomplete, straight high-order elements.
    with geo.open("a") as script:
        script.write("Mesh.SecondOrderIncomplete=1; Mesh.SecondOrderLinear=1;\n")
    region = g.DGTDDomain()
    origin = (0.03, -0.01, 0.002)
    region.add(g.GmshGeometry(geo, length_scale=1e-3, origin=origin))
    region.add(g.DGTDMesh(preset=None, geometry_order=q))
    region.add(g.DGTDSolver(field_order=1))
    spec = region.make_spec()
    mesh = read_mesh(spec, export=True)
    assert spec.order == 1 and spec.geometry_order == q
    ref = geometry_basis(q)
    for key, label, basis in ((tet, "tet", ref), (tri, "tri", ref.triangle)):
        np.testing.assert_array_equal(mesh[key][:, basis.nodes.argmax(0)], mesh[label])
    r = np.linalg.norm(mesh["vertices"][mesh[tri]] - origin, axis=-1)
    np.testing.assert_allclose(r, 1e-3, atol=1e-12, rtol=0)

    media = [Material(0, "air")]
    op = DGOperator(mesh, spec, media, {}, 1.0, 1.0)
    out = MeshOutput("ball", mesh, spec, op, media, {})
    out.write_preview(tmp_path / "ball.msh")
    for requested in ("auto", q):
        external = g.DGTDDomain()
        external.add(g.GmshGeometry(tmp_path / "ball.msh", length_scale=1e-3, origin=origin))
        external.add(g.DGTDSolver(field_order=1))
        external.add(g.DGTDMesh(preset=None, geometry_order=requested))
        imported = read_mesh(external.make_spec())
        for name in ("vertices", tet, tri):
            np.testing.assert_array_equal(mesh[name], imported[name])
    with pytest.raises(ValueError, match="does not match element order"):
        read_mesh(_RegionSpec(tmp_path / "ball.msh", geometry_order=1))
    with h5py.File(tmp_path / "ball.vtkhdf") as h:
        grid = h["VTKHDF"]
        counts = (len(mesh[tet]), len(mesh[tri]))
        np.testing.assert_array_equal(grid["Types"], np.repeat(types, counts))
        sizes = (ref.count, ref.triangle.count)
        np.testing.assert_array_equal(np.diff(grid["Offsets"]), np.repeat(sizes, counts))
        ids = grid["Connectivity"][:]
        np.testing.assert_array_equal(ids[: ref.count][:4], mesh["tet"][0])
        np.testing.assert_array_equal(ids[-ref.triangle.count :][:3], mesh["tri"][-1])
        np.testing.assert_array_equal(grid["Points"], mesh["vertices"])
    with h5py.File(tmp_path / "solution.h5", "w") as h:
        out.write(h)
        assert h.attrs["geometry_order"] == q and h.attrs["curved_tetrahedra"] > 0
        np.testing.assert_array_equal(h[tet].attrs["barycentric_nodes"], ref.nodes)
        np.testing.assert_array_equal(h[tri].attrs["barycentric_nodes"], ref.triangle.nodes)
        for key in (tet, tri):
            np.testing.assert_array_equal(h[key], mesh[key])

    # A P1 magnetic field equal to the first reference coordinate has a
    # spatially varying physical divergence. Compare the mapped L2 norm.
    data = np.zeros((op.k, 4, 6))
    data[:, 1, 3] = 1 / Z0
    pilot = Pilot(SimpleNamespace(indicator="divergence"), op, 1, 1.0)
    pilot.sample(data, 0)
    mapped = op.curved
    div = mapped.derivative[:, 0, :, 1]
    expected = np.einsum("ki,kij,kj->k", div, mapped.mass, div) / mapped.mass.sum((1, 2))
    np.testing.assert_allclose(pilot.accumulated[mapped.ids], expected)


@requires_gmsh
def test_import_keeps_linear_geometry_for_high_order_fields(tmp_path):
    geo = _cad(tmp_path / "box.geo", "Box(1)={0,0,0,1,1,1};")
    linear = read_mesh(_RegionSpec(geo, order=4, geometry_order=1), export=True)
    path = tmp_path / "box.msh"
    path.write_bytes(linear["msh_file"])
    external = g.DGTDDomain()
    external.add(g.GmshGeometry(path))
    external.add(g.DGTDSolver(field_order=4))
    imported = read_mesh(external.make_spec())
    assert "tet10" not in imported and "tet20" not in imported
    np.testing.assert_array_equal(linear["tet"], imported["tet"])
    external.add(g.DGTDMesh(preset=None, geometry_order=2))
    with pytest.raises(ValueError, match="does not match element order"):
        read_mesh(external.make_spec())


@requires_gmsh
@pytest.mark.parametrize("q,tet,tri", [(2, "tet10", "tri6"), (3, "tet20", "tri10")])
def test_curved_virtual_guide_conformity(tmp_path, q, tet, tri):
    geo = _cad(tmp_path / "cylinder.geo", "Cylinder(1)={0,0,0,0,0,2,1};")
    spec = _RegionSpec(geo, geometry_order=q)
    mesh = read_mesh(spec)
    wall_count = len(mesh["tri"])
    virtual = g.VirtualWaveguide(port=1, length_cells=10, pml_cells=4, source_clearance_cells=2)
    port = g.EigenmodePort(port=1, direction="+", modes=1, p1=(-1, -1, 0), p2=(1, 1, 0))
    attach_virtual_guides(mesh, spec, [port, virtual])
    assert len(mesh[tet]) == len(mesh["tet"])
    assert len(mesh[tri]) == len(mesh["tri"])
    _validate_geometry_nodes(mesh, q)
    guide = mesh["virtual_guides"][1]
    end = -guide.spacing * guide.length
    walls = mesh["vertices"][mesh[tri][wall_count:]]
    sides = walls[~np.isclose(walls[:, :, 2], end).all(1)]
    # All nodes, including side diagonals, stay on the same cylinder.
    np.testing.assert_allclose(np.linalg.norm(sides[:, :, :2], axis=-1), 1.0, atol=1e-10)
    # Replace a face-interior or edge node with a conflicting ID.
    mesh[tri][-1, 4] = len(mesh["vertices"])
    with pytest.raises(ValueError, match="Nonconforming"):
        _validate_geometry_nodes(mesh, q)


@requires_gmsh
def test_folded_quadratic_mesh_is_rejected(tmp_path):
    # All four corners have positive orientation. The node on edge 1-2
    # doubles back and reverses the Jacobian near vertex 1.
    mesh = tmp_path / "fold.msh"
    mesh.write_text(
        """$MeshFormat
2.2 0 8
$EndMeshFormat
$PhysicalNames
2
2 1 "pec"
3 2 "air"
$EndPhysicalNames
$Nodes
10
1 0 0 0
2 1 0 0
3 0 1 0
4 0 0 1
5 -0.3 0 0
6 0.5 0.5 0
7 0 0.5 0
8 0 0 0.5
9 0 0.5 0.5
10 0.5 0 0.5
$EndNodes
$Elements
5
1 9 2 1 1 1 2 3 5 6 7
2 9 2 1 1 1 2 4 5 10 8
3 9 2 1 1 1 3 4 7 9 8
4 9 2 1 1 2 3 4 6 9 10
5 11 2 2 2 1 2 3 4 5 6 7 8 9 10
$EndElements
"""
    )
    with pytest.raises(ValueError, match="Jacobian in tetrahedron"):
        read_mesh(_RegionSpec(mesh))

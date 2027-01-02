# Copyright (C) 2015-2026: The University of Edinburgh, United Kingdom
#
# This file is part of the gprMax source code base.
#
# gprMax is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# gprMax is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with gprMax. If not, see <https://www.gnu.org/licenses/>.

import csv
import json
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from gprMax.cad.voxelization import cli
from gprMax.cad.io.assignments import MaterialSeed, read_assignments
from gprMax.cad.voxelization.converter import _write_material_database
from gprMax.cad.voxelization.grouping import suggest_material_groups
from gprMax.cad.voxelization.markers import classify_marker_name, load_markers, marker_record
from gprMax.cad.io.step_metadata import StepMetadata, parse_step_entities
from gprMax.cad.voxelization.voxeliser import (
    GridSpec,
    TriangleMesh,
    compute_scene_bbox,
    resolve_sweep_axis,
    voxelise_material_grid,
    voxelise_solid_scanline,
    write_gprmax_hdf5,
)


def _thin_box_mesh():
    vertices = np.array(
        [
            [1.0, 1.0, 2.00],
            [4.0, 1.0, 2.00],
            [4.0, 4.0, 2.00],
            [1.0, 4.0, 2.00],
            [1.0, 1.0, 2.25],
            [4.0, 1.0, 2.25],
            [4.0, 4.0, 2.25],
            [1.0, 4.0, 2.25],
        ]
    )
    triangles = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ],
        dtype=np.int32,
    )
    return vertices, triangles


def _box_mesh(lower=(1.2, 1.2, 1.2), upper=(4.2, 4.2, 4.2)):
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    vertices, triangles = _thin_box_mesh()
    unit_vertices = vertices.copy()
    unit_vertices[:, 0] = (vertices[:, 0] - 1.0) / 3.0
    unit_vertices[:, 1] = (vertices[:, 1] - 1.0) / 3.0
    unit_vertices[:, 2] = (vertices[:, 2] - 2.0) / 0.25
    return lower + unit_vertices * (upper - lower), triangles


@pytest.mark.parametrize("sign", (-1, 1))
def test_scene_bbox_preserves_fine_extents_at_translated_origin(sign):
    spacing = 2.0**-10
    origin = sign * np.array((2.0**20, 2.0**19, 2.0**18))
    lower = origin + spacing * np.array((1.25, 1.25, 1.25))
    upper = origin + spacing * np.array((4.25, 6.25, 3.25))
    vertices, triangles = _box_mesh(lower, upper)

    actual_lower, actual_upper = compute_scene_bbox([TriangleMesh(vertices, triangles, 7)])

    assert actual_lower.dtype == actual_upper.dtype == np.dtype(np.float64)
    np.testing.assert_array_equal(actual_lower, lower)
    np.testing.assert_array_equal(actual_upper, upper)


@pytest.mark.parametrize("sweep_axis", ("x", "y", "z"))
def test_translated_fine_mesh_keeps_voxel_grid_and_occupancy(sweep_axis):
    # Binary-exact coordinates isolate bounding-box narrowing from ordinary
    # decimal round-off at lattice boundaries. Float32 cannot retain this box.
    spacing = 2.0**-10
    translation = np.array((2.0**20, -(2.0**19), 2.0**18))
    vertices, triangles = _box_mesh(
        spacing * np.array((1.25, 1.25, 1.25)),
        spacing * np.array((4.25, 6.25, 3.25)),
    )
    options = dict(dx=spacing, pad=2, sweep_axis=sweep_axis, preserve_thin_features=False)
    reference, reference_grid = voxelise_material_grid([TriangleMesh(vertices, triangles, 7)], **options)
    translated, translated_grid = voxelise_material_grid(
        [TriangleMesh(vertices + translation, triangles, 7)], **options
    )

    np.testing.assert_array_equal(translated_grid.nxyz, reference_grid.nxyz)
    np.testing.assert_array_equal(translated_grid.origin_world - translation, reference_grid.origin_world)
    np.testing.assert_array_equal(translated_grid.dxyz_world, reference_grid.dxyz_world)
    np.testing.assert_array_equal(translated, reference)
    np.testing.assert_array_equal(reference_grid.nxyz, (8, 10, 7))
    assert np.count_nonzero(reference == 7) == 30


@pytest.mark.parametrize("sweep_axis", ("x", "y", "z"))
@pytest.mark.parametrize("supersample", (1, 2))
@pytest.mark.parametrize("outside_side", ("lower", "upper"))
def test_cropped_mesh_component_does_not_hide_in_grid_component(sweep_axis, supersample, outside_side):
    vertices, triangles = _box_mesh()
    outside_lower = np.full(3, 1.2)
    outside_upper = np.full(3, 4.2)
    axis = "xyz".index(sweep_axis)
    outside_lower[axis], outside_upper[axis] = (-4.2, -1.2) if outside_side == "lower" else (7.2, 10.2)
    outside_vertices, outside_triangles = _box_mesh(outside_lower, outside_upper)
    # A single mesh can contain disjoint closed components. Cropping one
    # component away must not prevent the sweep from visiting the other.
    combined = TriangleMesh(
        np.concatenate((vertices, outside_vertices)),
        np.concatenate((triangles, outside_triangles + len(vertices))),
        7,
    )
    options = dict(
        dx=1.0,
        pad=0,
        bbox_world=(np.zeros(3), np.full(3, 6.0)),
        sweep_axis=sweep_axis,
        supersample=supersample,
        preserve_thin_features=False,
    )
    reference, reference_grid = voxelise_material_grid([TriangleMesh(vertices, triangles, 7)], **options)
    actual, actual_grid = voxelise_material_grid([combined], **options)

    np.testing.assert_array_equal(actual_grid.nxyz, reference_grid.nxyz)
    np.testing.assert_array_equal(actual, reference)
    assert np.count_nonzero(actual == 7) == 27


def test_thin_closed_solid_is_preserved_when_between_slice_centres():
    vertices, triangles = _thin_box_mesh()
    absent = voxelise_solid_scanline(
        vertices,
        triangles,
        (6, 6, 6),
        preserve_thin_features=False,
    )
    preserved = voxelise_solid_scanline(
        vertices,
        triangles,
        (6, 6, 6),
        preserve_thin_features=True,
    )

    assert not absent.any()
    assert preserved.any()
    assert np.count_nonzero(preserved[:, :, 2]) > 0
    assert np.count_nonzero(preserved[:, :, :2]) == 0
    assert np.count_nonzero(preserved[:, :, 3:]) == 0


@pytest.mark.parametrize("top", (2.5, 2.5 + 1e-15, 2.5 - 1e-15, 2.5 + 5e-8))
@pytest.mark.parametrize("sweep_axis", ("x", "y", "z"))
def test_a_face_on_a_slice_centre_plane_is_decided_the_same_way(top, sweep_axis):
    # A face on the plane of the cell centres was cut as its own triangle
    # edges, which the even-odd fill turned into wedges (half of this slab),
    # and within rounding of the plane it gave all of it or nothing. Now a
    # centre on (or within rounding of) a top face is outside, as on the
    # scanline fill's upper boundaries, whichever axis is swept; a solid left
    # empty by that is kept by thin-feature preservation.
    vertices, triangles = _box_mesh(lower=(1.0, 1.0, 2.0), upper=(5.0, 4.0, top))
    sampled = voxelise_solid_scanline(
        vertices, triangles, (7, 6, 6), preserve_thin_features=False, sweep_axis=sweep_axis
    )
    kept = voxelise_solid_scanline(vertices, triangles, (7, 6, 6), sweep_axis=sweep_axis)

    assert not sampled.any()
    assert np.count_nonzero(kept[1:5, 1:4, 2]) == 12
    assert np.count_nonzero(kept) == 12


@pytest.mark.parametrize("sweep_axis", ("x", "y", "z"))
def test_a_bottom_face_on_a_slice_centre_plane_fills_its_layer(sweep_axis):
    # Closed below, open above: two solids stacked on a centre plane share no
    # cell, and the upper one takes the layer.
    vertices, triangles = _box_mesh(lower=(1.0, 1.0, 2.5), upper=(5.0, 4.0, 3.25))
    mask = voxelise_solid_scanline(
        vertices, triangles, (7, 6, 6), preserve_thin_features=False, sweep_axis=sweep_axis
    )

    assert np.count_nonzero(mask[1:5, 1:4, 2]) == 12
    assert np.count_nonzero(mask) == 12


@pytest.mark.parametrize("pad", (0, 1, 2))
def test_thin_copper_on_slice_centres_is_independent_of_the_grid_origin(pad):
    # 35 um copper on 70 um cells: its top face lies on the centre plane, at a
    # height in voxel units that rounding leaves exact or a few ulp away,
    # depending on where the grid starts. It came out in wedges, 23 % short.
    dx = 7e-5
    vertices, triangles = _box_mesh(lower=(0.0231, 0.0, 0.0), upper=(0.0231 + 40 * dx, 20 * dx, 35e-6))
    grid, spec = voxelise_material_grid([TriangleMesh(vertices, triangles, 0)], dx=dx, pad=pad)

    assert np.count_nonzero(grid == 0) == 40 * 20
    assert np.count_nonzero(np.any(grid == 0, axis=(0, 1))) == 1


@pytest.mark.parametrize("supersample", [1, 2, 3])
def test_a_sample_on_an_oblique_face_is_classified_the_same_by_every_sweep(supersample):
    # The tetrahedron has corners and inclined faces passing through cell centres.
    vertices = np.array([[5.5, 2.5, 3.5], [5.5, 0.5, 2.5], [0.5, 3.5, 6.5], [0.5, 2.5, 2.5]])
    triangles = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]], dtype=np.int32)
    centre = vertices.mean(axis=0)
    for index, (a, b, c) in enumerate(triangles):
        if np.dot(np.cross(vertices[b] - vertices[a], vertices[c] - vertices[a]), vertices[a] - centre) < 0:
            triangles[index] = (a, c, b)
    # Check each cell against independent tetrahedral barycentric coordinates.
    cells = np.moveaxis(np.indices((8, 8, 8)), 0, -1)
    inverse = np.linalg.inv((vertices[:3] - vertices[3]).T)
    votes = np.zeros((8, 8, 8), dtype=int)
    for index in np.ndindex((supersample,) * 3):
        offsets = (np.asarray(index) + 0.5) / supersample
        sample = cells + offsets + 1e-7 / np.sqrt([1.0, 2.0, 3.0])
        weights = (sample - vertices[3]) @ inverse.T
        votes += (weights >= 0).all(axis=-1) & (weights.sum(axis=-1) <= 1)

    expected = votes > supersample**3 / 2
    for axis in "xyz":
        actual = voxelise_solid_scanline(
            vertices, triangles, (8, 8, 8), preserve_thin_features=False,
            sweep_axis=axis, supersample=supersample,
        )
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("z", [-0.5, 4.25])
def test_thin_feature_preservation_does_not_paint_an_outside_part(z):
    vertices, triangles = _box_mesh((0, 0, z), (4, 4, z + 0.25))
    assert not voxelise_solid_scanline(vertices, triangles, (4, 4, 4)).any()


@pytest.mark.parametrize("thin_axis", (0, 1, 2))
def test_thin_closed_solid_preservation_is_axis_independent(thin_axis):
    vertices, triangles = _thin_box_mesh()
    permutation = [axis for axis in range(3) if axis != 2]
    permutation.insert(thin_axis, 2)
    vertices = vertices[:, permutation]

    preserved = voxelise_solid_scanline(
        vertices,
        triangles,
        (6, 6, 6),
        preserve_thin_features=True,
        sweep_axis="z",
    )

    assert preserved.any()
    occupied_layers = np.flatnonzero(np.any(preserved, axis=tuple(axis for axis in range(3) if axis != thin_axis)))
    np.testing.assert_array_equal(occupied_layers, (2,))


def test_voxel_centre_classification_is_independent_of_sweep_axis():
    vertices, triangles = _box_mesh()
    results = {
        axis: voxelise_solid_scanline(
            vertices,
            triangles,
            (7, 7, 7),
            sweep_axis=axis,
            supersample=1,
        )
        for axis in "xyz"
    }

    np.testing.assert_array_equal(results["x"], results["y"])
    np.testing.assert_array_equal(results["x"], results["z"])
    assert resolve_sweep_axis((10, 4, 8), "auto") == "y"
    assert resolve_sweep_axis((8, 8, 8), "auto") == "z"


def test_symmetric_supersampling_is_independent_of_sweep_axis():
    vertices, triangles = _box_mesh(lower=(1.1, 1.1, 1.1), upper=(4.4, 4.4, 4.4))
    results = {
        axis: voxelise_solid_scanline(
            vertices,
            triangles,
            (7, 7, 7),
            sweep_axis=axis,
            supersample=2,
        )
        for axis in "xyz"
    }

    np.testing.assert_array_equal(results["x"], results["y"])
    np.testing.assert_array_equal(results["x"], results["z"])


@pytest.mark.parametrize("supersample", (1, 2))
def test_oblique_closed_solid_is_independent_of_sweep_axis(supersample):
    vertices = np.array(
        [
            [1.1, 3.2, 3.4],
            [5.4, 3.2, 3.4],
            [3.2, 1.0, 3.4],
            [3.2, 5.6, 3.4],
            [3.2, 3.2, 1.3],
            [3.2, 3.2, 5.2],
        ]
    )
    triangles = np.array(
        [
            [0, 2, 4],
            [2, 1, 4],
            [1, 3, 4],
            [3, 0, 4],
            [2, 0, 5],
            [1, 2, 5],
            [3, 1, 5],
            [0, 3, 5],
        ],
        dtype=np.int32,
    )
    results = {
        axis: voxelise_solid_scanline(
            vertices,
            triangles,
            (7, 7, 7),
            sweep_axis=axis,
            supersample=supersample,
        )
        for axis in "xyz"
    }

    np.testing.assert_array_equal(results["x"], results["y"])
    np.testing.assert_array_equal(results["x"], results["z"])


def test_gprmax_hdf5_schema_preserves_background(tmp_path):
    data = np.full((3, 4, 2), -1, dtype=np.int16)
    data[1, 2, 0] = 0
    grid = GridSpec(
        origin_world=np.array((-1e-3, 2e-3, 3e-3)),
        dxyz_world=np.array((1e-3, 2e-3, 3e-3)),
        nxyz=np.array(data.shape, dtype=np.int32),
    )
    path = tmp_path / "geometry.h5"
    write_gprmax_hdf5(path, data, grid)

    with h5py.File(path) as f:
        np.testing.assert_array_equal(f["data"][:], data)
        np.testing.assert_allclose(f.attrs["dx_dy_dz"], grid.dxyz_world)
        assert f["data"].dtype == np.dtype(np.int16)


def test_repeated_material_assignments_are_compacted_by_value(tmp_path):
    path = tmp_path / "materials.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            (
                "part_name",
                "include",
                "priority",
                "material_name",
                "relative_permittivity",
                "conductivity",
                "relative_permeability",
                "magnetic_loss",
            )
        )
        writer.writerow(("patch", "y", 2, "pec", 1, "inf", 1, 0))
        writer.writerow(("ground", "y", 1, "pec", 1, "inf", 1, 0))

    assignments = read_assignments(path)
    assert assignments["patch"].material == assignments["ground"].material


def test_blank_step_properties_create_an_editable_material_assignment(tmp_path):
    path = tmp_path / "materials.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            (
                "part_name",
                "include",
                "priority",
                "material_name",
                "relative_permittivity",
                "conductivity",
                "relative_permeability",
                "magnetic_loss",
            )
        )
        writer.writerow(("substrate", "y", 1, "substrate", "", "", "", ""))

    material = read_assignments(path)["substrate"].material
    assert material is not None
    assert (material.er, material.se, material.mr, material.sm) == (None, None, None, None)


def test_step_material_database_preserves_user_edits(tmp_path):
    path = tmp_path / "materials.json"
    material = MaterialSeed("substrate", 2.2, 0.0, 1.0, 0.0)
    keys = _write_material_database(path, [material])
    document = json.loads(path.read_text(encoding="utf-8"))
    document["materials"][keys[0]]["metadata"]["user_note"] = "preserve me"
    path.write_text(json.dumps(document), encoding="utf-8")

    assert _write_material_database(path, [material]) == keys
    preserved = json.loads(path.read_text(encoding="utf-8"))
    assert preserved["materials"][keys[0]]["metadata"]["user_note"] == "preserve me"


def test_step_material_database_rejects_stale_keys(tmp_path):
    path = tmp_path / "materials.json"
    _write_material_database(path, [MaterialSeed("substrate", None, None, None, None)])

    with pytest.raises(ValueError, match="material keys that do not match"):
        _write_material_database(path, [MaterialSeed("different", None, None, None, None)])


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("name", ["soil+air", "+soil", "soil+", "Hmag_a+a+b+b"])
def test_step_assignments_reject_reserved_material_names(tmp_path, grouped, name):
    path = tmp_path / "materials.csv"
    prefix = "group_id,group_confidence,similar_group,part_count,part_names," if grouped else "part_name,"
    row = "G001,exact_instance,,1,part," if grouped else "part,"
    path.write_text(
        prefix + "include,priority,material_name,relative_permittivity,conductivity,"
        "relative_permeability,magnetic_loss\n" + row + f"y,1,{name},4,0,1,0\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="reserved for automatically averaged material"):
        read_assignments(path)


def test_step_database_writer_rejects_reserved_material_name(tmp_path):
    path = tmp_path / "materials.json"
    with pytest.raises(ValueError, match="reserved for automatically averaged material"):
        _write_material_database(path, [MaterialSeed("soil+air", 4, 0, 1, 0)])

    assert not path.exists()


@pytest.mark.parametrize("field", ["name", "original_id"])
def test_step_preserved_database_rejects_reserved_material_names(tmp_path, field):
    path = tmp_path / "materials.json"
    material = MaterialSeed("soil", 4, 0, 1, 0)
    keys = _write_material_database(path, [material])
    document = json.loads(path.read_text(encoding="utf-8"))
    entry = document["materials"][keys[0]]
    (entry if field == "name" else entry["metadata"])[field] = "soil+air"
    path.write_text(json.dumps(document), encoding="utf-8")
    original = path.read_bytes()

    with pytest.raises(ValueError, match="reserved for automatically averaged material"):
        _write_material_database(path, [material])

    assert path.read_bytes() == original


def _part(name, entity_id, *, volume=1.0, area=6.0, moments=(1.0, 1.0, 1.0)):
    return SimpleNamespace(
        name=name,
        step_entity_id=entity_id,
        cad={
            "vol_m3": volume,
            "area_m2": area,
            "bbox_dims_xyz": (1.0, 1.0, 1.0),
            "principal_moments_m5": moments,
            "topology_counts": {
                "solids": 1,
                "shells": 1,
                "faces": 6,
                "edges": 12,
                "vertices": 8,
            },
        },
    )


def test_exact_grouping_combines_repeated_step_instances_only():
    parts = (_part("screw_1", 10), _part("screw_2", 10), _part("plastic_copy", 20))
    groups = suggest_material_groups(parts, mode="exact")

    repeated = next(group for group in groups if group.confidence == "exact_instance")
    assert repeated.part_names == ("screw_1", "screw_2")
    assert repeated.similar_group
    assert next(group for group in groups if group.part_names == ("plastic_copy",)).confidence == "unique"


def test_similar_grouping_is_explicit_and_uses_rotation_invariant_metrics():
    parts = (
        _part("part_a", 1, moments=(1.0, 2.0, 3.0)),
        _part("part_b", 2, volume=1.002, area=6.003, moments=(3.006, 1.002, 2.004)),
    )

    exact = suggest_material_groups(parts, mode="exact", relative_tolerance=0.01)
    similar = suggest_material_groups(parts, mode="similar", relative_tolerance=0.01)

    assert len(exact) == 2
    assert len(similar) == 1
    assert similar[0].confidence == "similar_candidate"


def test_grouped_material_csv_expands_to_per_part_assignments(tmp_path):
    path = tmp_path / "materials.csv"
    path.write_text(
        "group_id,group_confidence,similar_group,part_count,part_names,include,priority,"
        "material_name,relative_permittivity,conductivity,relative_permeability,magnetic_loss\n"
        "G001,exact_instance,S001,2,screw_1|screw_2,y,3,steel,1,1e7,1,0\n",
        encoding="utf-8",
    )

    assignments = read_assignments(path)

    assert set(assignments) == {"screw_1", "screw_2"}
    assert assignments["screw_1"] == assignments["screw_2"]
    assert assignments["screw_1"].group_confidence == "exact_instance"


def test_step_name_resolution_uses_entity_references_not_order(tmp_path):
    step_file = tmp_path / "metadata.stp"
    step_file.write_text(
        """ISO-10303-21;
DATA;
#10=MANIFOLD_SOLID_BREP('SOLID1',#11);
#20=ADVANCED_BREP_SHAPE_REPRESENTATION(
  'assembly|PATCH',
  (#10),#30);
#40=MANIFOLD_SOLID_BREP('assembly|GROUND',#41);
#50=PRODUCT('internal-id','Readable product name','',());
ENDSEC;
END-ISO-10303-21;
""",
        encoding="utf-8",
    )

    entities = parse_step_entities(step_file)
    metadata = StepMetadata(entities)
    patch = metadata.resolve_name(10)
    ground = metadata.resolve_name(40)

    assert patch is not None
    assert patch.name == "PATCH"
    assert patch.source_entity_id == 20
    assert patch.graph_distance == 1
    assert ground is not None
    assert ground.name == "GROUND"
    assert ground.source_entity_id == 40
    assert entities[50].name == "Readable product name"


def test_cad_surface_marker_coordinates_and_model_translation(tmp_path):
    assert classify_marker_name("gprmax_source_tx1") == ("source", "tx1")
    assert classify_marker_name("rx2") == ("receiver", "2")
    assert classify_marker_name("port1") == ("port", "1")
    assert classify_marker_name("substrate") is None

    part = SimpleNamespace(
        name="port1",
        uid=7,
        cad={
            "bbox_xyzxyz": (1.0, 2.0, 3.0, 5.0, 6.0, 3.0),
            "vol_m3": 0.0,
            "area_m2": 16.0,
        },
        step_entity_id=108,
        name_source="SHELL_BASED_SURFACE_MODEL",
        name_confidence="exact",
    )
    vertices = np.array(((1, 2, 3), (5, 2, 3), (5, 6, 3), (1, 6, 3)), dtype=float)
    triangles = np.array(((0, 1, 2), (0, 2, 3)), dtype=np.int32)
    record = marker_record(
        part,
        grid_origin=(0, 0, 0),
        spacing=(1, 1, 1),
        vertices=vertices,
        triangles=triangles,
    )

    assert record is not None
    assert record["kind"] == "port"
    assert record["geometry"] == "surface"
    assert record["local_position_m"] == [3.0, 4.0, 3.0]
    assert record["axis"] == "z"

    markers_file = tmp_path / "markers.json"
    markers_file.write_text(json.dumps({"markers": [record]}), encoding="utf-8")
    marker = load_markers(markers_file)["port1"]
    assert marker.model_position((10, 20, 30)) == (13.0, 24.0, 33.0)
    assert marker.model_bounds((10, 20, 30)) == (11.0, 22.0, 33.0, 15.0, 26.0, 33.0)


def test_cad_edge_marker_preserves_endpoints_length_and_axis():
    part = SimpleNamespace(
        name="gprmax_source_feed",
        uid=8,
        cad={
            "bbox_xyzxyz": (1e-3, 2e-3, 3e-3, 1e-3, 2e-3, 4e-3),
            "vol_m3": 0.0,
            "area_m2": 0.0,
        },
        step_entity_id=120,
        name_source="GEOMETRIC_SET",
        name_confidence="exact",
    )
    vertices = np.array(((1e-3, 2e-3, 4e-3), (1e-3, 2e-3, 3e-3)))
    record = marker_record(
        part,
        grid_origin=(0, 0, 0),
        spacing=(0.1e-3, 0.1e-3, 0.1e-3),
        vertices=vertices,
        triangles=np.empty((0, 3), dtype=np.int32),
    )

    assert record is not None
    assert record["kind"] == "source"
    assert record["geometry"] == "line"
    assert record["axis"] == "z"
    assert record["direction"] == [0.0, 0.0, 1.0]
    assert record["cad_endpoints_m"] == [[1e-3, 2e-3, 3e-3], [1e-3, 2e-3, 4e-3]]
    assert record["length_m"] == pytest.approx(1e-3)


def test_cli_prepare_refuses_to_overwrite_without_flag(tmp_path, monkeypatch, capsys):
    mock_part = SimpleNamespace(
        name="part1",
        uid=1,
        cad={"vol_m3": 1.0, "area_m2": 1.0, "bbox_xyzxyz": (0, 0, 0, 1, 1, 1), "bbox_dims_xyz": (1, 1, 1)},
        step_entity_id=1,
        name_source="BREP",
        name_confidence="exact",
    )
    monkeypatch.setattr(
        "gprMax.cad.voxelization.converter.inspect_step", lambda step_file, config=None: [mock_part]
    )

    step_file = tmp_path / "model.stp"
    step_file.touch()
    materials_csv = tmp_path / "materials.csv"
    materials_csv.write_text("existing", encoding="utf-8")

    with pytest.raises(SystemExit) as error:
        cli.main(["prepare", str(step_file), str(materials_csv)])

    assert error.value.code == 2
    assert "already exists" in capsys.readouterr().err
    assert materials_csv.read_text(encoding="utf-8") == "existing"


def test_cli_prepare_overwrites_with_flag(tmp_path, monkeypatch):
    mock_part = SimpleNamespace(
        name="part1",
        uid=1,
        cad={"vol_m3": 1.0, "area_m2": 1.0, "bbox_xyzxyz": (0, 0, 0, 1, 1, 1), "bbox_dims_xyz": (1, 1, 1)},
        step_entity_id=1,
        name_source="BREP",
        name_confidence="exact",
    )
    monkeypatch.setattr(
        "gprMax.cad.voxelization.converter.inspect_step", lambda step_file, config=None: [mock_part]
    )

    step_file = tmp_path / "model.stp"
    step_file.touch()
    materials_csv = tmp_path / "materials.csv"
    materials_csv.write_text("existing", encoding="utf-8")

    code = cli.main(["prepare", str(step_file), str(materials_csv), "--overwrite"])

    assert code == 0
    content = materials_csv.read_text(encoding="utf-8")
    assert content.startswith("group_id,group_confidence,similar_group,part_count,part_names,include")
    assert "part1" in content


def test_cli_inspect_missing_file_reports_clean_parser_error(tmp_path, capsys):
    nonexistent = tmp_path / "nonexistent.stp"
    with pytest.raises(SystemExit) as error:
        cli.main(["inspect", str(nonexistent)])

    assert error.value.code == 2
    assert "nonexistent.stp" in capsys.readouterr().err


def test_cli_convert_missing_file_reports_clean_parser_error(tmp_path, capsys):
    nonexistent = tmp_path / "nonexistent.stp"
    csv_file = tmp_path / "materials.csv"
    out_dir = tmp_path / "out"
    with pytest.raises(SystemExit) as error:
        cli.main(["voxelize", str(nonexistent), str(csv_file), str(out_dir)])

    assert error.value.code == 2
    assert "nonexistent.stp" in capsys.readouterr().err


@pytest.mark.parametrize(
    "subcommand,extra_positionals",
    [
        ("inspect", []),
        ("prepare", ["materials.csv"]),
        ("voxelize", ["materials.csv", "out_dir"]),
    ],
)
@pytest.mark.parametrize(
    "invalid_flags,expected_msg",
    [
        (["--pad-cells", "-1"], "pad_cells must be non-negative"),
        (["--supersample", "0"], "supersample must be at least one"),
        (["--voxel-size", "-1", "1", "1"], "voxel_size must contain three positive values"),
        (["--voxel-size", "0", "1", "1"], "voxel_size must contain three positive values"),
        (["--rotate", "nan", "0", "0"], "rotate_deg must contain three finite angles"),
        (["--rotate-order", "xxz"], "rotate_order must be an ordering of x, y and z"),
    ],
)
def test_cli_config_validation_common_options(
    tmp_path, capsys, subcommand, extra_positionals, invalid_flags, expected_msg
):
    step_file = tmp_path / "model.stp"
    positional_args = [str(step_file)] + [str(tmp_path / name) for name in extra_positionals]
    argv = [subcommand] + positional_args + invalid_flags

    with pytest.raises(SystemExit) as error:
        cli.main(argv)

    assert error.value.code == 2
    captured = capsys.readouterr()
    assert expected_msg in captured.err
    assert "Traceback" not in captured.err


@pytest.mark.parametrize(
    "tolerance_val",
    ["0", "1.0", "-0.01", "1.5"],
)
def test_cli_config_validation_prepare_group_tolerance(tmp_path, capsys, tolerance_val):
    step_file = tmp_path / "model.stp"
    materials_csv = tmp_path / "materials.csv"
    argv = ["prepare", str(step_file), str(materials_csv), "--group-tolerance", tolerance_val]

    with pytest.raises(SystemExit) as error:
        cli.main(argv)

    assert error.value.code == 2
    captured = capsys.readouterr()
    assert "grouping_relative_tolerance must be between zero and one" in captured.err
    assert "Traceback" not in captured.err


def test_cli_convert_passes_rotation_and_prints_placement(tmp_path, monkeypatch, capsys):
    received = {}

    def fake_convert_step(step_file, materials_csv, output_dir, config, *, write_vtk):
        received["config"] = config
        return SimpleNamespace(
            geometry_file=tmp_path / "out" / "geometry.h5",
            materials_file=tmp_path / "out" / "materials.json",
            markers_file=tmp_path / "out" / "markers.json",
            vtk_file=None,
            reference_geometry_cad_file=None,
            shape=(10, 20, 30),
            origin=(0.002, -0.0011000000000000001, 0.0),
            spacing=(1e-4, 1e-4, 1e-4),
        )

    monkeypatch.setattr(cli, "convert_step", fake_convert_step)
    argv = ["voxelize", "model.stp", "materials.csv", str(tmp_path / "out")]
    argv += ["--rotate", "0", "0", "30", "--rotate-about", "origin", "--rotate-order", "zyx"]

    assert cli.main(argv) == 0

    config = received["config"]
    assert config.rotate_deg == (0.0, 0.0, 30.0)
    assert config.rotate_about == "origin"
    assert config.rotate_order == "zyx"
    output = capsys.readouterr().out
    assert "origin_xyz=(0.002, -0.0011, 0) m" in output
    assert "Voxel grid upper corner: (0.003, 0.0009, 0.003) m" in output
    assert "Domain(p1, p2)" in output
    geometry_file = tmp_path / "out" / "geometry.h5"
    assert f"#geometry_objects_read: {geometry_file} materials" in output


def test_cli_rotation_defaults_leave_the_model_unrotated():
    args = cli.build_parser().parse_args(["inspect", "model.stp"])
    config = cli._config(args)

    assert config.rotate_deg == (0.0, 0.0, 0.0)
    assert config.rotate_about == "origin"
    assert config.rotate_order == "xyz"

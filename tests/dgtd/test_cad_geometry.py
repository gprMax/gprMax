"""Portable BRep geometry, SI queries and native DGTD volume/surface ownership."""

from importlib.util import find_spec
from types import SimpleNamespace

import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.feed import _contact_width
from gprMax.dgtd.operator import read_mesh
from gprMax.materials import create_built_in_materials

pytest.importorskip("OCP")
mm = 1e-3


def square(width, z=0):
    return mm * np.array([[-width, -width, z], [width, -width, z], [width, width, z], [-width, width, z]])


def test_wcs_distinguishes_points_vectors_and_aligned_axes():
    wcs = g.CADGeometry.WCS((0.003, -0.004, 0.005), normal=(2, 0, 0), u=(1, 3, 0))
    np.testing.assert_allclose(wcs.u, (0, 1, 0))
    np.testing.assert_allclose(wcs.v, (0, 0, 1))
    np.testing.assert_allclose(wcs.w, (1, 0, 0))
    positions = mm * np.array([[1, 2, 3], [4, 5, 6]])
    np.testing.assert_allclose(wcs.relative(wcs.point(positions)), positions, atol=1e-14)
    np.testing.assert_allclose(wcs.point((0.001, 0.002)), (0.003, -0.003, 0.007))
    np.testing.assert_allclose(wcs.vector(positions), positions[:, [2, 0, 1]])
    shifted = wcs.moved((0, 0, 0.002))
    np.testing.assert_allclose(shifted.origin, (0.005, -0.004, 0.005))
    np.testing.assert_allclose(wcs.moved((0, 0, 0.002), local=False).origin, (0.003, -0.004, 0.007))
    np.testing.assert_allclose(wcs.origin, (0.003, -0.004, 0.005))
    with pytest.raises(ValueError, match="parallel"):
        g.CADGeometry.WCS(normal=(1, 0, 0), u=(-2, 0, 0))
    with pytest.raises(ValueError, match="WCS axis"):
        wcs.rotated("x", 90)
    with pytest.raises(ValueError, match="right-handed"):
        wcs.from_frame(SimpleNamespace(origin=(0, 0, 0), basis=np.diag((1, 1, -1))))


def test_three_point_workplane_uses_the_positive_side_of_the_third_point():
    frame = g.CADGeometry.WCS.from_points((0.001, 0, 0), (0.001, 0, 0.002), (0.001, 0.003, -0.004))
    np.testing.assert_allclose(frame.origin, (0.001, 0, 0))
    np.testing.assert_allclose(frame.u, (0, 0, 1))
    np.testing.assert_allclose(frame.v, (0, 1, 0))
    np.testing.assert_allclose(frame.w, (-1, 0, 0))
    with pytest.raises(ValueError, match="non-collinear"):
        frame.from_points((0, 0, 0), (2, 3, 4), (-4, -6, -8))


def test_pick_imprinted_face_and_extrude_along_outward_normal():
    cad = g.CADGeometry
    frame = cad.WCS(origin=(0.021, -0.008, 0.002)).rotated("v", 60).rotated("w", 32)
    panel = cad.box((0, 0, 0), (0.010, 0.012, 0.008), material_id="core", wcs=frame)
    tab = cad.box((-0.001, 0.002, 0.001), (0.001, 0.006, 0.004), wcs=frame)
    divided = panel.imprint(tab)
    face = divided.face_at((0, 0.003, 0.002), wcs=frame)
    assert face.area / mm**2 == pytest.approx(12)
    assert face.material_id == "core"
    plane = face.workplane(u=frame.v)
    np.testing.assert_allclose(plane.origin, frame.point((0, 0.004, 0.0025)), atol=1e-14)
    np.testing.assert_allclose(plane.w, -frame.u, atol=1e-14)
    np.testing.assert_allclose(plane.u, frame.v, atol=1e-14)
    pad = face.extrude(mm, wcs=plane, material_id="pec")
    np.testing.assert_allclose(pad.centroid, frame.point((-0.0005, 0.004, 0.0025)), atol=1e-14)
    assert pad.volume / mm**3 == pytest.approx(12)
    assert pad.material_id == "pec"
    with pytest.raises(ValueError, match="Multiple CAD"):
        divided.face_at((0, 0.002, 0.003), wcs=frame)


@pytest.mark.parametrize("side,ri,ro", [("inside", 2.75, 3), ("outside", 3, 3.25), ("centered", 2.875, 3.125)])
def test_thicken_follows_the_surface_of_a_picked_cylinder(side, ri, ro):
    frame = g.CADGeometry.WCS(origin=(0.01, 0.02, -0.03)).rotated("v", 32)
    rod = g.CADGeometry.cylinder((0, 0, 0), (0, 0, 6 * mm), 3 * mm, wcs=frame, material_id="pec")
    sidewall = rod.face_at((0, 3 * mm, 2 * mm), wcs=frame)
    wall = sidewall.thicken(0.25 * mm, side=side)
    assert wall.volume / mm**3 == pytest.approx(6 * np.pi * (ro**2 - ri**2))
    np.testing.assert_allclose(wall.centroid, frame.point((0, 0, 3 * mm)), atol=1e-14)
    assert wall.material_id == "pec"
    assert sidewall.dimension == 2
    assert rod.volume / mm**3 == pytest.approx(54 * np.pi)


def test_thicken_planar_sheet_and_reject_invalid_dimensions():
    plate = g.CADGeometry.polygon(square(2), holes=[square(1)], material_id="core")
    part = plate.thicken(0.4 * mm, side="centered", material_id="pec")
    assert part.volume / mm**3 == pytest.approx(4.8)
    assert part.material_id == "pec"
    np.testing.assert_allclose(part.centroid, (0, 0, 0), atol=1e-14)
    with pytest.raises(ValueError, match="requires a sheet"):
        part.thicken(mm)
    with pytest.raises(ValueError, match="positive wall thickness"):
        plate.thicken(-mm)
    with pytest.raises(ValueError, match="wall side"):
        plate.thicken(mm, side="unknown")


def test_thicken_does_not_cross_the_axis_or_invert_a_bore():
    tube = g.CADGeometry.cylinder((0, 0, 0), (0, 0, 0.005), 0.003, inner_radius=0.001)
    tube = tube.mirrored((0, 1, 0))
    outer = tube.face_at((0, 0.003, 0.002))
    inner = tube.face_at((0, 0.001, 0.002))
    with pytest.raises(ValueError, match="collapses"):
        outer.thicken(0.004, side="inside")
    with pytest.raises(ValueError, match="collapses"):
        inner.thicken(0.0012)
    assert inner.thicken(0.0012, side="inside").volume / mm**3 == pytest.approx(5 * np.pi * (2.2**2 - 1))


def test_curved_sketch_in_a_working_plane_with_a_slot():
    cad = g.CADGeometry
    plane = cad.WCS((0.01, 0, 0.02)).rotated("u", 30)
    start = cad.Sketch((-0.003, 0)).line_to((0.003, 0))
    round_top = start.arc_to((0, 0.003), (-0.003, 0))
    triangle = start.line_to((0, 0.003))
    hole = cad.Sketch((0.0005, 0.001)).arc_to((0, 0.0015), (-0.0005, 0.001))
    plate = round_top.close(holes=[hole], wcs=plane, material_id="core")
    assert triangle.close().area / mm**2 == pytest.approx(9)
    assert plate.area / mm**2 == pytest.approx(np.pi * (3**2 - 0.5**2) / 2)
    part = plate.extrude(2 * mm, wcs=plane)
    assert part.material_id == "core"
    queries = plane.point(mm * np.array([[0, 1.25, 1], [1, 1.25, 1], [0, -1, 1]]))
    assert part.contains(queries).tolist() == [False, True, False]


def test_quadratic_spline_controls_and_interpolating_spline_are_distinct():
    start = g.CADGeometry.Sketch((0, 0))
    points = [(0.0005, 0.001), (0.001, 0)]
    quadratic = start.spline_to(points).close()
    interpolated = start.spline_to(points, interpolate=True).close()
    assert quadratic.area / mm**2 == pytest.approx(1 / 3)
    assert interpolated.area / mm**2 == pytest.approx(2 / 3)


def test_annular_profile_swept_along_an_exact_arc():
    cad = g.CADGeometry
    diagonal = 0.01 / np.sqrt(2)
    path = cad.Sketch((0, 0, 0)).arc_to((0.01 - diagonal, 0, diagonal), (0.01, 0, 0.01))
    ring = cad.disk((0, 0), 0.001, inner_radius=0.0005)
    assert ring.sweep(path).volume / mm**3 == pytest.approx(0.75 * np.pi**2 * 5)
    plane = cad.WCS((0.001, 0, 0)).rotated("v", 39)
    tube = cad.cylinder((0, 0, 0), (0, 0, 0.003), 0.001, inner_radius=0.0005, wcs=plane)
    assert tube.volume == pytest.approx(ring.area * 0.003, abs=1e-18)
    assert tube.intersect(plane.place(ring.extrude(0.003))).volume == pytest.approx(tube.volume, abs=1e-18)


def test_invalid_sketch_and_annulus():
    sketch = g.CADGeometry.Sketch((0, 0))
    with pytest.raises(ValueError, match="distinct"):
        sketch.line_to((0, 0)).close()
    with pytest.raises(ValueError, match="non-collinear"):
        sketch.arc_to((0, 0.001), (0, 0.002)).close()
    with pytest.raises(ValueError, match="interior"):
        sketch.spline_to([(0, 0.001)])
    with pytest.raises(ValueError, match="inner radius"):
        g.CADGeometry.disk((0, 0), 0.001, inner_radius=0.001)


def test_mirrored_face_keeps_the_transformed_workplane_normal():
    plate = g.CADGeometry.polygon(square(2))
    np.testing.assert_allclose(plate.mirrored((1, 0, 0)).workplane().w, (0, 0, 1))
    np.testing.assert_allclose(plate.mirrored((0, 0, 1)).workplane().w, (0, 0, -1))
    bottom = plate.extrude(0.003).face_at((0, 0, 0))
    np.testing.assert_allclose(bottom.mirrored((0, 1, 0)).workplane().w, (0, 0, -1))


def test_pick_does_not_extend_across_a_hole_or_choose_an_arbitrary_face():
    block = g.CADGeometry.box((-0.002, -0.002, 0), (0.002, 0.002, 0.004))
    bored = block.subtract(g.CADGeometry.cylinder((0, 0, -0.002), (0, 0, 0.006), 0.001))
    cap = bored.face_at((0.0015, 0, 0.004))
    assert cap.area / mm**2 == pytest.approx(16 - np.pi)
    with pytest.raises(ValueError, match="No CAD face"):
        bored.face_at((0, 0, 0.004))
    with pytest.raises(ValueError, match="Multiple CAD faces"):
        bored.face_at((0.001, 0, 0.004))
    with pytest.raises(ValueError, match="planar"):
        bored.face_at((0.001, 0, 0.002)).workplane()
    with pytest.raises(ValueError, match="face_at"):
        bored.workplane()
    with pytest.raises(ValueError, match="finite"):
        bored.face_at((0, 0, 0), tolerance=np.inf)


def test_wcs_tilted_profile_holes_and_signed_height():
    cad = g.CADGeometry
    plane = cad.WCS((0.003, -0.004, 0.005)).rotated("u", 20).rotated("w", -12)
    np.testing.assert_allclose(cad.WCS.from_frame(plane).basis, plane.basis, atol=1e-14)
    outer, hole = square(2)[:, :2], square(1)[:, :2]
    sheet = cad.polygon(outer, holes=[hole], wcs=plane, material_id="core")
    block = sheet.extrude(-0.004, wcs=plane)
    assert block.material_id == "core"
    assert block.volume / mm**3 == pytest.approx(48)
    np.testing.assert_allclose(block.centroid, plane.point((0, 0, -0.002)), atol=1e-14)
    local = cad.polygon(outer, holes=[hole]).extrude(-0.004)
    probes = plane.point(mm * np.array([[0, 0, -2], [1.5, 0, -2], [1.5, 0, 1]]))
    for shape in (block, plane.place(local)):
        assert shape.contains(probes).tolist() == [False, True, False]
    assert block.intersect(plane.place(local)).volume == pytest.approx(block.volume, abs=1e-18)


@pytest.mark.parametrize(
    "operation,args",
    [
        ("mirrored", ((1, 3, -2),)),
        ("scaled", ((1.5, 2, 0.75),)),
        ("rotated", ((1, 0, -2), 27)),
        ("translated", ((0.001, -0.002, 0.003),)),
    ],
)
def test_cad_transform_in_wcs_matches_local_transform_then_placement(operation, args):
    cad = g.CADGeometry
    plane = cad.WCS((0.013, -0.002, 0.005)).rotated((1, -2, 3), 48)
    corners = (0, -0.001, 0.001), (0.005, 0.004, 0.007)
    local = cad.box(*corners)
    placed = cad.box(*corners, wcs=plane)
    kwargs = {} if operation == "translated" else dict(origin=(0.002, 0.001, -0.003))
    expected = plane.place(getattr(local, operation)(*args, **kwargs))
    actual = getattr(placed, operation)(*args, **kwargs, wcs=plane)
    np.testing.assert_allclose(actual.bounds, expected.bounds, atol=1e-12, rtol=0)
    assert actual.intersect(expected).volume == pytest.approx(expected.volume, abs=1e-17)


def test_wcs_cylinder_revolve_sweep_and_loft():
    cad = g.CADGeometry
    frame = cad.WCS((0.012, -0.001, 0.002)).rotated("v", 90)
    ring = mm * np.array([[1, 0, 0], [2, 0, 0], [2, 0, 4], [1, 0, 4]])
    profile = cad.polygon(ring, wcs=frame)
    limits = [(0, 0, 0), (0, 0, 0.004)]
    ring = profile.revolve(limits[0], (0, 0, 1), wcs=frame)
    bore = cad.cylinder(*limits, 0.001, wcs=frame)
    filled = ring.add(bore)
    assert filled.volume / mm**3 == pytest.approx(16 * np.pi)
    first = cad.polygon(square(2), wcs=frame)
    last = cad.polygon(square(2), wcs=frame.moved(limits[1]))
    for solid in (first.sweep(limits, wcs=frame), cad.loft([first, last])):
        assert solid.volume / mm**3 == pytest.approx(64)
        np.testing.assert_allclose(solid.centroid, filled.centroid, atol=1e-12)


def test_polygon_holes_survive_placement_and_extrusion():
    plate = g.CADGeometry.polygon(square(2), holes=[square(1)], material_id="pec")
    assert plate.dimension == 2 and plate.volume == 0
    assert plate.area == pytest.approx(12e-6)
    assert plate.contains([[0, 0, 0], [0.0015, 0, 0]]).tolist() == [False, True]
    block = plate.extrude((0, 0, 0.004))
    assert block.material_id == "pec"
    assert block.volume == pytest.approx(48e-9)
    assert block.area == pytest.approx((2 * 12 + 4 * (16 + 8)) * 1e-6)
    assert block.centroid == pytest.approx((0, 0, 0.002))
    probes = mm * np.array([[0, 0, 2], [1.5, 0, 2], [1, 0, 2], [1.5, 0, 4]])
    assert block.contains(probes).tolist() == [False, True, True, True]
    assert block.contains(probes, surface=True).tolist() == [False, False, True, True]
    assert block.brep not in repr(block)
    assert block.shape() is not block.shape()
    assert block.assigned(material_ids=("x", "y", "z")).kwargs["material_ids"] == ("x", "y", "z")


def test_polygon_as_conductor_contact_limits_width_on_both_contours():
    from gprMax.cad.query import contact_width

    wall = g.CADGeometry.polygon(square(4), holes=[square(1)], material_id="pec")
    a, b = mm * np.array([[1.25, 0, 0], [1.25, 0, 1]])
    assert _contact_width([("CADGeometry", wall.kwargs)], a, b, 2, 0.01) == pytest.approx(0.0005)
    assert contact_width(wall.shape(), a, b, 2, side=0, width=0.002) == pytest.approx(0.00125)


@pytest.mark.parametrize("as_assembly", [False, True])
def test_circular_wire_contacts_bound_the_line_support(as_assembly):
    domain = g.DGTDDomain((-0.01,) * 3, (0.01,) * 3)
    domain.add(g.DGTDMesh(max_frequency=3e9))
    for i, sign in enumerate((-1, 1)):
        rod = g.cad.Cylinder((0, 0, sign * mm), (0, 0, sign * 7 * mm), 1.25 * mm, material_id="pec")
        domain.add(g.cad.Assembly().add(rod, name=f"rod_{i}") if as_assembly else rod)
    domain.add(g.Waveform(wave_type="ricker", freq=3e9, amp=1, id="pulse"))
    domain.add(g.TransmissionLine(p1=(0, 0, -mm), p2=(0, 0, mm), resistance=50, radius=0.4 * mm, waveform_id="pulse"))
    (column,) = domain.make_spec().terminal_columns
    assert column[2:] == pytest.approx((0.4 * mm, 0.9 * 1.25 * mm))


@pytest.mark.parametrize("z", [-2, 2])
def test_sheared_perforated_polygon_retains_planes_and_oriented_caps(z):
    from gprMax.cad import occ

    plate = g.CADGeometry.polygon(square(2), holes=[square(1)], material_id="core")
    part = plate.extrude((0, 0, 4 * mm))
    matrix = np.array([[1, 0.5, 0.3], [0, 1, 0.3], [0, 0, z]])
    placement = part.transformed(matrix=matrix)
    assert placement.volume / mm**3 == pytest.approx(96)
    assert placement.material_id == "core"
    inside = mm * np.array([[0, 0, 3], [1.5, 0, 3], [0, 1.5, 3]]) @ matrix.T
    assert placement.contains(inside).tolist() == [False, True, True]
    shape = placement.shape()
    normals = np.asarray([occ.plane_normal(f) for f in occ.parts(shape, "Face")])
    assert normals.shape == (10, 3)
    np.testing.assert_allclose(normals.sum(0), 0, atol=1e-10)
    mesh, triangles = placement.tessellate()
    a, b, c = mesh[triangles].transpose(1, 0, 2)
    assert np.einsum("ij,ij->", a, np.cross(b, c)) / (6 * mm**3) == pytest.approx(96)


@pytest.mark.parametrize("operation,volume", [("add", 64), ("subtract", 40), ("intersect", 8), ("imprint", 48)])
def test_boolean_inheritance_and_oriented_display(operation, volume):
    a = g.CADGeometry.box((0, 0, 0), (0.002, 0.004, 0.006), material_id="core")
    b = g.CADGeometry.box((0.001, 0.001, 0.001), (0.004, 0.003, 0.005), material_id="pec")
    result = a.boolean(operation, b)
    assert result.material_id == "core"
    assert result.volume * 1e9 == pytest.approx(volume)
    mirrored = result.transformed(matrix=np.diag([-1, 1, 1]), translation=(0, 0.003, 0))
    xyz, faces = mirrored.tessellate()
    first, second, third = xyz[faces].transpose(1, 0, 2)
    signed = np.einsum("ij,ij->", first, np.cross(second, third)) / 6
    assert signed * 1e9 == pytest.approx(volume)
    assert a.volume * 1e9 == pytest.approx(48)
    assert b.volume * 1e9 == pytest.approx(24)


def test_imprint_touching_solid_with_cavity_and_separate_piece():
    from gprMax.cad import occ

    def cube(lo, hi):
        return g.CADGeometry.box(mm * np.array(lo), mm * np.array(hi), material_id="core")

    blank = cube((0, 0, 0), (10, 10, 10))
    hollow = blank.subtract(cube((2, 2, 2), (8, 8, 8)))
    pair = hollow.add(blank.translated((0, 0, 0.020)))
    # The small end face touches the outer wall at x = 10 mm. The other
    # end lies inside the cavity and also divides the wall at x = 8 mm.
    stamp = cube((6, 3, 3), (10, 7, 7))
    result = pair.imprint(stamp)
    assert result.volume == pytest.approx(pair.volume)
    assert result.area == pytest.approx(pair.area)
    assert result.material_id == "core"
    assert len(list(occ.parts(result.shape(), "Solid"))) == 2
    assert len(list(occ.parts(result.shape(), "Face"))) == 20
    assert len(list(occ.parts(pair.shape(), "Face"))) == 18
    points = mm * np.array([(5, 5, 5), (9, 5, 5), (5, 5, 25)])
    assert result.contains(points).tolist() == [False, True, True]


def test_individual_cad_transforms_are_about_the_given_point():
    part = g.CADGeometry.box((0, 0, 0), (0.002, 0.004, 0.006), material_id="core")
    origin = (0.001, 0, 0)
    rotated = part.rotated((0, 0, 5), 90, origin=origin)
    reflected = rotated.mirrored((2, 0, 0), origin=origin)
    placed = reflected.scaled((2, 1, 0.5), origin=origin).translated((0, 0.002, 0))
    np.testing.assert_allclose(placed.centroid, (0.005, 0.002, 0.0015), atol=1e-13)
    np.testing.assert_allclose(part.centroid, (0.001, 0.002, 0.003))
    assert placed.material_id == "core"
    assert placed.volume == pytest.approx(part.volume)
    assert placed.scaled(2).volume == pytest.approx(8 * part.volume)
    with pytest.raises(ValueError, match="zero length"):
        part.mirrored((0, 0, 0))
    with pytest.raises(ValueError, match="nonsingular"):
        part.scaled((1, 2, 0))


def test_affine_transform_with_offset_pivot_and_metric_units():
    cylinder = g.CADGeometry.cylinder((0.001, 0, 0), (0.001, 0, 0.003), 0.0005)
    new = cylinder.transformed(
        matrix=np.diag([2, 1, 3]), origin=(0.001, 0, 0.001), translation=(0, -0.001, 0), material_id="metal"
    )
    assert new.material_id == "metal"
    assert new.centroid == pytest.approx((0.001, -0.001, 0.0025), abs=1e-9)
    assert new.volume / cylinder.volume == pytest.approx(6, rel=1e-6)
    assert cylinder.material_id is None


def test_sweep_revolution_and_loft():
    base = g.CADGeometry.polygon(square(1), material_id="foam")
    straight = base.sweep([(0, 0, 0), (0, 0, 0.006)])
    assert straight.volume * 1e9 == pytest.approx(24)
    taper = g.CADGeometry.loft([base, g.CADGeometry.polygon(square(2, 6))], ruled=True)
    assert taper.volume * 1e9 == pytest.approx(56)
    assert taper.material_id == straight.material_id == "foam"
    strip = g.CADGeometry.polygon(mm * np.array([[1, 0, 0], [2, 0, 0], [2, 0, 4], [1, 0, 4]]))
    bent = strip.revolve((0, 0, 0), (0, 0, 1), 90)
    assert bent.volume * 1e9 == pytest.approx(3 * np.pi)


def test_invalid_cad_inputs():
    plate = g.CADGeometry.polygon(square(1))
    with pytest.raises(ValueError, match="profile|planar|topology"):
        g.CADGeometry.polygon(mm * np.array([[0, 0, 0], [3, 0, 0], [3, 3, 1], [0, 3, 0]]))
    with pytest.raises(ValueError, match="nonzero"):
        plate.extrude((0, 0, 0))
    with pytest.raises(ValueError, match="nonsingular"):
        plate.transformed(matrix=np.zeros((3, 3)))
    with pytest.raises(ValueError, match="finite"):
        plate.contains([[0, np.nan, 0]])
    with pytest.raises(ValueError, match="contour"):
        g.CADGeometry.loft([plate, g.CADGeometry.polygon(square(2, 1), holes=[square(1, 1)])])
    with pytest.raises(ValueError, match="unexpected dimension|empty"):
        plate.subtract(plate)


@pytest.mark.parametrize("owner", [g.DGTDDomain, g.SubGridDGTD])
def test_brep_region_keeps_geometry_in_mm_and_solver_in_si(owner):
    domain = owner((0, 0, 0), (0.01,) * 3, mesh=g.DGTDMesh(max_frequency=5e9, max_size=0.002))
    solid = g.CADGeometry.box((0.001,) * 3, (0.004,) * 3, material_id="pec")
    domain.add(solid)
    spec = domain.make_spec()
    assert spec.length_scale == mm
    np.testing.assert_allclose(spec.solid_cad["bounds"], [[0] * 3, [10] * 3])
    assert spec.solid_cad["solids"][0] == ("CADGeometry", solid.kwargs)


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
def test_disconnected_pec_clipped_by_domain_and_dielectric_through_hole(monkeypatch):
    monkeypatch.setattr(g.config, "sim_config", SimpleNamespace(em_consts=g.config.SimulationConfig.em_consts))
    grid = SimpleNamespace(materials=[])
    create_built_in_materials(grid)
    g.Material(id="core", er=2, mr=1, se=0, sm=0).build(grid)
    metal = g.CADGeometry.box((-0.002,) * 3, (0.002,) * 3, material_id="pec")
    cut = g.CADGeometry.box((-0.001, -0.001, -0.003), (0.001, 0.001, 0.003))
    bracket = metal.subtract(cut)
    outside = metal.transformed(translation=(0.01, 0, 0))
    domain = g.DGTDDomain(p1=(-0.005,) * 3, p2=(0.005,) * 3)
    domain.add(g.DGTDMesh(max_frequency=5e9, geometry_order=1, max_size=0.002))
    domain.add(g.Box(p1=(-0.0005,) * 3, p2=(0.0005,) * 3, material_id="core"))
    domain.add(bracket.add(outside))
    mesh = read_mesh(domain.make_spec(), materials=grid.materials)
    cells = mesh["vertices"][mesh["tet"]] * 1000
    volumes = np.abs(np.linalg.det(cells[:, 1:] - cells[:, :1])).ravel() / 6
    materials = np.asarray(mesh["tet_names"])[mesh["tet_group"]]
    assert volumes.sum() == pytest.approx(1000 - 48)
    assert volumes[materials == "core"].sum() == pytest.approx(1)
    assert "pec" in mesh["tri_names"]


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
def test_sketch_and_inserted_pin_mesh_as_dielectric_and_pec(monkeypatch):
    from testing.other_codes.cst.geometry.native_board import trimmed_pad

    monkeypatch.setattr(g.config, "sim_config", SimpleNamespace(em_consts=g.config.SimulationConfig.em_consts))
    grid = SimpleNamespace(materials=[])
    create_built_in_materials(grid)
    g.Material(id="A", er=2, mr=1, se=0, sm=0).build(grid)
    region = g.DGTDDomain(p1=(-0.01, -0.012, -0.004), p2=(0.012, 0.008, 0.005))
    region.add(g.DGTDMesh(max_frequency=5e9, geometry_order=1, max_size=0.001))
    shapes = trimmed_pad()
    for shape in shapes.values():
        region.add(shape)
    mesh = read_mesh(region.make_spec(), materials=grid.materials)
    cells = mesh["vertices"][mesh["tet"]]
    media = np.asarray(mesh["tet_names"])[mesh["tet_group"]]
    volumes = np.abs(np.linalg.det(cells[:, 1:] - cells[:, :1])) / 6
    assert set(media) == {"A", "free_space"}
    assert volumes[media == "A"].sum() == pytest.approx(shapes["part:pad"].volume, rel=0.015, abs=0)
    assert "pec" in mesh["tri_names"]

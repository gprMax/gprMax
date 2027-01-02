"""Geometry and exchange in global metres, independent of either mesh generator."""

import matplotlib
import numpy as np
import pytest

from gprMax import cad

pytest.importorskip("OCP")
matplotlib.use("Agg")


@pytest.fixture
def block():
    return cad.Box((0, 0, 0), (0.010, 0.006, 0.004), material_id="pec")


def test_picked_edges_and_faces_keep_material(block):
    rounded = block.fillet("vertical", 0.001)
    assert rounded.volume * 1e9 == pytest.approx(240 - 4 * (4 - np.pi))
    chamfer = block.chamfer((0.010, 0.003, 0.004), 0.001)
    assert chamfer.volume * 1e9 == pytest.approx(237)
    shell = block.shell(-0.0005, openings=(0.005, 0.003, 0.004))
    assert shell.volume * 1e9 == pytest.approx(240 - 9 * 5 * 3.5)
    offset = block.offset_faces((0.005, 0.003, 0.004), 0.001)
    assert offset.volume * 1e9 == pytest.approx(300)
    hole = cad.Cylinder((0.005, 0.003, -0.001), (0.005, 0.003, 0.005), 0.001)
    healed = (block - hole).remove_faces((0.006, 0.003, 0.002))
    assert healed.volume == pytest.approx(block.volume)
    assert all(o.material_id == "pec" for o in (rounded, chamfer, shell, offset, healed))
    assert block.volume * 1e9 == pytest.approx(240)


def test_projection_and_bend(block):
    edges = block.extremal_face("z+").project_onto(block.extremal_face("z-"))
    assert sum(e.length for e in edges) == pytest.approx(0.032)
    for edge in edges:
        np.testing.assert_allclose(edge.sample()[:, 2], 0, atol=1e-13)
    # The two radii of the bent cross-section are 20 and 16 mm.
    bent = block.bend(0.020)
    assert bent.volume * 1e9 == pytest.approx(0.5 * (20**2 - 16**2) * (10 / 20) * 6)
    with pytest.raises(ValueError, match="shorter than a full turn"):
        block.bend(0.001)


def test_round_wire_bent_about_a_displaced_axis():
    radius, thickness, half_gap = 0.015, 0.00125, 0.0015
    axis = cad.WCS(origin=(-radius, 0, 0), u=(0, 1, 0), normal=(1, 0, 0))
    length = 2 * np.pi * radius - half_gap
    wire = cad.Cylinder((-length / 2, 0, 0), (length / 2, 0, 0), thickness, wcs=axis, material_id="pec")
    loop = wire.bend(radius, wcs=axis)
    assert loop.volume == pytest.approx(np.pi * thickness**2 * length, rel=1e-7)
    loop = loop.subtract(cad.Box((0, -half_gap, -0.004), (0.02, half_gap, 0.004)))
    assert loop.material_id == "pec"
    assert list(loop.contains([(0, radius, 0), (-radius, 0, 0), (radius, 0, 0)])) == [True, True, False]
    x = np.sqrt(radius**2 - half_gap**2)
    for y in (-half_gap, half_gap):
        face = loop.face_at((x, y, 0))
        np.testing.assert_allclose(np.array(face.bounds)[:, 1], y, atol=1e-10)


def test_preview_markers_and_opacity(block, tmp_path):
    plt = pytest.importorskip("matplotlib.pyplot")
    model = cad.Assembly().add(block, name="board").add_marker("port1", (0, 0, 0), (0, 0, 0.004))
    ax = model.show(opacity={"board": 0.4})
    try:
        assert len(ax.lines) == 1
        assert np.allclose(ax.collections[0].get_facecolors()[:, 3], 0.4)
        with pytest.raises(TypeError, match="map part names"):
            model.show(ax=ax, opacity=0.4)
        with pytest.raises(ValueError, match="unknown assembly part"):
            model.show(ax=ax, opacity={"missing": 1})
        with pytest.raises(ValueError, match="between 0 and 1"):
            model.show(ax=ax, opacity={"board": -1})
    finally:
        plt.close(ax.figure)
    with pytest.raises(ValueError, match="camera direction"):
        cad.save_preview(model, tmp_path / "invalid.png", camera=(0, 0, 0))
    top = cad.save_preview(model, tmp_path / "top.png", camera=(0, 0, 1))
    assert top.is_file()


@pytest.mark.parametrize("unit", ["m", "mm", "um"])
def test_stl_units_and_brep(block, tmp_path, unit):
    original = block.translate((-0.008, 0.010, 0.001))
    stl = original.write_stl(tmp_path / "block.stl", unit=unit)
    brep = original.write_brep(tmp_path / "block.brep")
    for body in (cad.read_brep(brep), cad.read_stl(stl, unit=unit)):
        assert body.dimension == 3
        np.testing.assert_allclose(body.bounds, original.bounds, atol=2e-9)
        assert body.volume == pytest.approx(original.volume, rel=2e-6, abs=1e-15)
    with pytest.raises(FileExistsError):
        block.write_brep(brep)
    with pytest.raises(FileExistsError):
        block.write_stl(stl)


def test_assembly_pivot_and_fixed_axes(block):
    a = cad.Assembly().add(block, name="left").add(block.translate((0.020, 0, 0)), name="right")
    about = a.rotate("z", 180, about="bbox")
    np.testing.assert_allclose(about["left"].bounds, a["right"].bounds, atol=1e-14)
    rot = a.rotate(angles=(90, 0, 90), order="zxy")
    # R_x R_z (x,y,z) = (-y,-z,x), about the global origin.
    np.testing.assert_allclose(rot["right"].centroid, [-0.003, -0.002, 0.025], atol=1e-14)
    np.testing.assert_allclose(
        a.rotate("y", 90, about=(0.010, 0, 0))["left"].centroid, [0.012, 0.003, 0.005], atol=1e-14
    )
    with pytest.raises(ValueError, match="unique"):
        a.add(block, name="left")


def test_preview_and_voxel_export(block, tmp_path):
    plt = pytest.importorskip("matplotlib.pyplot")
    vox = block.translate((-0.004, 0, 0)).voxelize((0.001, 0.002, 0.001))
    assert vox.data.shape == (10, 3, 4)
    assert vox.materials == ("pec",)
    assert (vox.data == 0).all()
    import h5py

    with h5py.File(vox.write_hdf5(tmp_path / "cells.h5")) as h5:
        np.testing.assert_array_equal(vox.data, h5["data"])
        np.testing.assert_allclose(h5.attrs["origin_xyz"], (-0.004, 0, 0))
        np.testing.assert_allclose(h5.attrs["dx_dy_dz"], (0.001, 0.002, 0.001))
        assert list(h5["material_keys"]) == [b"pec"]
    for model in (block, vox):
        axes = model.show()
        assert axes.collections and axes.get_xlabel() == "x (m)"
        plt.close(axes.figure)


def test_voxel_precedence_clipping_and_sheets(block, tmp_path):
    a = cad.Assembly().add(block, name="base").add(block.translate((0.003, 0, 0)), name="cap")
    b = a.assigned({"cap": "air", "base": "pec"})
    vox = b.voxelize(0.001, origin=(0.008, 0.001, 0), shape=(6, 2, 1))
    assert vox.materials == ("air", "pec")
    np.testing.assert_array_equal(vox.data[:, 0, 0], [1, 1, 0, 0, 0, -1])
    assert (block.voxelize(0.001, origin=(0.02, 0, 0), shape=(4, 4, 4)).data == -1).all()
    sheet = block.extremal_face("z+").voxelize(0.001, origin=(0, 0, 0), shape=(10, 6, 4))
    assert sheet.faces == {(2, i, j, 4): 0 for i in range(10) for j in range(6)}
    assert (sheet.data == -1).all()
    with pytest.raises(ValueError, match="sheets"):
        sheet.write_hdf5(tmp_path / "sheet.h5")
    with pytest.raises(ValueError, match="Missing"):
        a.assigned({"base": "pec"})


@pytest.mark.parametrize("thickness", [0.3, -0.3])
def test_offset_through_a_change_of_slope(thickness):
    # The x and y walls of a flared duct meet the straight guide at the
    # same section before shelling. Their mitres separate on the offset skin.
    mm = 1e-3
    start = cad.Box((-4 * mm, -3 * mm, 0), (4 * mm, 3 * mm, 8 * mm))
    end = cad.Polygon(np.array([[-12, -7, 28], [12, -7, 28], [12, 7, 28], [-12, 7, 28]]) * mm)
    duct = start.add(cad.loft((start.extremal_face("z+"), end)))
    frame = cad.WCS((-0.007, 0.004, -0.013), normal=(1, 2, 3))
    duct = frame.place(duct)
    wall = duct.shell(thickness * mm, openings=frame.point([(0, 0, 0), (0, 0, 28 * mm)]))

    # Integrate rectangular section areas independently. Each strip has a
    # quadratic area, so Simpson's rule is exact between successive breaks.
    def volume(offset):
        def area(z):
            a = 4 + max(offset, 0.4 * (z - 8) + offset * np.hypot(1, 0.4))
            b = 3 + max(offset, 0.2 * (z - 8) + offset * np.hypot(1, 0.2))
            return 4 * a * b

        steps = sorted([0, 28] + [8 + offset * (1 - np.hypot(1, s)) / s for s in (0.2, 0.4)])
        return sum((b - a) * (area(a) + 4 * area((a + b) / 2) + area(b)) / 6 for a, b in zip(steps, steps[1:]))

    assert wall.volume / mm**3 == pytest.approx(abs(volume(thickness) - volume(0)), rel=5e-8)
    assert not np.any(wall.contains(frame.point(np.array([[0, 0, 4], [0, 0, 17]]) * mm)))


def test_planar_offset_declines_curved_sides():
    from gprMax.cad import occ
    from gprMax.cad.operations.sections import planar_wall_offset
    from gprMax.cad.topology import select

    tube = cad.Cylinder((0, 0, 0), (0, 0, 0.007), 0.002)
    shape = tube.shape()
    caps = select(shape, "Face", [(0, 0, 0), (0, 0, 0.007)])
    assert planar_wall_offset(shape, caps, 0.5) is None
    assert len(list(occ.parts(shape, "Face"))) == 3

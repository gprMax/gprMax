"""Test final tetrahedron and wall labels after conformal fragmentation."""

from importlib.util import find_spec
from types import SimpleNamespace

import numpy as np
import pytest

import gprMax as g
from gprMax.dgtd.operator import read_mesh
from gprMax.materials import create_built_in_materials
from gprMax.toolboxes.cst import build_scene
from testing.other_codes.cst.geometry.cases import (
    HEADER,
    PLANE_WAVE,
    bent_traces,
    cylindrical_patch,
    flexible_board,
    indexed_trace,
    material,
    mirrored_housing,
    rounded_carrier,
    slotted_board,
    spiral_coil,
    stamped_board,
    tangent_loft,
    trimmed_pad,
    twisted_plate,
    wire_array,
    wire_link,
)
from tests.toolboxes._cst_models import box, model

pytest.importorskip("OCP")
pytestmark = [pytest.mark.integration, pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")]


def _mesh(monkeypatch, code):
    project = model(HEADER + code + PLANE_WAVE, geometry_only=False)
    domain = build_scene(project, mesh="coarse").dgtd_domain
    monkeypatch.setattr(g.config, "sim_config", SimpleNamespace(em_consts=g.config.SimulationConfig.em_consts))
    grid = SimpleNamespace(materials=[])
    create_built_in_materials(grid)
    for child in domain.children:
        if isinstance(child, g.Material):
            child.build(grid)
    mesh = read_mesh(domain.make_spec(), materials=grid.materials)
    cells = mesh["vertices"][mesh["tet"]] * 1000
    faces = mesh["vertices"][mesh["tri"]] * 1000
    volumes = np.abs(np.linalg.det(cells[:, 1:] - cells[:, :1])) / 6
    areas = np.linalg.norm(np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0]), axis=1) / 2
    media = np.array(mesh["tet_names"])[mesh["tet_group"]]
    walls = np.array(mesh["tri_names"])[mesh["tri_group"]]
    return project, cells.mean(axis=1), volumes, media, faces.mean(axis=1), areas, walls


def test_full_board_mesh(monkeypatch):
    project, _, volumes, media, _, areas, walls = _mesh(monkeypatch, slotted_board())
    core = project.resolved_solids()["part:core"]
    assert set(media) == {"B", "free_space"}
    assert set(walls) == {"pec", "Cu"}
    # Linear tetrahedra approximate the round via. The two slots are exact.
    assert volumes[media == "B"].sum() == pytest.approx(core.volume * 1e9, rel=0.001)
    assert areas[walls == "Cu"].sum() == pytest.approx(358.8, rel=0.002)


def test_refit_fillet_and_restore_frame_for_conductor(monkeypatch):
    project, _, volumes, media, centres, areas, walls = _mesh(monkeypatch, rounded_carrier())
    frame = project.anchor_points["seat"]
    assert np.array(frame.origin) * 1000 == pytest.approx([0.1, 0, 6.25])
    assert np.array(frame.basis) == pytest.approx(np.eye(3))
    assert set(media) == {"A", "free_space"}
    assert set(walls) == {"pec"}
    assert project.solids["part:carrier"].volume * 1e9 == pytest.approx(283.20711125, rel=1e-6)
    pin = project.solids["part:pin"]
    assert pin.volume * 1e9 == pytest.approx(9.06913666, rel=1e-6)
    assert volumes[media == "A"].sum() == pytest.approx(283.20711125, rel=0.01)
    interior = np.max(np.abs(centres), axis=1) < 12
    assert areas[interior].sum() == pytest.approx(41.35768557, rel=0.02)


def test_copper_contact_on_a_sheared_mirrored_boolean(monkeypatch):
    project, _, volumes, media, _, areas, walls = _mesh(monkeypatch, mirrored_housing())
    assert set(media) == {"A", "free_space"}
    assert set(walls) == {"Cu", "pec"}
    contact = project.solids["part:contact"]
    assert contact.volume * 1e9 == pytest.approx(10.8)
    assert np.array(contact.centre) * 1000 == pytest.approx([-1.2, 3.6, 6.5])
    assert volumes[media == "A"].sum() == pytest.approx(1323)
    assert areas[walls == "Cu"].sum() == pytest.approx(53.62159013)


def test_extrusion_from_imprinted_face_and_double_insert(monkeypatch):
    project, centres, volumes, media, _, areas, walls = _mesh(monkeypatch, stamped_board())
    assert set(media) == {"B", "free_space"}
    assert set(walls) == {"Cu", "pec"}
    disk = np.pi * 0.8**2
    assert not project.overlaps
    assert project.solids["part:substrate"].volume * 1e9 == pytest.approx((280 - disk) * 1.6)
    assert project.solids["part:pad"].volume * 1e9 == pytest.approx((40 - disk) * 0.4)
    assert project.solids["part:via"].volume * 1e9 == pytest.approx(2 * disk)
    assert volumes[media == "B"].sum() == pytest.approx((280 - disk) * 1.6, rel=0.001)
    # Both pad surfaces and four outer sides are exposed. The cylindrical
    # wall touching the inserted PEC via is internal to the conductors.
    assert areas[walls == "Cu"].sum() == pytest.approx(2 * (40 - disk) + 26 * 0.4, rel=0.003)
    assert set(project.materials_at(centres[media == "B"] / 1000)) == {"B"}


def test_indexed_polygon_and_overlapping_via(monkeypatch):
    project, _, volumes, media, centres, areas, walls = _mesh(monkeypatch, indexed_trace())
    assert set(media) == {"A", "free_space"}
    assert set(walls) == {"Cu", "pec"}
    regions = project.resolved_solids()
    disk = np.pi * 0.8**2
    assert project.materials_at([[0, 0, z] for z in (-0.0005, 0.00025)]).tolist() == ["PEC", "PEC"]
    assert regions["part:trace"].volume * 1e9 == pytest.approx(26 - 0.5 * disk)
    assert volumes[media == "A"].sum() == pytest.approx(144 - disk, rel=0.001)
    assert areas[walls == "Cu"].sum() == pytest.approx(121 - 2 * disk, rel=0.002)
    # The part of the pin surrounded by copper is internal to the conductor.
    inside = (walls == "pec") & (np.max(np.abs(centres), axis=1) < 20)
    assert areas[inside].sum() == pytest.approx(2 * disk + 2 * np.pi * 0.8, rel=0.02)


@pytest.mark.parametrize(
    "case,medium,conductor,volume",
    [
        (trimmed_pad, "A", "part:pin", 55.27349163),
        (flexible_board, "B", "part:foil", 122),
    ],
)
def test_trimmed_and_bent_conductors(monkeypatch, case, medium, conductor, volume):
    project, _, volumes, media, centres, areas, walls = _mesh(monkeypatch, case())
    assert set(media) == {medium, "free_space"}
    assert set(walls) == {"pec"}
    assert volumes[media == medium].sum() == pytest.approx(volume, rel=0.02)
    interior = np.max(abs(centres), axis=1) < 20
    assert areas[interior].sum() == pytest.approx(project.solids[conductor].cad().area * 1e6, rel=0.02)


def test_stackup_on_cylinder_mesh(monkeypatch):
    project, _, volumes, media, _, areas, walls = _mesh(monkeypatch, cylindrical_patch())
    assert set(media) == {"A", "B", "free_space"}
    assert set(walls) == {"pec", "Cu"}
    # Straight-sided tetrahedra give the greatest relative error in the thin film.
    assert volumes[media == "A"].sum() == pytest.approx(400 * np.pi, rel=0.03)
    assert volumes[media == "B"].sum() == pytest.approx(23.625, rel=0.05)
    assert areas[walls == "Cu"].sum() == pytest.approx(project.solids["part:trace"].cad().area * 1e6, rel=0.01)


def test_spiral_coil_mesh(monkeypatch):
    project, _, volumes, media, centres, areas, walls = _mesh(monkeypatch, spiral_coil())
    assert set(media) == {"B", "free_space"}
    assert set(walls) == {"pec"}
    assert volumes[media == "B"].sum() == pytest.approx(72 * np.pi, rel=0.025)
    coil = project.solids["part:coil"].cad()
    inner = np.max(np.abs(centres), axis=1) < 12
    assert areas[inner].sum() == pytest.approx(coil.area * 1e6, rel=0.015)


def test_twisted_perforated_cap_mesh(monkeypatch):
    project, cells, volumes, media, centres, areas, walls = _mesh(monkeypatch, twisted_plate())
    assert set(media) == {"A", "free_space"}
    assert set(walls) == {"pec"}
    assert volumes[media == "A"].sum() == pytest.approx(362.79425, rel=0.005)
    # The outer PEC truncation is well beyond the cap. Include the
    # conductor/dielectric interface and both internal hole surfaces.
    cap = np.max(np.abs(centres), axis=1) < 12
    assert areas[cap].sum() == pytest.approx(project.solids["part:cap"].cad().area * 1e6, rel=0.015)
    # Verify that the straight bore has air all the way through the plate.
    drilled = np.linalg.norm(cells[:, :2] - [-3, -1], axis=1) < 1.25
    bore = drilled & (cells[:, 2] > 0) & (cells[:, 2] < 3)
    assert bore.any() and (media[bore] == "free_space").all()


@pytest.mark.parametrize("case,dielectric,volume", [(tangent_loft, "A", 32), (wire_link, "B", 144)])
def test_mesh_joined_conductors(monkeypatch, case, dielectric, volume):
    project, _, volumes, media, centres, areas, walls = _mesh(monkeypatch, case())
    assert set(media) == {dielectric, "free_space"}
    assert set(walls) == {"pec"}
    assert volumes[media == dielectric].sum() == pytest.approx(volume)
    interior = np.max(np.abs(centres), axis=1) < 15
    # The touching PEC solids have a shared cross-section at each join.
    # Both copies of these internal faces must disappear in the DGTD mesh.
    if case is tangent_loft:
        conductor = project.solids["part:bridge"].cad().area * 1e6 + 40 - 2 * 8
    else:
        conductor = project.solids["part:link"].cad().area * 1e6 + 12 + 28
        # Contact area of each clipped, round-ended wire at the pad.
        contact = lambda angle: np.pi * 0.2**2 * (1 + 1 / np.sin(np.radians(angle))) / 2
        conductor -= 2 * (contact(60) + contact(30))
    assert areas[interior].sum() == pytest.approx(conductor, rel=0.01)


def test_mixed_wire_array(monkeypatch):
    project, _, volumes, media, centres, areas, walls = _mesh(monkeypatch, wire_array())
    assert set(media) == {"B", "free_space"}
    assert set(walls) == {"pec", "Cu"}
    assert volumes[media == "B"].sum() == pytest.approx(16 * 14 * 1.5)
    # The outer mesh boundary is also marked PEC.
    pads = (walls == "pec") & (np.max(np.abs(centres), axis=1) < 15)
    assert np.max(np.abs(centres[pads, 1])) <= 1.00001
    assert np.min(centres[walls == "Cu", 1]) >= 2.99999
    assert areas[walls == "Cu"].sum() == pytest.approx(2 * areas[pads].sum(), rel=0.01)
    assert [project.solids["part:link" + suffix].material for suffix in ("", "_1", "_2")] == ["PEC", "Cu", "Cu"]


def test_mirrored_rounded_traces_on_board(monkeypatch):
    project, _, volumes, media, centres, areas, walls = _mesh(monkeypatch, bent_traces())
    assert set(media) == {"A", "free_space"}
    assert set(walls) == {"pec", "Cu", "Zs"}
    assert volumes[media == "A"].sum() == pytest.approx(24 * 20 * 1.6)
    assert project.solids["part:backing"].lo[2] == pytest.approx(-1.9e-3)
    for name, sign in [("Zs", -1), ("Cu", 1)]:
        assert project.material_at((sign * 0.004, 0, 0)) == name
        assert project.material_at((sign * 0.004, 0, -0.0001)) == "A"
        assert (centres[walls == name, 0] * sign > 0).all()
        assert np.allclose(centres[walls == name, 2], 0)
        assert areas[walls == name].sum() == pytest.approx(14 + 1.25 * np.pi, rel=0.035)


def test_mixed_sheet_and_wall_ownership(monkeypatch):
    code = (
        material("B")
        + material("Cu")
        + box("base", "B", (-10, -8, -4), (10, 8, 4))
        + box("foil", "Cu", (-8, -6, 0), (8, 6, 0))
        + box("over", "PEC", (2, -4, 0), (6, 4, 0))
        + box("conductor", "PEC", (-6, -4, -1), (-2, 4, 1))
    )
    project, _, volumes, media, centres, areas, walls = _mesh(monkeypatch, code)
    # PEC wins as a volume, Cu wins over a coincident PEC sheet. The
    # surface inside the PEC block must not appear in any mesh wall group.
    assert volumes[media == "B"].sum() == pytest.approx(20 * 16 * 8 - 4 * 8 * 2)
    assert areas[walls == "Cu"].sum() == pytest.approx(16 * 12 - 4 * 8)
    assert project.material_at((-0.004, 0, 0)) == "PEC"
    assert project.material_at((0.004, 0, 0)) == "Cu"
    assert np.allclose(centres[walls == "Cu", 2], 0)
    assert not np.any((np.abs(centres[:, 0] + 4) < 2) & (np.abs(centres[:, 1]) < 4) & (np.abs(centres[:, 2]) < 1))


def test_name_priority_and_boolean_void_in_mesh(monkeypatch):
    # A cut removes only the higher-priority volume. The lower one fills
    # its hole. Declaring that lower region last must not overwrite either.
    code = (
        material("A")
        + material("B")
        + box("z", "A", (-4, -4, -2), (4, 4, 2))
        + box("tool", "PEC", (-1, -2, -3), (1, 2, 3))
        + 'Solid.Subtract "part:z", "part:tool"\n'
        + box("a", "B", (-6, -6, -3), (6, 6, 3))
    )
    _, centres, volumes, media, *_ = _mesh(monkeypatch, code)
    inside = (np.abs(centres) < (1, 2, 2)).all(axis=1)
    assert inside.any() and np.all(media[inside] == "B")
    assert volumes[media == "A"].sum() == pytest.approx((8 * 8 - 2 * 4) * 4)
    assert volumes[media == "B"].sum() == pytest.approx(12 * 12 * 6 - (8 * 8 - 2 * 4) * 4)

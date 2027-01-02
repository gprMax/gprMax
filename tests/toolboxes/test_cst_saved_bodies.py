"""Optional independent cross-checks for the final CST body list."""

import struct

import pytest

from gprMax.toolboxes.cst import read_geometry, read_project
from gprMax.toolboxes.cst.saved_bodies import read_boxes
from tests.toolboxes._cst_models import SOLVER, box, bridge
from tests.toolboxes.test_cst import _project, _record


def tables(boxes):
    names = [("solid$" + name).encode() for name in boxes]
    count = len(names)
    labels = b"".join(names)
    header = struct.pack("<d6I6f", 5, 5, count, len(labels), 2 * count, count, 864 * count, *([0.0] * 6))
    rows = b"".join(
        struct.pack("<6I6f44x", 36, 2, 864, len(name), i, 1, *bounds)
        for i, (name, bounds) in enumerate(zip(names, boxes.values()))
    )
    facets = header + rows + labels + bytes(864 * count)
    index = struct.pack("<I88xII", 3, count, len(labels)) + b"".join(sorted(names))
    return facets, index


def saved(tmp_path, code, boxes):
    source = _project(tmp_path, code)
    facets, index = tables(boxes)
    source.write_bytes(
        _record(b"Model/3D/Model.fct", facets, 8) + _record(b"Model/3D/Model.alc", index, 8) + source.read_bytes()
    )
    return source


def test_ignore_unsupported_or_inconsistent_lists():
    facets, index = tables({"part:z": (0, 0, 0, 2, 4, 6), "part:a": (0, -1, 0, 4, 5, 0)})
    assert read_boxes(facets, index) == {"part:z": ((0, 0, 0), (2, 4, 6)), "part:a": ((0, -1, 0), (4, 5, 0))}
    assert not read_boxes(facets, index[:-1] + b"Y")
    assert not read_boxes(facets[:-1], index)
    assert not read_boxes(facets, b"X" + index[1:])
    assert not read_boxes(bytes(56) + facets[56:], index)
    assert not read_boxes(*tables({"part:z": (0, 0, 0, 2, 4, -1)}))
    assert not read_boxes(*tables({"part:z": (0, 0, 0, 2, 4, float("nan"))}))


def test_discrepancy_is_inspectable_but_blocks_solver(tmp_path):
    source = saved(tmp_path, SOLVER + box(), {"part:other": (0, 0, 0, 2, 4, 6)})
    assert read_geometry(source).saved_body_check == dict(
        count=1, missing=["part:other"], extra=["part:body"], unapplied_lofts=[]
    )
    with pytest.raises(ValueError, match="saved body list"):
        read_project(source)


def test_unique_split_assignment_and_ambiguous_boxes(tmp_path):
    pytest.importorskip("OCP")
    code = (
        box()
        + box("gap", "Vacuum", (-1, -1, 2), (3, 5, 3))
        + 'Solid.Subtract "part:body","part:gap"\nSolid.SplitShape "body","part"'
    )
    upper = (0, 0, 3, 2, 4, 6)
    lower = (0, 0, 0, 2, 4, 2)
    for other, volumes in [(lower, [24, 16]), (upper, [16, 24])]:
        source = saved(tmp_path, code, {"part:body": upper, "part:body_1": other})
        scene = read_geometry(source)
        assert [s.volume * 1e9 for s in scene.solids.values()] == pytest.approx(volumes)


def test_unapplied_loft_and_intermediate_loft(tmp_path):
    pytest.importorskip("OCP")

    boxes = {"part:bottom": (-4, -2, -1, 4, 2, 0), "part:upper": (0, -1, 6, 4, 1, 8)}
    source = saved(tmp_path, bridge(0.75, offset=2), boxes)
    scene = read_geometry(source)
    assert scene.saved_body_check["unapplied_lofts"] == ["part:bridge"]
    assert set(scene.solids) == set(boxes)
    tube = {"part:bottom": (-5, -5, -1, 5, 5, 0), "part:upper": (-2, -2, 6, 2, 2, 8)}
    scene = read_geometry(saved(tmp_path, bridge(0.25, circular=True, bore=1), tube))
    assert scene.saved_body_check["unapplied_lofts"] == ["part:bridge"]
    scene = read_geometry(saved(tmp_path, bridge(0.25, offset=2), boxes))
    assert scene.saved_body_check["extra"] == ["part:bridge"]
    scene = read_geometry(saved(tmp_path, bridge(0.75, offset=2) + 'Solid.Delete "part:bridge"', boxes))
    assert not scene.saved_body_check["unapplied_lofts"]

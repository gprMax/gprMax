"""The GSSI example keeps one scan geometry while fitting the two bowties."""

import csv
from pathlib import Path

import numpy as np
import pytest

import gprMax as g
from examples.gpr.antennas.gssi_1500 import compare
from examples.gpr.antennas.gssi_1500 import cylinder_Bscan_GSSI_1500 as model


@pytest.mark.parametrize(("shot", "x"), [(1, 110), (27, 240), (54, 375)])
def test_exact_gssi_uses_matching_host_and_terminals(shot, x):
    yee = model.build_scene(shot)
    coupled = model.build_scene(shot, subgrid=True)
    assert model.centre_mm(shot) == x
    assert len(model.SHOTS) == 54
    assert not yee.dgtd_regions
    assert [patch.id for patch in coupled.dgtd_regions] == ["tx", "rx"]
    common = [
        obj for obj in yee.geometry_objects if not isinstance(obj, (g.Edge, g.Plate))
    ]
    assert [(type(o), o.kwargs) for o in coupled.geometry_objects] == [
        (type(o), o.kwargs) for o in common
    ]
    assert isinstance(common[0], g.Box) and common[0].kwargs == {
        "p1": (0, 0, 0),
        "p2": (0.480, 0.148, 0.170),
        "material_id": "half_space",
    }
    assert isinstance(common[1], g.Cylinder)
    assert common[1].kwargs["material_id"] == "pec"
    assert not any(isinstance(o, g.VoltageSource) for o in coupled.grid_objects)

    tx, rx = coupled.dgtd_regions
    assert tx.children[0].kwargs["resistance"] == 230
    assert tx.children[0].kwargs["waveform_id"] == "my_gaussian"
    assert rx.children[0].kwargs["conductance"] == pytest.approx(1 / 925)
    for patch, axis, kind in (
        (tx, x + 29, g.VoltageSource),
        (rx, x - 30, g.NetworkTerminal),
    ):
        assert [name for name, _ in patch.solids] == ["Box"] * 3 + ["Triangle"] * 2 + [
            "Plate"
        ] * 2
        assert [p["material_id"] for _, p in patch.solids] == [
            "hdpe",
            "pcb",
            "absorber1",
            "pec",
            "pec",
            "pec",
            "pec",
        ]
        gap = next(obj for obj in patch.children if isinstance(obj, kind))
        assert gap.polarisation == "y"
        for number, (base, tip) in enumerate([(59, 73), (88, 74)], 1):
            triangle = patch.solids[number + 2][1]
            assert triangle["thickness"] == 0
            expected = [
                [axis - 11, base, 174],
                [axis + 11, base, 174],
                [axis, tip, 174],
            ]
            points = [triangle[key] for key in ("p1", "p2", "p3")]
            np.testing.assert_allclose(np.array(points) * 1000, expected)
            np.testing.assert_allclose(gap.kwargs[f"p{number}"], points[-1])


def test_full_scan_translates_reference_meshes(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(model.g, "run", lambda **options: calls.append(options))
    model.run(tmp_path / "hybrid", subgrid=True)
    preview, scan = calls
    assert preview["geometry_only"]
    assert scan["n"] == len(scan["scenes"]) == 54
    for number in (1, 9, 27, 45, 54):
        scene = scan["scenes"][number - 1]
        offset = np.array([0.005 * (number - 27), 0, 0])
        for patch, original in zip(
            scene.dgtd_regions, preview["scenes"][0].dgtd_regions, strict=True
        ):
            assert not patch.solids
            assert patch.geometry.path == tmp_path / f"hybrid_mesh.dgtd.{patch.id}.msh"
            np.testing.assert_allclose(patch.geometry.origin, offset)
            np.testing.assert_allclose(patch.p1, original.p1 + offset)
            np.testing.assert_allclose(patch.p2, original.p2 + offset)
            terminal = next(o for o in patch.children if hasattr(o, "p2"))
            ref = next(o for o in original.children if hasattr(o, "p2"))
            np.testing.assert_allclose(terminal.kwargs["p1"], ref.kwargs["p1"] + offset)
            np.testing.assert_allclose(terminal.kwargs["p2"], ref.kwargs["p2"] + offset)


def test_gssi_metrics_from_native_traces():
    folder = Path(model.__file__).parent / "results"
    with np.load(folder / "gssi_1500.npz") as data:
        np.testing.assert_array_equal(data["shots"], [9, 27, 45])
        np.testing.assert_array_equal(data["x_mm"], [150, 240, 330])
        assert np.all(np.diff(data["time_s"]) > 0)
        for probe in compare.PROBES:
            for case in compare.MESHES:
                field = data[f"{case}_{probe}"]
                assert field.shape == (
                    len(data["time_s"]),
                    3 if case in ("fine", "fdtd") else 1,
                )
                assert len(data["time_s"]) == 3117
                assert np.isfinite(field).all() and np.any(field)
        for role in ("tx", "rx"):
            n = data[f"finer_{role}_tetrahedra"][0]
            assert (
                data[f"fine_{role}_tetrahedra"][1]
                < n
                < data[f"extra_fine_{role}_tetrahedra"][0]
            )
        computed = list(compare.rows(data))
    with (folder / "metrics.csv").open() as table:
        for record, row in zip(csv.DictReader(table), computed, strict=True):
            for key, value in row.items():
                if isinstance(value, str):
                    assert record[key] == value
                else:
                    assert float(record[key]) == pytest.approx(value)

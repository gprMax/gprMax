"""The GSSI example keeps one scan geometry while fitting the two bowties."""

import csv
from pathlib import Path

import h5py
import numpy as np
import pytest

import gprMax as g
from examples.gpr.antennas.gssi_1500 import compare, standalone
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
    assert common[1].kwargs == {
        "p1": (0.240, 0, 0.080),
        "p2": (0.240, 0.148, 0.080),
        "r": 0.010,
        "material_id": "pec",
    }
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


@pytest.mark.parametrize(
    ("shot", "mesh"),
    [(9, "base"), (27, "base"), (45, "base"), (27, "refined"), (27, "curved")],
)
def test_standalone_matches_the_antenna_and_buried_target(shot, mesh):
    host = model.build_scene(shot, subgrid=True)
    scene = standalone.build_scene(shot, mesh=mesh)
    domain = scene.dgtd_domain
    assert domain.p1 == (0, 0, 0)
    assert domain.p2 == model.DOMAIN == (0.480, 0.148, 0.235)
    assert domain.solver.receiver_trace == "average"
    assert domain.solver.field_order == domain.mesh.geometry_order == (1 if mesh == "base" else 2)

    def parameters(objects, types):
        return [(type(obj), obj.kwargs) for obj in objects if isinstance(obj, types)]

    assert parameters(scene.single_use_objects, g.TimeWindow) == parameters(host.single_use_objects, g.TimeWindow)
    # The only omitted material is the stepped model's receiving resistor.
    bulk = [o for o in host.grid_objects if o.kwargs.get("id") != "rxres"]
    for kind in (g.Material, g.Waveform):
        assert parameters(domain.children, kind) == parameters(bulk, kind)
    count = len(host.geometry_objects)
    for (name, params), obj in zip(domain.solids[:count], host.geometry_objects, strict=True):
        assert name == type(obj).__name__
        assert params["material_id"] == obj.kwargs["material_id"]
        assert params.get("r") == obj.kwargs.get("r")
        for endpoint in ("p1", "p2"):
            np.testing.assert_allclose(params[endpoint], obj.kwargs[endpoint])

    patches = host.dgtd_regions
    assert domain.solids[count:] == [s for p in patches for s in p.solids if s[0] in ("Triangle", "Plate")]
    devices = (g.VoltageSource, g.RationalNetwork, g.NetworkTerminal, g.NetworkPort)
    assert parameters(domain.children, devices) == [v for p in patches for v in parameters(p.children, devices)]
    [(_, soil)] = parameters(domain.children, g.Rx)
    assert soil["outputs"] == ["Ey"]
    np.testing.assert_allclose(soil["p1"], np.array(model.SOIL_PROBE) + [0, model.DL / 2, 0])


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


def test_standalone_reader_checks_positions_and_preserves_sampling(tmp_path):
    t = np.linspace(0, 6e-9, 61)
    signal = np.sin(2 * np.pi * 1e9 * t)
    with h5py.File(tmp_path / "center.h5", "w") as out:
        out.attrs["dt"] = t[1]
        domain = out.create_group("dgtd")
        domain.attrs.update(order=1, geometry_order=1)
        domain.create_dataset("tet", shape=(42, 4), dtype=np.int32)
        source = out.create_group("ports/source")
        load = out.create_group("ports/receive")
        for port, x in ((source, 0.269), (load, 0.210)):
            port.attrs.update(P1=[x, 0.073, 0.174], P2=[x, 0.074, 0.174], GapLength=0.001)
            port["time"] = t
        source.attrs["Resistance"] = 230
        source["Vgenerator"] = np.exp(-2 * np.pi**2 * (1.71e9 * t - 1) ** 2)
        source["Vtotal"] = signal
        load.attrs["Conductance"] = 1 / 925
        load["Vtotal"] = -signal * 0.001
        load["Inetwork"] = -signal * 0.001 / 925
        soil = out.create_group("rxs/rx1")
        soil.attrs["Position"] = (0.240, 0.0735, 0.106)
        soil["Ey"] = signal * 2

        record = compare.read_standalone(out, 240)
        np.testing.assert_array_equal(record["time_s"], t)
        np.testing.assert_allclose(record["bowtie"], signal)
        np.testing.assert_allclose(record["soil"], signal * 2)
        with pytest.raises(AssertionError):
            compare.read_standalone(out, 150)
        soil.attrs["Position"] = model.SOIL_PROBE
        with pytest.raises(AssertionError):
            compare.read_standalone(out, 240)


def test_trace_difference_interpolates_only_on_the_shared_time_interval():
    # The extra Yee sample beyond 6 ns must never count as DGTD data.
    t = np.linspace(0, 6, 121)
    ref_time = np.linspace(0, 6.001, 27)
    reference = 1 + 2 * ref_time
    reference[-1] = 5000
    assert compare.relative_l2(ref_time, reference, t, 1 + 2 * t) == pytest.approx(0)
    assert compare.relative_l2(ref_time, reference, t, 1.5 * (1 + 2 * t)) == pytest.approx(50)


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
        for col, shot in enumerate(data["shots"]):
            variants = compare.standalone_cases(data, shot)
            expected = list(compare.STANDALONE) if shot == 27 else ["standalone"]
            assert variants == expected
            for case in variants:
                key = f"{case}_{shot:02}"
                time = data[f"{key}_time_s"]
                assert time.size > data["time_s"].size and np.all(np.diff(time) > 0)
                np.testing.assert_allclose(time[[0, -1]], [0, 6e-9], atol=1e-20)
                for probe in compare.PROBES:
                    t, signal, tx = compare.trace(data, col, case, probe)
                    np.testing.assert_array_equal(t, time)
                    assert signal.shape == t.shape and np.isfinite(signal).all()
                    assert np.any(signal) and tx > 0
                if shot == 27:
                    boundary = data[f"{key}_cylinder_mm"]
                    error_mm = np.abs(np.linalg.norm(boundary, axis=1) - 10)
                    assert error_mm.max() < (0.5 if case == "standalone" else 0.02)
                    assert np.ptp(boundary, axis=0).min() > 19
                    assert np.isfinite(data[f"{key}_section_mm"]).all()
        assert data["standalone_curved_27_tetrahedra"] > data["standalone_refined_27_tetrahedra"]
        computed = list(compare.rows(data))
    with (folder / "metrics.csv").open() as table:
        for record, row in zip(csv.DictReader(table), computed, strict=True):
            for key, value in row.items():
                if isinstance(value, str):
                    assert record[key] == value
                else:
                    assert float(record[key]) == pytest.approx(value)

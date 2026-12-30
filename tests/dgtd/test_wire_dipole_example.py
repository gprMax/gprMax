"""The standalone wire examples must keep the physical setup of their Yee counterparts."""

import json
from pathlib import Path

import numpy as np
import pytest

import gprMax as g
from examples.antennas.wire_dipole import antenna_wire_dipole_dgtd as wire


@pytest.mark.parametrize(
    "case,halfwidth,centre,duration,resistance",
    [("fs", 25, 100, 60, 50), ("tl", 25, 100, 10, 73), ("pattern", 40, 110, 40, 50)],
)
def test_quadrant_scene(case, halfwidth, centre, duration, resistance):
    scene = wire.build_scene(case, "baseline")
    domain = scene.dgtd_domain
    np.testing.assert_allclose(np.array(domain.p1) * 1e3, [halfwidth, halfwidth, 0])
    np.testing.assert_allclose(np.array(domain.p2) * 1e3, [2 * halfwidth, 2 * halfwidth, 2 * centre])
    window, = (obj for obj in scene.single_use_objects if isinstance(obj, g.TimeWindow))
    assert window.time * 1e9 == pytest.approx(duration)
    planes = [obj.kwargs for obj in domain.children if isinstance(obj, g.SymmetryBoundary)]
    assert planes == [dict(face="x0", type="pmc"), dict(face="y0", type="pmc")]
    objects = {type(obj): obj for obj in domain.children}
    np.testing.assert_allclose(objects[g.PMLThickness].thickness_m, 0.010)
    arms = [properties for kind, properties in domain.solids if kind == "ThinWire"]
    gap, = (properties for kind, properties in domain.solids if kind == "Cylinder")
    assert len(arms) == 2
    assert arms[0]["p2"] == gap["p1"] and arms[1]["p1"] == gap["p2"]
    assert arms[0]["radius"] == arms[1]["radius"] == gap["r"] == 0.00023
    endpoints = [arms[0]["p1"], gap["p1"], gap["p2"], arms[1]["p2"]]
    np.testing.assert_allclose(
        np.array(endpoints) * 1e3,
        [[halfwidth, halfwidth, centre + z] for z in (-75, 0, 1, 75)],
    )
    feed = objects[g.TransmissionLine if case == "tl" else g.VoltageSource]
    assert feed.gap == gap["material_id"]
    assert feed.polarisation == "z" and feed.resistance == 4 * resistance
    assert objects[g.Material].kwargs == dict(id=feed.gap, er=1, se=0, mr=1, sm=0)
    assert objects[g.Waveform].kwargs == dict(
        wave_type="gaussian", amp=1, freq=1e9, id=feed.waveform_id
    )
    if case == "pattern":
        surface = objects[g.NTFFSurface]
        np.testing.assert_allclose(surface.upper_bound, (0.062, 0.062, 0.200))
        lower = np.array(surface.lower_bound)
        lower[:2] = 2 * lower[:2] - np.array(surface.upper_bound[:2])
        np.testing.assert_allclose(lower, (0.018, 0.018, 0.020))
        transform = objects[g.NTFFFrequencyTransform]
        assert tuple(transform.frequencies) == (950e6,)
        assert transform.kwargs["window"] == "rectangular"
        assert objects[g.NTFFAntennaPorts].port_ids == ("feed",)
        array = objects[g.NTFFFarFieldArray]
        assert array.theta_range == (0, 180, 5)
        assert array.phi_range == (0, 355, 5)
    else:
        assert g.NTFFSurface not in objects


@pytest.mark.parametrize("case", ["fs", "tl", "pattern"])
def test_graded_mesh(tmp_path, case):
    from examples.antennas.wire_dipole.graded_wire_mesh import wire_mesh

    pattern = case == "pattern"
    side, height = (40, 220) if pattern else (25, 200)
    mesh_path = tmp_path / f"graded_{case}.msh"
    scene = wire.build_scene(case, "graded", mesh_path=mesh_path)
    assert scene.dgtd_domain.p1 == (side / 1000, side / 1000, 0)
    assert mesh_path.is_file()
    baseline = wire.build_scene(case, "baseline")
    # Only the geometry and sizing method should differ between the cases.
    for actual, expected in zip(
        scene.dgtd_domain.children, baseline.dgtd_domain.children, strict=True
    ):
        assert type(actual) is type(expected)
        assert actual.kwargs == expected.kwargs
    xyz, faces, walls, tet, groups = wire_mesh(pattern)
    vertices = xyz[tet]
    volumes = np.linalg.det(vertices[:, 1:] - vertices[:, :1]) / 6
    assert np.all(volumes > 0)
    # A regular dodecagon inscribed in a circle has area 3r².
    area = 3 * 0.23**2
    assert 4 * volumes[groups == 2].sum() == pytest.approx(area)
    assert 4 * (side * side * height - volumes.sum()) == pytest.approx(area * 149)
    cuts = np.any(np.all(xyz[faces, :2] == side, axis=1), axis=1)
    np.testing.assert_array_equal(walls == 4, cuts)


def test_published_samples():
    results = Path(wire.__file__).parent / "results"
    summary = json.loads((results / "summary.json").read_text())
    for case, records in summary.items():
        rows = np.genfromtxt(
            results / f"{case}.csv", delimiter=",", names=True, dtype=None, encoding="utf-8"
        )
        assert set(records) == {"yee", "baseline", "graded"}
        assert records["graded"]["tetrahedra"] > records["baseline"]["tetrahedra"]
        assert records["graded"]["mean_wire_area_mm2"] > records["baseline"]["mean_wire_area_mm2"]
        for name, info in records.items():
            samples = rows[rows["mesh"] == name]
            assert abs(info["end_s"] - wire.WINDOW[case]) <= info["dt_s"]
            assert info["drive_peak_v"] == pytest.approx(1, abs=1e-3)
            if case == "pattern":
                assert len(samples) == 37 * 72
                maximum = np.max(samples["realized_gain_dbi"])
                assert maximum == pytest.approx(info["peak_realized_gain_dbi"])
                assert info["total_efficiency"] == pytest.approx(
                    info["radiation_efficiency"] * info["mismatch_efficiency"]
                )
            else:
                assert len(samples) == (11 if case == "tl" else 61)
                z = samples["resistance_ohm"] + 1j * samples["reactance_ohm"]
                s = samples["s11_real"] + 1j * samples["s11_imag"]
                r = 73 if case == "tl" else 50
                np.testing.assert_allclose(s, (z - r) / (z + r), atol=2e-6)
                index = np.argmin(abs(samples["frequency_hz"] - info["bin_hz"]))
                assert 20 * np.log10(abs(s[index])) == pytest.approx(info["s11_db"])

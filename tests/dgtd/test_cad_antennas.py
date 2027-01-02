"""The two downloadable CAD antennas build their own mesh and source."""

import runpy
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from examples.dgtd._shared import plot_antenna_comparison as comparison
from tests.dgtd.gmsh_support import require_gmsh

ROOT = Path(__file__).resolve().parents[2]
ANTENNAS = ("loop_antenna", "siw_slot_antenna")
SOLVERS = {
    "loop_antenna": ("dgtd", "comsol"),
    "siw_slot_antenna": ("dgtd", "cst"),
}


@pytest.mark.unit
@pytest.mark.parametrize("name", ANTENNAS)
def test_antenna_downloads_and_samples(name):
    folder = ROOT / "examples" / "dgtd" / name
    guide = (ROOT / "docs/source/DGTD_antennas.rst").read_text(encoding="utf-8")
    assert "__main__" not in (folder / "run.py").read_text(encoding="utf-8")
    files = [
        "run.py",
        "plot.py",
        "README.md",
        "figures/reflection.png",
        "figures/patterns.png",
        "results/comparison.npz",
    ]
    if name == "siw_slot_antenna":
        files.extend(
            [
                "run_cst.py",
                "figures/geometry.png",
                "figures/mesh.png",
                "figures/edges.png",
                "results/reflection.csv",
                "results/cuts.csv",
            ]
        )
    for filename in files:
        assert (folder / filename).stat().st_size > 0
        assert f"../../examples/dgtd/{name}/{filename}" in guide
    if name == "loop_antenna":
        assert (folder / "figures/mesh.png").stat().st_size > 0
        with np.load(folder / "results/comparison.npz", allow_pickle=False) as data:
            counts = data["mesh_counts"]
            np.testing.assert_array_equal(counts["tetrahedra"], [45419, 45202, 45346])
            np.testing.assert_array_equal(
                counts["local_tetrahedra"], [1101, 1477, 1493]
            )
            for stage in ("initial", "pass_1", "pass_2"):
                assert data[stage + "_surface_mm"].shape[1:] == (6, 3)
                assert data[stage + "_section_mm"].shape[1:] == (2, 2)
        return

    # The downloadable DGTD tables must describe the plotted antenna.
    for filename, kind in (("reflection.csv", "s11"), ("cuts.csv", "cuts")):
        table = comparison.read_samples(name, "dgtd", kind, folder / "results" / filename)
        saved = comparison.read_samples(name, "dgtd", kind)
        assert table.dtype.names == saved.dtype.names
        for column in saved.dtype.names:
            np.testing.assert_allclose(table[column], saved[column], rtol=1e-9)



@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize("name", ANTENNAS)
def test_download_builds_without_other_example_files(name, tmp_path, monkeypatch):
    pytest.importorskip("OCP")
    require_gmsh()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(sys.modules, "pyvista", None)
    script = tmp_path / "run.py"
    shutil.copyfile(ROOT / "examples" / "dgtd" / name / script.name, script)
    monkeypatch.setattr(
        sys, "argv", [str(script), "--geometry-only", "--output", str(tmp_path)]
    )
    with pytest.raises(SystemExit) as stopped:
        runpy.run_path(str(script))
    assert stopped.value.code == 0
    assert (tmp_path / "geometry.png").is_file()
    assert (tmp_path / f"{name}.dgtd.msh").is_file()
    if name == "siw_slot_antenna":
        with h5py.File(tmp_path / "microstrip.modes.h5") as file:
            port = file["ports/1"]
            freq = port["frequencies"][:]
            band = (freq >= 8e9) & (freq <= 12e9)
            index = port["neff"][:][band, 0]
            # Losing the internal strip leaves a hollow guide with a cutoff.
            assert len(index) >= 201
            assert np.all((1 < index.real) & (index.real < np.sqrt(4.3)))
            assert np.all(index.imag < 0)


@pytest.mark.unit
@pytest.mark.parametrize("name", ANTENNAS)
def test_tuned_comparison(name, tmp_path, monkeypatch):
    folder = ROOT / "examples" / "dgtd" / name
    for solver in SOLVERS[name]:
        samples = comparison.read_samples(name, solver, "s11")
        freq = samples["frequency_hz"]
        assert np.all(np.diff(freq) > 0)
        s = samples["S11_real"] + 1j * samples["S11_imag"]
        assert np.isfinite(s).all()
        if name == "loop_antenna":
            z = samples["R_ohm"] + 1j * samples["X_ohm"]
            np.testing.assert_allclose(s, (z - 50) / (z + 50), atol=1e-8)
        else:
            assert np.max(np.abs(freq - 10e9)) == 2e9
        assert abs(freq[np.argmin(abs(s))] - np.mean(freq[[0, -1]])) < 0.05 * np.ptp(
            freq
        )
    script = folder.parent / "_shared" / "plot_antenna_comparison.py"
    output = tmp_path / "comparison.png"
    monkeypatch.setattr(sys, "argv", [str(script), name, "--output", str(output)])
    runpy.run_path(str(script), run_name="__main__")
    assert output.read_bytes().startswith(b"\x89PNG")


@pytest.mark.unit
@pytest.mark.parametrize("name", ANTENNAS)
def test_tuned_far_field(name, tmp_path, monkeypatch):
    frequencies = (2.5, 3, 3.125, 3.5) if name == "loop_antenna" else (9, 10, 10.18, 11)
    columns = [f"{plane}_{f:g}GHz_dBi" for plane in ("xz", "yz") for f in frequencies]
    tables = {}
    for solver in SOLVERS[name]:
        samples = comparison.read_samples(name, solver, "cuts")
        assert samples.dtype.names == ("angle_deg", *columns)
        cuts = np.column_stack([samples[col] for col in samples.dtype.names])
        assert cuts.shape == (121, len(columns) + 1)
        assert np.isfinite(cuts).all()
        np.testing.assert_array_equal(cuts[:, 0], np.arange(-180, 181, 3))
        xz, yz = np.split(cuts[:, 1:], 2, axis=1)
        np.testing.assert_allclose(xz[::60], yz[::60], atol=1e-7)
        np.testing.assert_allclose(cuts[0, 1:], cuts[-1, 1:], atol=1e-7)
        tables[solver] = cuts

    output = tmp_path / "far_field.png"
    monkeypatch.setattr(
        sys, "argv", ["plot", name, "--far-field", "--output", str(output)]
    )
    figure = comparison.main()
    assert len(figure.axes) == len(columns)
    for i, axis in enumerate(figure.axes, start=1):
        assert [line.get_label() for line in axis.lines] == [
            s.upper() for s in SOLVERS[name]
        ]
        for line, data in zip(axis.lines, tables.values()):
            np.testing.assert_allclose(line.get_xdata(), np.deg2rad(data[:, 0]))
            np.testing.assert_allclose(line.get_ydata(), np.maximum(data[:, i], -24))
    assert output.read_bytes().startswith(b"\x89PNG")


@pytest.mark.unit
def test_both_antenna_comparisons(tmp_path, monkeypatch):
    folder = ROOT / "examples" / "dgtd"
    script = folder / "_shared" / "plot_antenna_comparison.py"
    output = tmp_path / "both.png"
    monkeypatch.setattr(sys, "argv", [str(script), "both", "--output", str(output)])
    figure = comparison.main()
    assert len(figure.axes) == len(ANTENNAS)
    for name, axis in zip(ANTENNAS, figure.axes):
        assert [line.get_label().split()[0] for line in axis.lines] == [
            s.upper() for s in SOLVERS[name]
        ]
        for line, solver in zip(axis.lines, SOLVERS[name]):
            data = comparison.read_samples(name, solver, "s11")
            np.testing.assert_allclose(line.get_xdata(), data["frequency_hz"] / 1e9)
            s = data["S11_real"] + 1j * data["S11_imag"]
            np.testing.assert_allclose(line.get_ydata(), 20 * np.log10(abs(s)))
    assert output.read_bytes().startswith(b"\x89PNG")


@pytest.mark.unit
def test_siw_cst_comparison_samples():
    from examples.dgtd.siw_slot_antenna import run_cst

    blocks = dict(run_cst.history())
    assert blocks["Side fences and end short"].count("With Cylinder") == 22
    assert '.NumberOfModes "6"' in blocks["Fundamental microstrip mode"]
    assert '.Stimulation "1", "1"' in blocks["Adaptive tetrahedral sweep"]
    single = dict(run_cst.history(1))
    assert '.NumberOfModes "1"' in single["Fundamental microstrip mode"]
    assert run_cst.vba_path('a"b') == 'a""b'
    with pytest.raises(ValueError, match="one line"):
        run_cst.vba_path("a\nb")
    assert '.SetOpenBCTypeTet "PML"' in blocks["Adaptive tetrahedral sweep"]
    name = "siw_slot_antenna"
    cst = comparison.read_samples(name, "cst", "s11")
    np.testing.assert_array_equal(
        cst["frequency_hz"], np.array(run_cst.SAMPLES_MHZ) * 1e6
    )
    assert np.all(cst["solved"] == 1)
    assert {f * 1e9 for f in run_cst.CUTS_GHZ} <= set(cst["frequency_hz"])
    assert np.all(cst["Zref_real_ohm"] > 0)


@pytest.mark.unit
def test_siw_cst_feed_and_adaptation():
    from examples.dgtd.siw_slot_antenna import run_cst

    blocks = dict(run_cst.history())
    assert '.Xrange "-18.86", "-18.86"' in blocks["Fundamental microstrip mode"]
    assert '.Xrange "-18.86", "10.25"' in blocks["FR4 substrate"]
    assert '.LineTo "-14.76", "-1.23"' in blocks["Microstrip taper and lid"]
    assert '.LineTo "-4.92", "-2.296"' in blocks["Microstrip taper and lid"]
    assert '.Xrange "0.82", "8.2"' in blocks["Offset slot"]
    sweep = blocks["Adaptive tetrahedral sweep"]
    assert sweep.count(".AddSampleInterval ") == len(run_cst.SAMPLES_MHZ) == 86
    for ghz in ("9", "10.12"):
        assert f'.AddSampleInterval "{ghz}", "{ghz}", "1", "Single", "True"' in sweep


@pytest.mark.unit
def test_siw_mesh_history():
    from examples.dgtd.siw_slot_antenna.plot import draw_mesh

    path = ROOT / "examples/dgtd/siw_slot_antenna/results/comparison.npz"
    with np.load(path, allow_pickle=False) as data:
        assert {key for key in data.files if not key.startswith("mesh_")} == {
            "dgtd_s11", "dgtd_cuts", "cst_s11", "cst_cuts"
        }
        stats = data["mesh_stats"]
        np.testing.assert_array_equal(
            stats["tetrahedra"], [51773, 71635, 72336, 56932, 82764]
        )
        np.testing.assert_array_equal(stats["slot_edges"], [16, 88, 92, 35, 128])
        for stage in stats["stage"]:
            triangles = data[f"mesh_{stage}_mm"]
            assert triangles.shape[1:] == (6, 2)
            assert np.isfinite(triangles).all()
        for history in (True, False):
            fig = draw_mesh(data, history=history)
            assert len(fig.axes) == 7
            assert all(ax.collections for ax in fig.axes)


@pytest.mark.unit
def test_siw_dgtd_matches_cst_port(tmp_path, monkeypatch):
    pytest.importorskip("OCP")
    import gprMax as g
    from gprMax import cad

    script = ROOT / "examples/dgtd/siw_slot_antenna/run.py"
    options = [
        "--geometry-only",
        "--output",
        str(tmp_path),
        "--very-coarse",
        "--field-order",
        "3",
    ]
    monkeypatch.setattr(sys, "argv", [str(script), *options])
    inputs = {}
    monkeypatch.setattr(cad, "save_preview", lambda *args, **kwargs: None)
    monkeypatch.setattr(g, "run", lambda **kwargs: inputs.update(kwargs))
    with pytest.raises(SystemExit) as stopped:
        runpy.run_path(str(script))
    assert stopped.value.code == 0
    domain = inputs["scenes"][0].dgtd_domain
    assert domain.solver.field_order == 3 and domain.mesh.geometry_order == 2
    assert domain.mesh.max_size == pytest.approx(3.28e-3)
    policy = domain.solver.mesh_refinement
    assert policy.max_passes == 2 and policy.target_size == pytest.approx(0.15e-3)
    port = next(obj for obj in domain.children if isinstance(obj, g.EigenmodePort))
    np.testing.assert_allclose(port.kwargs["p1"], [-18.86e-3, -4.92e-3, 0])
    np.testing.assert_allclose(port.kwargs["p2"], [-18.86e-3, 4.92e-3, 4.92e-3])
    back = domain.geometry.assembly["port_back"]
    assert back.material_id == "pec"
    np.testing.assert_allclose(
        back.bounds,
        [[-19.27e-3, -4.92e-3, 0], [-18.86e-3, 4.92e-3, 4.92e-3]],
        atol=1e-10,
    )


@pytest.mark.unit
def test_siw_cst_override_keeps_dgtd(tmp_path):
    name = "siw_slot_antenna"
    custom = tmp_path / "reflection.csv"
    custom.write_text("frequency_hz,S11_real,S11_imag\n8e9,0.5,0\n12e9,0.1,0\n")
    lines = comparison.draw_sweeps(name, cst=custom).axes[0].lines
    assert [line.get_label().split()[0] for line in lines] == ["DGTD", "CST"]
    np.testing.assert_allclose(lines[1].get_ydata(), 20 * np.log10([0.5, 0.1]))


@pytest.mark.unit
def test_antenna_csv_override_checks_frequencies_and_angles(tmp_path):
    samples = comparison.read_samples("loop_antenna", "dgtd", "cuts")
    columns = ",".join(samples.dtype.names)
    data = np.column_stack([samples[col] for col in samples.dtype.names])
    path = tmp_path / "custom.csv"
    np.savetxt(path, data, delimiter=",", header=columns, comments="")
    fig = comparison.draw_patterns("loop_antenna", path)
    np.testing.assert_allclose(fig.axes[0].lines[0].get_ydata(), data[:, 1])
    np.savetxt(
        path,
        data,
        delimiter=",",
        header=columns.replace("3.125GHz", "3.12GHz"),
        comments="",
    )
    with pytest.raises(ValueError, match="frequencies"):
        comparison.draw_patterns("loop_antenna", path)
    data[1, 0] += 1
    np.savetxt(path, data, delimiter=",", header=columns, comments="")
    with pytest.raises(ValueError, match="angular samples"):
        comparison.draw_patterns("loop_antenna", path)

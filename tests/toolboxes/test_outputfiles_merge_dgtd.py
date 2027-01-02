"""B-scan columns from Yee/DGTD shots and standalone DGTD files."""

from importlib.util import find_spec

import h5py
import numpy as np
import pytest

from gprMax.toolboxes.Utilities.outputfiles_merge import get_output_data, merge_files


def _shot(path, i, *, host=True, native=True, terminals=False, mesh=True):
    """Change matching and subcycle count without changing either output lattice."""
    dt = 1e-11
    with h5py.File(path, "w") as out:
        out.attrs.update(dt=dt, Iterations=4, nrx=int(host))
        dg = out.create_group("dgtd")
        h = dt / (4 + 4 * i)
        dg.attrs.update(
            host_dt=dt,
            dt=h,
            integration_dt=h,
            substeps_per_half_step=2 + 2 * i,
            interface_matching_requested="auto",
            interface_matching=("broadband", "compact")[i],
            interface_matching_reason=("sufficient space", "probe moved closer to the interface")[
                i
            ],
            interface_matching_rows=4 - 2 * i,
            mesh_sha256=f"mesh{i}",
        )
        if mesh:
            dg["vertices"] = np.zeros((4, 3))
        if native:
            dg.attrs["nrx"] = 1
        for grid, active, offset in ((out, host, -0.5 * dt), (dg, native, 0.0)):
            if active:
                rx = grid.create_group("rxs/rx1")
                rx.attrs.update(Name="probe", Position=(0.01 * i, 0, 0))
                data = np.arange(4, dtype=float) + i + (100 if grid is dg else 0)
                ds = rx.create_dataset("Hx", data=data)
                ds.attrs.update(Quantity="Hx", SampleInterval=dt, TimeSampleOffset=offset)
        source = dg.create_group("point_sources/src1")
        source.attrs.update(
            Position=(0.005 * i, 0.02, 0.03),
            component="Ez",
            waveform="pulse",
            units="A m",
            start=0.0,
            stop=np.inf,
        )
        if terminals:
            for name in ("ports/feed", "tls/tl1"):
                group = dg.create_group(name)
                group.attrs.update(Position=(0.01 * i, 0.01, 0), TimeSampleOffset=0.25 * dt)
                group["time"] = (np.arange(4) + 0.25) * dt
                group["Vtotal"] = np.arange(4, dtype=float) + 10 * i


def _files(tmp_path, **kwargs):
    files = [tmp_path / f"scan{i+1}.h5" for i in range(2)]
    for i, path in enumerate(files):
        _shot(path, i, **kwargs)
    return files


def test_standalone_timing_survives_merging_old_and_new_outputs(tmp_path):
    files = _files(tmp_path, host=False, native=True)
    with h5py.File(files[0], "a") as old, h5py.File(files[1], "a") as new:
        old["dgtd"].attrs["time_loop_seconds"] = 1.0
        new.attrs["time_loop_seconds"] = new["dgtd"].attrs["time_loop_seconds"] = 2.0
    with h5py.File(merge_files(files)) as out:
        assert "time_loop_seconds" not in out.attrs
        assert "time_loop_seconds" not in out["dgtd"].attrs
        np.testing.assert_array_equal(out["trace_metadata/time_loop_seconds"][:], [1.0, 2.0])


@pytest.mark.parametrize("host,native", [(False, True), (True, False), (True, True)])
def test_dgtd_trace_namespaces_and_matching(tmp_path, host, native):
    files = _files(tmp_path, host=host, native=native)
    merged = merge_files(files)
    with h5py.File(merged) as out:
        dg = out["dgtd"]
        assert ("rxs" in out) == host
        assert ("rxs" in dg) == native
        assert dg.attrs["dt"] == out.attrs["dt"] == 1e-11
        assert dg.attrs["Iterations"] == 4 and dg.attrs["nrx"] == int(native)
        assert "vertices" not in dg
        assert "interface_matching" not in dg.attrs
        meta = dg["trace_metadata"]
        assert meta["interface_matching"].asstr()[:].tolist() == ["broadband", "compact"]
        assert meta["interface_matching_reason"].asstr()[1] == "probe moved closer to the interface"
        assert meta["interface_matching_requested"].asstr()[:].tolist() == ["auto", "auto"]
        np.testing.assert_array_equal(meta["interface_matching_rows"], [4, 2])
        np.testing.assert_array_equal(meta["integration_dt"], [1e-11 / 4, 1e-11 / 8])
        np.testing.assert_array_equal(meta["substeps_per_half_step"], [2, 4])
        np.testing.assert_array_equal(meta["point_sources/src1/Position"][:, 0], [0, 0.005])
        assert meta["point_sources/src1/units"].asstr()[1] == "A m"
        for grid, active, offset in ((out, host, -0.5e-11), (dg, native, 0.0)):
            if active:
                traces, dt, first = get_output_data(
                    merged, 1, "Hx", grid.name, receiver_name="probe", return_time_offset=True
                )
                assert dt == 1e-11 and first == offset
                np.testing.assert_array_equal(
                    grid["trace_metadata/rxs/rx1/Position"][:, 0], [0, 0.01]
                )
                expected = np.arange(4)[:, None] + np.arange(2) + (100 if grid is dg else 0)
                np.testing.assert_array_equal(traces, expected)


def test_receiver_trace_convention_must_match(tmp_path):
    files = _files(tmp_path)
    # Older shots lack ReceiverTrace and follow the lowest-index convention.
    with h5py.File(files[1], "a") as h:
        h["dgtd/rxs/rx1"].attrs["ReceiverTrace"] = "lowest"
    merge_files(files)
    with h5py.File(files[1], "a") as h:
        h["dgtd/rxs/rx1"].attrs["ReceiverTrace"] = "average"
    with pytest.raises(ValueError, match="ReceiverTrace"):
        merge_files(files)


def test_common_matching_profile_keeps_individual_choices(tmp_path):
    files = _files(tmp_path)
    for i, path in enumerate(files):
        with h5py.File(path, "a") as out:
            attrs = out["dgtd"].attrs
            attrs.update(
                interface_matching_requested="auto-scan",
                interface_matching_limiting_shot=2,
                interface_matching_per_shot=attrs["interface_matching"],
                interface_matching="compact",
                interface_matching_rows=2,
            )
            if i:
                attrs.update(
                    interface_matching_nearest_source="dipole 1", interface_matching_clear_rows=2
                )
    with h5py.File(merge_files(files)) as merged:
        meta = merged["dgtd/trace_metadata"]
        assert meta["interface_matching"].asstr()[:].tolist() == ["compact", "compact"]
        assert meta["interface_matching_per_shot"].asstr()[:].tolist() == ["broadband", "compact"]
        np.testing.assert_array_equal(meta["interface_matching_limiting_shot"], [2, 2])
        assert meta["interface_matching_nearest_source"].asstr()[:].tolist() == ["", "dipole 1"]
        np.testing.assert_array_equal(meta["interface_matching_clear_rows"], [-1, 2])


def test_native_only_without_explicit_receiver_count(tmp_path):
    files = _files(tmp_path, host=False)
    for path in files:
        with h5py.File(path, "a") as out:
            del out.attrs["nrx"]
            del out["dgtd"].attrs["nrx"]
    merged = merge_files(files)
    with h5py.File(merged) as out:
        assert out.attrs["nrx"] == 0 and out["dgtd"].attrs["nrx"] == 1
    assert get_output_data(merged, 1, "Hx", "dgtd")[0].shape == (4, 2)


def test_native_terminals_without_probes(tmp_path):
    files = _files(tmp_path, host=False, native=False, terminals=True)
    merged = merge_files(files)
    for name in ("ports/feed", "tls/tl1"):
        for path in [*files, merged]:
            data, dt, t0 = get_output_data(
                path, 1, "Vtotal", "/dgtd", name, return_time_offset=True
            )
            assert dt == 1e-11 and t0 == 0.25e-11
            if path == merged:
                np.testing.assert_array_equal(data, np.arange(4)[:, None] + [0, 10])
    with h5py.File(files[1], "a") as out:
        out["dgtd/tls/tl1/time"][0] = 0
    with pytest.raises(ValueError, match="inconsistent with the grid time step"):
        merge_files(files)


@pytest.mark.parametrize(
    "bad", ["host_dt", "SampleInterval", "TimeSampleOffset", "Position", "mode"]
)
def test_incompatible_native_shot_is_atomic(tmp_path, bad):
    files = _files(tmp_path)
    target = tmp_path / "keep.h5"
    target.write_bytes(b"existing")
    with h5py.File(files[1], "a") as out:
        dg = out["dgtd"]
        if bad == "Position":
            dg["point_sources/src1"].attrs[bad] = [0, np.nan, 0]
        elif bad in ("host_dt", "mode"):
            dg.attrs[bad] = 1e-9 if bad == "host_dt" else "2D TEz"
        else:
            dg["rxs/rx1/Hx"].attrs[bad] = 1e-9
    with pytest.raises(ValueError, match=bad):
        merge_files(files, target)
    assert target.read_bytes() == b"existing"
    assert all(path.exists() for path in files)


@pytest.mark.parametrize(
    "dataset", ["dgtd/tet", "dgtd/final_fields", "dgtd/ntff/pattern", "study/S"]
)
def test_delete_guard_checks_all_dgtd_inputs(tmp_path, dataset):
    files = _files(tmp_path, mesh=False)
    with h5py.File(files[1], "a") as out:
        out[dataset] = np.arange(5)
    target = tmp_path / "result.h5"
    with pytest.raises(ValueError, match="Cannot remove DGTD input"):
        merge_files(files, target, removefiles=True)
    assert not target.exists() and all(path.is_file() for path in files)
    merge_files(files, target)
    assert target.is_file() and all(path.is_file() for path in files)


def test_removefiles_with_only_copied_datasets(tmp_path):
    files = _files(tmp_path, mesh=False)
    merged = merge_files(files, removefiles=True)
    assert merged.is_file() and not any(path.exists() for path in files)
    assert get_output_data(merged, 1, "Hx", "dgtd")[0].shape == (4, 2)


@pytest.mark.parametrize("parent", ["line_sources", "point_sources"])
def test_source_gate_times_preserve_fractional_seconds(tmp_path, parent):
    files = _files(tmp_path, mesh=False)
    for i, path in enumerate(files):
        with h5py.File(path, "a") as h:
            if parent == "line_sources":
                h.move("dgtd/point_sources", "dgtd/line_sources")
            source = h[f"dgtd/{parent}/src1"]
            source.attrs["start"] = 0 if i == 0 else 5e-12
            source.attrs["stop"] = 1 if i == 0 else 1.2e-8
    with h5py.File(merge_files(files), "r") as h:
        metadata = h[f"dgtd/trace_metadata/{parent}/src1"]
        np.testing.assert_array_equal(metadata["start"][:], [0, 5e-12])
        np.testing.assert_array_equal(metadata["stop"][:], [1, 1.2e-8])


def test_removefiles_rejects_repeated_path_before_publication(tmp_path):
    files = _files(tmp_path, mesh=False)
    target = tmp_path / "result.h5"
    target.write_bytes(b"existing")
    inputs = [*files, files[0]]
    with pytest.raises(ValueError, match="duplicate"):
        merge_files(inputs, target, removefiles=True)
    assert target.read_bytes() == b"existing" and all(path.exists() for path in files)
    with h5py.File(merge_files(inputs, target), "r") as h:
        traces = h["dgtd/rxs/rx1/Hx"]
        np.testing.assert_array_equal(traces[:, 0], traces[:, 2])


def test_delete_guard_requires_entire_frill_history(tmp_path):
    files = _files(tmp_path, mesh=False)
    for i, path in enumerate(files):
        with h5py.File(path, "a") as h:
            h["frills/feed/Vtotal"] = np.arange(5, dtype=float) + i
    target = tmp_path / "result.h5"
    target.write_bytes(b"existing")
    with pytest.raises(ValueError, match="Cannot remove DGTD input.*frills/feed/Vtotal"):
        merge_files(files, target, removefiles=True)
    assert target.read_bytes() == b"existing" and all(path.exists() for path in files)
    with h5py.File(merge_files(files, target), "r") as h:
        assert h["frills/feed/Vtotal"].shape == (4, 2)
    with h5py.File(files[1]) as h:
        assert h["frills/feed/Vtotal"][-1] == 5


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize("mode,component", [("TM", "Ez"), ("TE", "Hz")])
def test_merge_coupled_line_source_scan(tmp_path, mode, component):
    from tests.dgtd.test_coupling2d import _run

    _run(tmp_path / "coupled", mode, "z", scan=True, native=True, local=True)
    files = [tmp_path / f"coupled{i}.h5" for i in (1, 2)]
    merged = merge_files(files)
    with h5py.File(merged) as out:
        dg = out["dgtd"]
        assert dg.attrs["mode"] == f"2D {mode}z"
        pos = dg["trace_metadata/line_sources/src1/Position"][:]
        np.testing.assert_allclose(pos, [[0.16, 0.14, 0], [0.16, 0.14, 0]])
        np.testing.assert_allclose(dg["trace_metadata/rxs/rx1/Position"][:, 0], [0.18, 0.185])
        for i, path in enumerate(files):
            with h5py.File(path) as shot:
                for prefix in ("", "dgtd/"):
                    key = f"{prefix}rxs/rx1/{component}"
                    np.testing.assert_array_equal(out[key][:, i], shot[key][:])
                    assert out[key].attrs["TimeSampleOffset"] == shot[key].attrs["TimeSampleOffset"]

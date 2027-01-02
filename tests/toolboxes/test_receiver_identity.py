"""Identity-routing regressions: same receivers, deliberately permuted rxN."""

from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest

from gprMax.toolboxes.Utilities.receiver_identity import (
    ReceiverCatalogue,
    ReceiverIdentity,
    match_receiver,
    matching_receiver_path,
    receiver_catalogue,
    select_receiver,
)
from gprMax.toolboxes.Utilities.outputfiles_merge import get_output_data, merge_files
from gprMax.toolboxes.Utilities.outputfiles_trace import collect_traces
from gprMax.toolboxes.Marimo.h5_reader import load_file, list_receivers as marimo_receivers
from gprMax.toolboxes.Marimo.trace_matrix import stack_traces, process_trace
from gprMax.toolboxes.SFCW.processing import load_receiver, list_receivers
from gprMax.toolboxes.FMCW.processing import Chirp, process_channel, process_incident_referenced_channel


def write_output(path, names=("zulu", "alpha"), *, new=False, shift=0, subgrid=False):
    with h5py.File(path, "w") as output:
        output.attrs.update(
            Iterations=32,
            dt=2e-11,
            nrx=len(names),
            nsrc=1,
            dx_dy_dz=(0.001,) * 3,
            nx_ny_nz=(100,) * 3,
            Title="identity",
        )
        grid = output.create_group("subgrids/fine") if subgrid else output
        if subgrid:
            grid.attrs.update(dict(output.attrs))
            output.attrs["nrx"] = 0
        if new:
            grid.attrs.update(
                ReceiverOrderSchemaVersion=1, ReceiverOrder="construction", ReceiverLayout="same-test-declarations"
            )
        src = grid.create_group("srcs/src1")
        src.attrs.update(Position=(shift, 0, 0), Type="HertzianDipole")
        excitation = src.create_group("excitation")
        excitation.attrs.update(SampleInterval=2e-11, TimeSampleOffset=0.0)
        excitation["samples"] = np.r_[1.0, np.zeros(31)]
        for index, name in enumerate(names):
            rx = grid.create_group(f"rxs/rx{index+1}")
            marker = 10 if name == "zulu" else 1
            rx.attrs.update(Position=(shift + marker, 0, 0), GridPosition=(marker, 0, 0))
            if name is not None:
                rx.attrs["Name"] = name
            if new:
                rx.attrs.update(BuildIndex=index, NameKind="user")
            for comp in ("Ex", "Ey", "Ez"):
                ds = rx.create_dataset(comp, data=np.r_[0.0, 0.0, marker, np.zeros(29)])
                ds.attrs.update(SampleInterval=2e-11, TimeSampleOffset=0.0)
    return path


@pytest.fixture
def permuted(tmp_path):
    return (write_output(tmp_path / "new.h5", new=True), write_output(tmp_path / "old.h5", ("alpha", "zulu"), shift=3))


def test_named_selection_and_natural_discovery(permuted, tmp_path):
    from gprMax.toolboxes.Optimisation.quantities import read_receiver

    for path in permuted:
        assert load_receiver(path, "name:zulu", "Ez").samples[2] == 10
        assert get_output_data(path, 1, "Ez", receiver_name="zulu")[0][2] == 10
        assert read_receiver(path, "zulu", "Ez").values[2] == 10
    many = write_output(tmp_path / "many.h5", tuple(f"r{i}" for i in range(13)))
    assert list(list_receivers(many)) == [f"/rxs/rx{i}" for i in range(1, 14)]
    assert marimo_receivers(load_file(many)) == [f"rx{i}" for i in range(1, 14)]


@pytest.mark.parametrize("reverse", (False, True))
def test_merge_and_export_follow_identity_and_positions(permuted, tmp_path, reverse):
    files = permuted[::-1] if reverse else permuted
    expected = 1 if reverse else 10
    traces, *_ = collect_traces(files, 1, "Ez")
    assert [trace.samples[2] for trace in traces] == [expected, expected]
    merged = merge_files(files, tmp_path / "merged.h5")
    with h5py.File(merged) as output:
        np.testing.assert_array_equal(output["rxs/rx1/Ez"][2], [expected, expected])
        assert output["trace_metadata/rxs/rx1/InputReceiverPath"].asstr()[:].tolist() == ["rxs/rx1", "rxs/rx2"]
        np.testing.assert_array_equal(
            output["trace_metadata/rxs/rx1/Position"][:, 0], [record.receiver_position[0] for record in traces]
        )


def _add_sheet_sides(path, receiver, masks):
    from types import SimpleNamespace

    from gprMax.impedance_outputs import write_receiver_fields

    with h5py.File(path, "r+") as output:
        primary = output[f"rxs/{receiver}/Ez"]
        primary.attrs["Quantity"] = "Ez"
        if masks:
            sides = np.asarray(masks, dtype=np.uint8)
            values = primary[:][:, None] * sides[None, 1:]
            rx = SimpleNamespace(impedance_fields={"Ez": (sides, values)})
            grid = SimpleNamespace(dl=output.attrs["dx_dy_dz"])
            write_receiver_fields(output, grid, rx, primary, len(primary))


def test_sheet_sides_merge_by_receiver_identity_and_position(permuted, tmp_path):
    # The same named probe moves from bulk to a sheet, then to a four-way crossing.
    bulk = write_output(tmp_path / "bulk.h5", new=True)
    _add_sheet_sides(bulk, "rx1", ())
    _add_sheet_sides(permuted[1], "rx2", (9, 6))
    _add_sheet_sides(permuted[0], "rx1", (1, 2, 4, 8))
    files = [bulk, permuted[1], permuted[0]]
    for path in files:
        assert list(list_receivers(path)) == ["/rxs/rx1", "/rxs/rx2"]
        assert load_receiver(path, "name:zulu", "Ez").samples[2] == 10
        assert marimo_receivers(load_file(path)) == ["rx1", "rx2"]
    merged = merge_files(files, tmp_path / "scan.h5", removefiles=True)
    assert all(not path.exists() for path in files)
    np.testing.assert_array_equal(get_output_data(merged, 1, "Ez")[0][2], [10, 10, 10])
    with h5py.File(merged) as output:
        primary = output["rxs/rx1/Ez"]
        extra = output[primary.attrs["ExtraTraces"]]
        assert extra.name == "/impedance_fields/rxs/rx1/Ez"
        assert extra.attrs["PrimaryDataset"] == primary.name
        assert extra.attrs["TimeSampleOffset"] == primary.attrs["TimeSampleOffset"]
        assert extra.attrs["SampleInterval"] == primary.attrs["SampleInterval"]
        assert extra.shape == (32, 3, 3)
        np.testing.assert_array_equal(primary.attrs["RegionMask"], [0, 9, 1])
        np.testing.assert_array_equal(extra.attrs["RegionMasks"], [[0, 0, 0], [6, 0, 0], [2, 4, 8]])
        assert np.isnan(extra[:, 0]).all() and np.isnan(extra[:, 1, 1:]).all()
        np.testing.assert_array_equal(extra[2, 1, 0], 60)
        np.testing.assert_array_equal(extra[2, 2], [20, 40, 80])
        assert "ExtraTraces" not in output["rxs/rx2/Ez"].attrs


@pytest.mark.parametrize("missing", [True, False])
def test_bad_sheet_link_preserves_originals(tmp_path, missing):
    path = write_output(tmp_path / "scan1.h5")
    _add_sheet_sides(path, "rx1", (9, 6))
    with h5py.File(path, "r+") as output:
        if missing:
            del output["impedance_fields/rxs/rx1/Ez"]
        else:
            output["impedance_fields/rxs/rx1/Ez"].attrs["PrimaryDataset"] = "/rxs/rx2/Ez"
    merged = tmp_path / "scan.h5"
    with pytest.raises(ValueError, match="ExtraTraces|impedance trace"):
        merge_files([path], merged, removefiles=True)
    assert path.exists() and not merged.exists()


def test_marimo_stack_and_live_reader_follow_first_identity(permuted):
    files = [load_file(path) for path in permuted]
    result = stack_traces(files, "Ez", "rx1")
    assert not result["warnings"]
    np.testing.assert_array_equal(result["matrix"][2], [10, 10])
    first = process_trace(files[0], "Ez", None, "rx1")
    second = process_trace(files[1], "Ez", 32, "rx1", expected_identity=first["identity"])
    assert second["receiver"] == "rx2"
    assert second["array"][2] == 10


def test_fmcw_background_and_incident_follow_identity(permuted):
    chirp = Chirp(0.1e9, 1.1e9, 1e-3, 16)
    target, background = permuted
    response = process_channel(target, chirp, background_filename=background, receiver_path="name:zulu", component="Ez")
    np.testing.assert_array_equal(response.response, 0)
    assert response.background.receiver.path == "/rxs/rx2/Ez"
    incident = process_incident_referenced_channel(target, background, chirp, receiver_path="/rxs/rx1", component="Ez")
    np.testing.assert_array_equal(incident.response, 0)
    # A different incident/reference point is legitimate only when explicitly selected.
    explicit = process_channel(
        target,
        chirp,
        background_filename=background,
        receiver_path="/rxs/rx1",
        component="Ez",
        background_receiver_path="/rxs/rx1",
    )
    assert np.max(np.abs(explicit.response)) > 8


@pytest.mark.parametrize("names", [("different", "other"), ("zulu", "zulu"), (None, None)])
def test_ambiguous_cross_file_inputs_fail_before_merge_write(permuted, tmp_path, names):
    bad = write_output(tmp_path / "bad.h5", names)
    destination = tmp_path / "must-survive.h5"
    destination.write_bytes(b"do not truncate")
    with pytest.raises(ValueError, match="identity"):
        merge_files([permuted[0], bad], destination)
    assert destination.read_bytes() == b"do not truncate"
    with pytest.raises(ValueError, match="identity"):
        collect_traces([permuted[0], bad], 1, "Ez")
    stack = stack_traces([load_file(permuted[0]), load_file(bad)], "Ez", "rx1")
    assert len(stack["warnings"]) == 1
    assert stack["matrix"].shape == (32, 1)


def test_construction_identity_tracks_moving_generated_names():
    first = ReceiverIdentity(
        "rxs/rx1", "Rx(1,0,0)", name_kind="generated", build_index=0, layout="layout", name_unique=True, count=2
    )
    second = replace(first, name="Rx(2,0,0)")
    crossed = replace(first, path="rxs/rx2", build_index=1)
    assert match_receiver(first, {second.path: second, crossed.path: crossed}) == second
    duplicate = replace(first, name="duplicate", name_kind="user", name_unique=False)
    assert match_receiver(duplicate, {duplicate.path: duplicate}) == duplicate
    with pytest.raises(ValueError, match="identity"):
        match_receiver(duplicate, {duplicate.path: replace(duplicate, layout="different")})


def test_study_identity_is_authoritative_and_unique():
    first = ReceiverIdentity("rxs/rx1", "old", "moving", study_unique=True)
    other = replace(first, path="rxs/rx2", name="new")
    assert match_receiver(first, {other.path: other}) == other
    with pytest.raises(ValueError, match="StudyID"):
        match_receiver(first, {first.path: first, other.path: other})


def test_subgrid_matching_stays_in_its_namespace(tmp_path):
    first = write_output(tmp_path / "a.h5", new=True, subgrid=True)
    second = write_output(tmp_path / "b.h5", ("alpha", "zulu"), subgrid=True)
    traces, *_ = collect_traces([first, second], 1, "Ez", grid_path="subgrids/fine")
    assert [trace.samples[2] for trace in traces] == [10, 10]
    merged = merge_files([first, second], tmp_path / "sub.h5")
    with h5py.File(merged) as output:
        np.testing.assert_array_equal(output["subgrids/fine/rxs/rx1/Ez"][2], [10, 10])


def test_duplicate_metadata_or_explicit_name_is_rejected(tmp_path):
    path = write_output(tmp_path / "dup.h5", ("same", "same"), new=True)
    with h5py.File(path, "r+") as output:
        catalogue = receiver_catalogue(output)
        with pytest.raises(ValueError, match="2 matches"):
            select_receiver(catalogue, "name:same")
        assert select_receiver(catalogue, "build:1").path == "rxs/rx2"
        output["rxs/rx2"].attrs["BuildIndex"] = 0
        with pytest.raises(ValueError, match="duplicate"):
            receiver_catalogue(output)


def test_legacy_comparison_matches_receiver_not_group_number(permuted):
    from testing.diff_output_files import diff_output_files

    _, differences = diff_output_files(*permuted)
    np.testing.assert_array_equal(differences, 0)


def test_matching_receiver_path_supports_relative_and_subgrid_paths(permuted, tmp_path):
    reference, target = permuted
    root_paths = [
        "/rxs/rx1",
        "rxs/rx1",
        "/rxs/rx1/",
        "rxs/rx1/",
        Path("/rxs/rx1"),
        Path("rxs/rx1"),
    ]
    for path in root_paths:
        assert matching_receiver_path(reference, path, target) == "/rxs/rx2"

    sub_ref = write_output(tmp_path / "sub_ref.h5", ("zulu", "alpha"), new=True, subgrid=True)
    sub_tgt = write_output(tmp_path / "sub_tgt.h5", ("alpha", "zulu"), subgrid=True)
    subgrid_paths = [
        "/subgrids/fine/rxs/rx1",
        "subgrids/fine/rxs/rx1",
        "/subgrids/fine/rxs/rx1/",
        "subgrids/fine/rxs/rx1/",
        Path("/subgrids/fine/rxs/rx1"),
        Path("subgrids/fine/rxs/rx1"),
    ]
    for path in subgrid_paths:
        assert matching_receiver_path(sub_ref, path, sub_tgt) == "/subgrids/fine/rxs/rx2"


def test_matching_receiver_path_validates_path_and_grid(permuted, tmp_path):
    reference, target = permuted
    for bad_path in (
        "not_a_receiver",
        "/rxs/",
        "rxs/",
        "",
        "/rxs/rx1/Ez",
        "/subgrids/fine/rxs/rx1/Ez",
    ):
        with pytest.raises(ValueError, match="Not a public receiver path"):
            matching_receiver_path(reference, bad_path, target)

    with pytest.raises(ValueError, match="Receiver grid /subgrids/missing is not present in"):
        matching_receiver_path(reference, "/subgrids/missing/rxs/rx1", target)

    sub_ref = write_output(tmp_path / "sub_ref_missing.h5", new=True, subgrid=True)
    with pytest.raises(ValueError, match="Receiver grid /subgrids/fine is not present in"):
        matching_receiver_path(sub_ref, "/subgrids/fine/rxs/rx1", target)


def test_receiver_catalogue_empty_grid(tmp_path):
    empty_file = tmp_path / "empty.h5"
    with h5py.File(empty_file, "w") as output:
        output.attrs.update(Title="empty")
        catalogue = receiver_catalogue(output)
        assert isinstance(catalogue, ReceiverCatalogue)
        assert len(catalogue) == 0
        assert catalogue.names == {}
        assert catalogue.studies == {}
        assert catalogue.ordinals == {}


def test_reframe_ignores_only_solver_duration(tmp_path, monkeypatch):
    from shutil import which
    from types import SimpleNamespace

    pytest.importorskip("reframe")
    import reframe.utility.sanity as sn
    from reframe.core.exceptions import SanityError
    from reframe_tests.tests import regression_checks as checks

    monkeypatch.setattr(checks, "runtime", lambda: SimpleNamespace(system=SimpleNamespace(name="local")))
    paths = [tmp_path / "first.h5", tmp_path / "second.h5"]
    position = np.array([1.0, np.nan, 3.0])
    for i, path in enumerate(paths):
        with h5py.File(path, "w") as out:
            out.attrs.update(Iterations=3, time_loop_seconds=0.5 + i)
            out.create_dataset("rxs/rx1/Ex", data=[0.1, 0.2, 0.3]).attrs["Position"] = position
            dg = out.create_group("dgtd")
            dg.attrs.update(dt=0.01, time_loop_seconds=0.5 + i)
            rx = dg.create_dataset("rxs/rx1/Ez", data=[0.1, 0.2, 0.3])
            rx.attrs["Position"] = [1.0, 2.0, 3.0]
            out["trace_metadata/time_loop_seconds"] = [1.0, 2.0 + i]

    check = checks.H5RegressionCheck(*paths)
    assert check._comparison_options() == [
        "--exclude-attribute", "/", "--exclude-attribute", "/dgtd",
        "--exclude-path", "/trace_metadata/time_loop_seconds",
    ]
    if which("h5diff"):
        assert sn.evaluate(check.run())
    for path, name in [("/", "Iterations"), ("/dgtd", "dt"), ("/dgtd/rxs/rx1/Ez", "Position")]:
        with h5py.File(paths[0], "a") as changed:
            attrs = changed[path].attrs
            original = attrs[name]
            attrs[name] = original + 1
        with pytest.raises(SanityError, match="Different HDF5 metadata"):
            check.run()
        with h5py.File(paths[0], "a") as changed:
            changed[path].attrs[name] = original
    if which("h5diff"):
        # Root timing exclusions must leave receiver attributes visible to h5diff.
        # Change a finite coordinate and the NaN coordinate independently.
        for index in (0, 1):
            altered = position.copy()
            altered[index] = 42.0
            with h5py.File(paths[0], "a") as changed:
                changed["rxs/rx1/Ex"].attrs["Position"] = altered
            with pytest.raises(SanityError):
                sn.evaluate(check.run())
        with h5py.File(paths[0], "a") as changed:
            changed["rxs/rx1/Ex"].attrs["Position"] = position
        assert sn.evaluate(check.run())
        with h5py.File(paths[0], "a") as changed:
            changed["dgtd/rxs/rx1/Ez"][0] = 42.0
        with pytest.raises(SanityError):
            sn.evaluate(check.run())


def test_reframe_resolves_paths_after_files_exist(permuted, monkeypatch):
    from types import SimpleNamespace

    pytest.importorskip("reframe")
    from reframe_tests.tests import regression_checks as checks
    import reframe.utility.sanity as sn

    monkeypatch.setattr(checks, "runtime", lambda: SimpleNamespace(system=SimpleNamespace(name="local")))
    captured = []

    def run(command):
        captured.append(command)
        return SimpleNamespace(returncode=0, stdout="", stderr="", args=command)

    monkeypatch.setattr(checks.osext, "run_command", run)
    check = checks.ReceiverRegressionCheck(permuted[0], permuted[1], "rx1")
    assert sn.evaluate(check.run())
    assert captured[0][-4:] == [str(permuted[0]), str(permuted[1]), "rxs/rx1", "rxs/rx2"]
    assert check.objects == []

    from reframe.core.exceptions import SanityError

    monkeypatch.setattr(
        checks.osext,
        "run_command",
        lambda command: SimpleNamespace(
            returncode=2,
            stdout="",
            stderr="h5diff could not read the file",
            args=command,
        ),
    )
    with pytest.raises(SanityError, match="could not read"):
        sn.evaluate(check.run())
    assert check.objects == []

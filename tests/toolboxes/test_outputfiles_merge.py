# Copyright (C) 2015-2026: The University of Edinburgh, United Kingdom
#
# This file is part of the gprMax source code base.
#
# gprMax is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# gprMax is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with gprMax. If not, see <https://www.gnu.org/licenses/>.

import os
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from gprMax.toolboxes.Utilities.outputfiles_merge import get_output_data, main, merge_files


@pytest.mark.parametrize(
    "attribute, first, second",
    [
        ("coupling_mode", "refining_hsg", "refining_shsg"),
        ("coupling_mode", "equal_resolution_shsg", "equal_resolution"),
        ("coupling_mode", None, "refining_shsg"),
        ("filter", False, True),
        ("CellIndexOrigin", None, [0.1, 0.2, 0.3]),
        ("dx_dy_dz", [0.001] * 3, [0.002] * 3),
        ("nx_ny_nz", None, [30, 40, 50]),
        ("shsg_main_loss_EH", [0, 0.0375], [0, 0.1]),
        ("shsg_fine_loss_EH", [0.1, 0.1], [0.1, 0.2]),
    ],
)
def test_merge_rejects_incompatible_subgrid_provenance(tmp_path, attribute, first, second):
    paths = [tmp_path / "left.h5", tmp_path / "right.h5"]
    for path, value in zip(paths, (first, second)):
        _write_output(path)
        if value is not None:
            with h5py.File(path, "r+") as f:
                f["subgrids/fine"].attrs[attribute] = value
    for pair in (paths, paths[::-1]):
        with pytest.raises(ValueError, match=attribute):
            merge_files(pair, merged_outputfile=tmp_path / "combined.h5")


def _write_output(
    filename, offset=0, iterations=3, dtype=np.float64, record=True, trace_offset=0.0
):
    with h5py.File(filename, "w") as output:
        output.attrs["Title"] = "merge test"
        output.attrs["Iterations"] = iterations
        output.attrs["nrx"] = 1
        output.attrs["dt"] = 1e-10
        source = output.create_group("srcs/src1")
        source.attrs["Position"] = (0.5 + offset, 1.0, 1.5)
        source.attrs["GridPosition"] = (5 + offset, 10, 15)
        receiver = output.create_group("rxs/rx1")
        receiver.attrs["Name"] = "surface"
        receiver.attrs["Position"] = (1.0 + offset, 2.0, 3.0)
        receiver.attrs["GridPosition"] = (10 + offset, 20, 30)
        if record:
            field = receiver.create_dataset(
                "Ez", data=np.asarray(np.arange(iterations) + offset, dtype=dtype)
            )
            field.attrs["SampleInterval"] = 1e-10
            field.attrs["TimeSampleOffset"] = trace_offset
            field.attrs["Quantity"] = "Ez"
        else:
            receiver.attrs["Recorded"] = False

        port = output.create_group("ports/receive")
        port.attrs["Name"] = "receive"
        port.attrs["Position"] = (1.5 + offset, 2.0, 3.0)
        port.attrs["GridPosition"] = (15 + offset, 20, 30)
        port.attrs["PortMode"] = "resistive_thevenin"
        port.attrs["TimeSampleOffset"] = 0.5e-10
        port.create_dataset("time", data=(np.arange(iterations - 1) + 0.5) * 1e-10)
        port.create_dataset(
            "Vtotal",
            data=np.asarray(np.arange(iterations - 1) + 100 * offset, dtype=dtype),
        )

        transmission_line = output.create_group("tls/tl1")
        transmission_line.attrs["Position"] = (2.5 + offset, 2.0, 3.0)
        transmission_line.attrs["TimeVoltageOffset"] = 0.0
        transmission_line.create_dataset("time_voltage", data=np.arange(iterations) * 1e-10)
        transmission_line.create_dataset(
            "Vtotal",
            data=np.asarray(np.arange(iterations) + 200 * offset, dtype=dtype),
        )

        frill = output.create_group("frills/frill1")
        frill.attrs["Position"] = (3.5 + offset, 2.0, 3.0)
        frill.attrs["TimeOffset"] = 0.0
        frill.create_dataset("time", data=np.arange(iterations) * 1e-10)
        frill.create_dataset(
            "Vtotal",
            data=np.asarray(np.arange(iterations + 1) + 300 * offset, dtype=dtype),
        )

        subgrid = output.create_group("subgrids/fine")
        subgrid.attrs["Iterations"] = 2 * iterations
        subgrid.attrs["nrx"] = 1
        subgrid.attrs["dt"] = 0.5e-10
        subgrid_receiver = subgrid.create_group("rxs/rx1")
        subgrid_receiver.attrs["Name"] = "fine surface"
        subgrid_receiver.attrs["Position"] = (2.0 + offset, 3.0, 4.0)
        subgrid_receiver.create_dataset(
            "Ex", data=np.asarray(np.arange(2 * iterations) + 10 * offset, dtype=dtype)
        )
        subgrid_port = subgrid.create_group("ports/subgrid_receive")
        subgrid_port.attrs["Position"] = (4.0 + offset, 5.0, 6.0)
        subgrid_port.attrs["TimeSampleOffset"] = 0.25e-10
        subgrid_port.create_dataset("time", data=(np.arange(2 * iterations - 1) + 0.5) * 0.5e-10)
        subgrid_port.create_dataset(
            "Vtotal",
            data=np.asarray(
                np.arange(2 * iterations - 1) + 400 * offset,
                dtype=dtype,
            ),
        )


@pytest.mark.parametrize("path, kind", [
    ("tls/tl1", "TransmissionLine"), ("frills/frill1", "MagneticFrillSource"),
])
def test_rigid_subgrid_translation_preserves_feed_identity(tmp_path, path, kind):
    files = [tmp_path / "one.h5", tmp_path / "two.h5"]
    ids = [f"{kind}(45,48,51)", f"{kind}(48,48,51)"]
    for i, filename in enumerate(files):
        _write_output(filename)
        with h5py.File(filename, "r+") as f:
            grid = f["subgrids/fine"]
            grid.attrs["CellIndexOrigin"] = (0.030 + 0.003 * i, 0.030, 0.030)
            grid.attrs["dx_dy_dz"] = (0.001,) * 3
            grid.attrs["nx_ny_nz"] = (60,) * 3
            feed = grid.create_group(path)
            feed.attrs["ID"] = ids[i]
            feed.attrs["GridPosition"] = (15, 18, 21)
            feed.attrs["Position"] = (0.045 + 0.003 * i, 0.048, 0.051)
            feed.attrs["Polarisation"] = "z"
            feed.attrs["ReferenceImpedance"] = 50
            feed["Vtotal"] = np.arange(7) + i

    merged = merge_files(files, tmp_path / "merged.h5")
    with h5py.File(merged, "r") as f:
        grid = f["subgrids/fine"]
        assert "ID" not in grid[path].attrs
        assert list(grid[f"trace_metadata/{path}/ID"].asstr()[:]) == ids
        np.testing.assert_array_equal(grid[f"{path}/Vtotal"][:, 1], np.arange(6) + 1)

    for attr, value in (
        ("ID", "other"), ("GridPosition", (16, 18, 21)),
        ("Polarisation", "x"), ("ReferenceImpedance", 75),
    ):
        with h5py.File(files[1], "r+") as f:
            attrs = f[f"subgrids/fine/{path}"].attrs
            original = attrs[attr]
            attrs[attr] = value
        with pytest.raises(ValueError, match="Voltage-port metadata"):
            merge_files(files, tmp_path / "invalid.h5")
        with h5py.File(files[1], "r+") as f:
            f[f"subgrids/fine/{path}"].attrs[attr] = original


def test_merge_preserves_receiver_metadata_and_subgrid_outputs(tmp_path):
    files = [tmp_path / "model1.h5", tmp_path / "model2.h5"]
    _write_output(files[0])
    _write_output(files[1], offset=1)

    # Mix a legacy N-sample line with a native N+1 history. The final
    # solver endpoint must never appear in the three-row matrix below.
    with h5py.File(files[1], "a") as output:
        line = output["tls/tl1"]
        values = line["Vtotal"][:]
        del line["Vtotal"]
        line["Vtotal"] = np.append(values, -999.0)

    merged = merge_files(files)

    main, _ = get_output_data(merged, 1, "Ez")
    fine, _ = get_output_data(merged, 1, "Ex", "subgrids/fine")
    voltage, _ = get_output_data(merged, 1, "Vtotal", trace_group="ports/receive")
    fine_voltage, _ = get_output_data(
        merged,
        1,
        "Vtotal",
        "subgrids/fine",
        "ports/subgrid_receive",
    )
    np.testing.assert_array_equal(main, [[0, 1], [1, 2], [2, 3]])
    np.testing.assert_array_equal(fine[:, 1] - fine[:, 0], np.full(6, 10))
    np.testing.assert_array_equal(voltage, [[0, 100], [1, 101]])
    np.testing.assert_array_equal(fine_voltage[:, 1] - fine_voltage[:, 0], np.full(5, 400))
    with h5py.File(merged, "r") as output:
        assert output["rxs/rx1"].attrs["Name"] == "surface"
        np.testing.assert_array_equal(output["rxs/rx1"].attrs["Position"], [1, 2, 3])
        assert output["rxs/rx1/Ez"].attrs["SampleInterval"] == 1e-10
        assert output["rxs/rx1/Ez"].attrs["TimeSampleOffset"] == 0.0
        assert output.attrs["MergedOutput"]
        assert output.attrs["MergedOutputSchemaVersion"] == 2
        assert output.attrs["ntraces"] == 2
        np.testing.assert_array_equal(
            output["trace_metadata/rxs/rx1/Position"],
            [[1, 2, 3], [2, 2, 3]],
        )
        np.testing.assert_array_equal(
            output["trace_metadata/srcs/src1/Position"],
            [[0.5, 1, 1.5], [1.5, 1, 1.5]],
        )
        np.testing.assert_array_equal(
            output["trace_metadata/rxs/rx1/GridPosition"],
            [[10, 20, 30], [11, 20, 30]],
        )
        np.testing.assert_array_equal(
            output["tls/tl1/Vtotal"],
            [[0, 200], [1, 201], [2, 202]],
        )
        # The extra raw frill endpoint is not a physical FDTD output sample.
        np.testing.assert_array_equal(
            output["frills/frill1/Vtotal"],
            [[0, 300], [1, 301], [2, 302]],
        )
        assert output["ports/receive/Vtotal"].attrs["Units"] == "V"
        assert output["ports/receive"].attrs["MergedTimeDomainOnly"]
        np.testing.assert_array_equal(
            output["trace_metadata/ports/receive/Position"],
            [[1.5, 2, 3], [2.5, 2, 3]],
        )
        assert [name.decode() for name in output["trace_metadata/InputFiles"]] == [
            "model1.h5",
            "model2.h5",
        ]


def test_merge_rejects_inconsistent_iterations(tmp_path):
    files = [tmp_path / "model1.h5", tmp_path / "model2.h5"]
    _write_output(files[0])
    _write_output(files[1], iterations=4)

    destination = tmp_path / "merged.h5"
    with pytest.raises(ValueError, match="Inconsistent Iterations"):
        merge_files(files, destination)

    assert not destination.exists()


def test_merge_rejects_files_without_receiver_ascans(tmp_path):
    filename = tmp_path / "frequency_only.h5"
    with h5py.File(filename, "w") as output:
        output.attrs["Iterations"] = 3
        output.attrs["nrx"] = 0
        output.attrs["dt"] = 1e-10
        output.create_dataset("study/frequency", data=[1e9, 2e9])
        output.create_dataset("study/S", data=np.ones(2, dtype=np.complex128))

    with pytest.raises(ValueError, match="does not merge frequency-domain"):
        merge_files([filename])


@pytest.mark.parametrize("dataset, length", [("Vtotal", 2), ("Vtotal", 5), ("time_voltage", 4)])
def test_merge_rejects_invalid_transmission_line_history(tmp_path, dataset, length):
    source = tmp_path / "model1.h5"
    _write_output(source, iterations=3)
    with h5py.File(source, "a") as output:
        line = output["tls/tl1"]
        del line[dataset]
        line[dataset] = np.arange(length, dtype=float)
    with pytest.raises(ValueError, match=f"tls/tl1/{dataset}"):
        merge_files([source], tmp_path / "merged.h5")


def test_merge_accepts_terminal_voltage_without_point_receiver(tmp_path):
    files = [tmp_path / "antenna1.h5", tmp_path / "antenna2.h5"]
    for index, filename in enumerate(files):
        with h5py.File(filename, "w") as output:
            output.attrs["Iterations"] = 4
            output.attrs["nrx"] = 0
            output.attrs["dt"] = 1e-10
            port = output.create_group("ports/passive_antenna")
            port.attrs["Position"] = (index, 0, 0)
            port.attrs["TimeSampleOffset"] = 0.5e-10
            port.create_dataset("time", data=(np.arange(3) + 0.5) * 1e-10)
            port.create_dataset(
                "Vtotal", data=np.asarray(np.arange(3) + 10 * index, dtype=np.float32)
            )
            port.create_dataset("S11", data=np.ones(2, dtype=np.complex64))

    merged = merge_files(files)
    voltage, dt = get_output_data(
        merged,
        1,
        "Vtotal",
        trace_group="ports/passive_antenna",
    )

    np.testing.assert_array_equal(voltage, [[0, 10], [1, 11], [2, 12]])
    assert dt == 1e-10
    with h5py.File(merged, "r") as output:
        assert "S11" not in output["ports/passive_antenna"]
        assert output.attrs["nrx"] == 0


def test_merge_ignores_non_receiver_frequency_outputs(tmp_path):
    files = [tmp_path / "model1.h5", tmp_path / "model2.h5"]
    for index, filename in enumerate(files):
        _write_output(filename, offset=index)
        with h5py.File(filename, "a") as output:
            output.create_dataset("ntff/surface/frequency/frequencies", data=[1e9])
            output.create_dataset("ntff/surface/frequency/Etheta", data=[1 + 2j])

    merged = merge_files(files)
    with h5py.File(merged, "r") as output:
        assert "ntff" not in output
        np.testing.assert_array_equal(output["rxs/rx1/Ez"], [[0, 1], [1, 2], [2, 3]])


def test_merge_rejects_non_time_domain_receiver_dataset(tmp_path):
    files = [tmp_path / "model1.h5", tmp_path / "model2.h5"]
    for filename in files:
        _write_output(filename)
        with h5py.File(filename, "a") as output:
            output["rxs/rx1"].create_dataset("S11", data=np.ones(3, dtype=np.complex128))

    with pytest.raises(ValueError, match="not a supported time-domain receiver component"):
        merge_files(files)


def test_merge_rejects_merged_file_as_an_ascan(tmp_path):
    files = [tmp_path / "model1.h5", tmp_path / "model2.h5"]
    _write_output(files[0])
    _write_output(files[1], offset=1)
    merged = merge_files(files)

    with pytest.raises(ValueError, match="original one-dimensional A-scan"):
        merge_files([merged], tmp_path / "merged_twice.h5")


def test_merge_rejects_mixed_precision(tmp_path):
    files = [tmp_path / "model1.h5", tmp_path / "model2.h5"]
    _write_output(files[0], dtype=np.float32)
    _write_output(files[1], offset=1, dtype=np.float64)

    with pytest.raises(ValueError, match="Inconsistent dtype"):
        merge_files(files)


def test_merge_stores_unrecorded_input_as_nan_column(tmp_path):
    files = [tmp_path / "model1.h5", tmp_path / "model2.h5"]
    _write_output(files[0])
    _write_output(files[1], offset=1, record=False)

    merged = merge_files(files)

    data, _ = get_output_data(merged, 1, "Ez")
    np.testing.assert_array_equal(data[:, 0], [0, 1, 2])
    assert np.isnan(data[:, 1]).all()
    with h5py.File(merged, "r") as output:
        assert "Recorded" not in output["rxs/rx1"].attrs
        np.testing.assert_array_equal(output["trace_metadata/rxs/rx1/Recorded"], [True, False])
    with pytest.raises(ValueError, match="was not recorded"):
        get_output_data(files[1], 1, "Ez")


def test_merge_keeps_receiver_muted_in_every_input(tmp_path):
    files = [tmp_path / "model1.h5", tmp_path / "model2.h5"]
    _write_output(files[0], record=False)
    _write_output(files[1], offset=1, record=False)

    merged = merge_files(files)

    with h5py.File(merged, "r") as output:
        receiver = output["rxs/rx1"]
        assert receiver.attrs["Name"] == "surface"
        assert not receiver.attrs["Recorded"]
        assert list(receiver.keys()) == []
        np.testing.assert_array_equal(output["trace_metadata/rxs/rx1/Recorded"], [False, False])
    with pytest.raises(ValueError, match="was not recorded"):
        get_output_data(merged, 1, "Ez")


def test_merge_templates_from_first_recorded_input(tmp_path):
    files = [tmp_path / "model1.h5", tmp_path / "model2.h5"]
    _write_output(files[0], record=False)
    _write_output(files[1], offset=1)

    merged = merge_files(files)

    data, _ = get_output_data(merged, 1, "Ez")
    assert np.isnan(data[:, 0]).all()
    np.testing.assert_array_equal(data[:, 1], [1, 2, 3])
    with h5py.File(merged, "r") as output:
        assert "Recorded" not in output["rxs/rx1"].attrs
        np.testing.assert_array_equal(output["trace_metadata/rxs/rx1/Recorded"], [False, True])


def test_merge_rejects_invalid_first_recorded_trace_after_muted_input(tmp_path):
    files = [tmp_path / "model1.h5", tmp_path / "model2.h5"]
    _write_output(files[0], record=False)
    _write_output(files[1], offset=1)
    with h5py.File(files[1], "r+") as output:
        del output["rxs/rx1/Ez"]
        field = output["rxs/rx1"].create_dataset("Ez", data=np.asarray([1.0]))
        field.attrs.update(SampleInterval=1e-10, TimeSampleOffset=0.0, Quantity="Ez")

    with pytest.raises(ValueError, match="shape \\(1,\\); expected \\(3,\\)"):
        merge_files(files)


def test_merge_rejects_later_recorded_trace_after_muted_input(tmp_path):
    files = [tmp_path / "model1.h5", tmp_path / "model2.h5", tmp_path / "model3.h5"]
    _write_output(files[0], record=False)
    _write_output(files[1], offset=1)
    _write_output(files[2], offset=2, trace_offset=0.5e-10)

    with pytest.raises(ValueError, match="TimeSampleOffset differs"):
        merge_files(files)


def test_merge_rejects_short_later_trace_after_muted_input(tmp_path):
    files = [tmp_path / "model1.h5", tmp_path / "model2.h5", tmp_path / "model3.h5"]
    _write_output(files[0], record=False)
    _write_output(files[1], offset=1)
    _write_output(files[2], offset=2)
    with h5py.File(files[2], "r+") as output:
        del output["rxs/rx1/Ez"]
        field = output["rxs/rx1"].create_dataset("Ez", data=np.asarray([1.0]))
        field.attrs.update(SampleInterval=1e-10, TimeSampleOffset=0.0, Quantity="Ez")

    with pytest.raises(ValueError, match="shape \\(1,\\); expected \\(3,\\)"):
        merge_files(files)


def test_get_output_data_missing_nrx_raises_value_error(tmp_path):
    filename = tmp_path / "no_nrx.h5"
    with h5py.File(filename, "w") as output:
        output.attrs["Iterations"] = 3
        output.attrs["dt"] = 1e-10

    with pytest.raises(ValueError, match="No receivers found"):
        get_output_data(filename, 1, "Ez")


def test_get_output_data_nonexistent_grid_path_raises_value_error(tmp_path):
    filename = tmp_path / "model.h5"
    _write_output(filename)

    with pytest.raises(ValueError, match="Grid path 'subgrids/nonexistent' was not found"):
        get_output_data(filename, 1, "Ez", grid_path="subgrids/nonexistent")


def test_get_output_data_receiver_name_error_description(tmp_path):
    filename = tmp_path / "model.h5"
    _write_output(filename)

    with pytest.raises(
        ValueError, match="is not a supported real time-domain output for receiver 'surface'"
    ):
        get_output_data(filename, 1, "invalid_comp", receiver_name="surface")


def test_get_output_data_receiver_name_selection(tmp_path):
    filename = tmp_path / "model.h5"
    _write_output(filename)

    data, dt = get_output_data(filename, 1, "Ez", receiver_name="surface")
    np.testing.assert_array_equal(data, [0, 1, 2])
    assert dt == 1e-10


@pytest.mark.parametrize("folder", ["survey", "survey[1]"])
def test_cli_merges_only_the_named_series(tmp_path, folder):
    directory = tmp_path / folder
    directory.mkdir()
    for number in range(1, 4):
        _write_output(directory / f"cylinder_Bscan_2D{number}.h5", number)
    for number in range(1, 3):
        _write_output(directory / f"cylinder_Bscan_2D_study{number}.h5", number)

    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2]))
    subprocess.run(
        [
            sys.executable,
            "-m",
            "gprMax.toolboxes.Utilities.outputfiles_merge",
            str(directory / "cylinder_Bscan_2D"),
            "--remove-files",
        ],
        check=True,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )

    with h5py.File(directory / "cylinder_Bscan_2D_merged.h5", "r") as merged:
        assert merged["rxs/rx1/Ez"].shape == (3, 3)
    assert sorted(path.name for path in directory.glob("*.h5")) == [
        "cylinder_Bscan_2D_merged.h5",
        "cylinder_Bscan_2D_study1.h5",
        "cylinder_Bscan_2D_study2.h5",
    ]


def test_main_accepts_argv_and_keeps_sources_by_default(tmp_path):
    for number in range(1, 3):
        _write_output(tmp_path / f"bscan{number}.h5", number)

    exit_code = main([str(tmp_path / "bscan")])

    assert exit_code == 0
    merged_path = tmp_path / "bscan_merged.h5"
    assert merged_path.exists()
    with h5py.File(merged_path, "r") as merged:
        assert merged["rxs/rx1/Ez"].shape == (3, 2)
    assert (tmp_path / "bscan1.h5").exists()
    assert (tmp_path / "bscan2.h5").exists()


def test_main_supports_output_file_and_remove_files(tmp_path):
    for number in range(1, 3):
        _write_output(tmp_path / f"bscan{number}.h5", number)
    output_file = tmp_path / "custom_dir" / "merged_output.h5"
    output_file.parent.mkdir()

    exit_code = main([str(tmp_path / "bscan"), "-o", str(output_file), "--remove-files"])

    assert exit_code == 0
    assert output_file.exists()
    with h5py.File(output_file, "r") as merged:
        assert merged["rxs/rx1/Ez"].shape == (3, 2)
    assert not (tmp_path / "bscan1.h5").exists()
    assert not (tmp_path / "bscan2.h5").exists()


def test_main_no_matching_files_raises_system_exit(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc_info:
        main([str(tmp_path / "nonexistent")])

    assert exc_info.value.code == 2
    assert "No output files match" in capsys.readouterr().err

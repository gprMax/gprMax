# Copyright (C) 2015-2026: The University of Edinburgh, United Kingdom
#
# This file is part of the gprMax source code base.
#
# gprMax is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

import h5py
import numpy as np
import pytest

from gprMax.toolboxes.Utilities.outputfiles_touchstone import export_touchstone, main


def _write_study(filename, port_count=2):
    frequency = np.array([1e9, 2e9, 3e9, 4e9])
    reference = 45 + 30 * np.arange(port_count)
    scattering = np.arange(frequency.size * port_count**2).reshape(-1, port_count, port_count)
    scattering = (scattering + 1 - 1j * scattering) / (2 * scattering.size)
    scattering[2, 0, 0] = np.nan
    valid = np.ones(scattering.shape, dtype=bool)
    valid[1, 0, -1] = False
    with h5py.File(filename, "w") as study:
        study.attrs["StudyType"] = "port"
        study.attrs["Complete"] = True
        study["frequency"] = frequency
        study["reference_impedance"] = reference
        study["port_ids"] = [f"port_{index}".encode("ascii") for index in range(port_count)]
        study["S"] = scattering
        study["valid_S"] = valid
        study["S_source"] = np.zeros_like(scattering)
    return frequency, reference, scattering


def _read_network_rows(filename):
    contents = filename.read_text(encoding="ascii")
    network_data = contents.split("[Network Data]\n", 1)[1].removesuffix("[End]\n")
    return np.loadtxt(network_data.splitlines(), ndmin=2)


def test_export_two_port_order_reference_and_valid_frequencies(tmp_path):
    source = tmp_path / "antenna_study.h5"
    frequency, _, scattering = _write_study(source)

    summary = export_touchstone(source)

    assert summary.outputfile == tmp_path / "antenna_study.s2p"
    assert summary.port_count == 2
    assert summary.frequency_count == 2
    assert summary.skipped_frequencies == 2
    contents = summary.outputfile.read_text(encoding="ascii")
    assert contents.startswith(
        "[Version] 2.0\n"
        "# Hz S RI R 45\n"
        "[Number of Ports] 2\n"
        "[Two-Port Data Order] 21_12\n"
        "[Number of Frequencies] 2\n"
        "[Reference] 45 75\n"
        "[Matrix Format] Full\n"
        "! Port[1] = port_0\n"
        "! Port[2] = port_1\n"
    )
    assert contents.endswith("[End]\n")
    rows = _read_network_rows(summary.outputfile)
    np.testing.assert_array_equal(rows[:, 0], frequency[[0, 3]])
    values = rows[:, 1::2] + 1j * rows[:, 2::2]
    expected = scattering[[0, 3]][:, [0, 1, 0, 1], [0, 0, 1, 1]]
    np.testing.assert_array_equal(values, expected)


@pytest.mark.parametrize("port_count", [1, 3, 6])
def test_export_other_port_counts_in_row_order(tmp_path, port_count):
    source = tmp_path / "antenna_study.h5"
    _, _, scattering = _write_study(source, port_count)

    summary = export_touchstone(source)

    assert summary.outputfile.suffix == f".s{port_count}p"
    assert "[Two-Port Data Order]" not in summary.outputfile.read_text(encoding="ascii")
    rows = _read_network_rows(summary.outputfile)
    values = rows[:, 1::2] + 1j * rows[:, 2::2]
    np.testing.assert_array_equal(values, scattering[[0, 3]].reshape(2, -1))


@pytest.mark.parametrize(
    ("name", "replacement", "message"),
    [
        ("StudyType", "source", "voltage PortStudy aggregate"),
        ("Complete", False, "PortStudy is incomplete"),
        ("frequency", [1e9, 1e9, 3e9, 4e9], "strictly increasing"),
        ("reference_impedance", [50, -50], "finite positive resistance"),
        ("S", np.zeros((4, 2, 1)), "frequency-by-port-by-port"),
        ("valid_S", np.full((4, 2, 2), 2), "boolean or 0/1 mask"),
        ("valid_S", np.zeros((4, 2, 2), dtype=bool), "no frequency points"),
        ("valid_S", None, "missing datasets: valid_S"),
    ],
)
def test_reject_unusable_study(tmp_path, name, replacement, message):
    source = tmp_path / "antenna_study.h5"
    _write_study(source)
    with h5py.File(source, "r+") as study:
        if name in study.attrs:
            study.attrs[name] = replacement
        else:
            del study[name]
            if replacement is not None:
                study[name] = replacement

    with pytest.raises(ValueError, match=message):
        export_touchstone(source)
    assert not source.with_suffix(".s2p").exists()


def test_cli_and_overwrite_protection(tmp_path, capsys):
    source = tmp_path / "antenna_study.h5"
    destination = tmp_path / "antenna.ts"
    _write_study(source)
    destination.write_text("original", encoding="ascii")

    with pytest.raises(SystemExit) as error:
        main([str(source), "-o", str(destination)])
    assert error.value.code == 2
    assert "specify --overwrite" in capsys.readouterr().err
    assert destination.read_text(encoding="ascii") == "original"

    assert main([str(source), "-o", str(destination), "--overwrite"]) == 0
    assert "Skipped 2 frequencies" in capsys.readouterr().out
    assert destination.read_text(encoding="ascii").startswith("[Version] 2.0\n")

    with pytest.raises(ValueError, match=r"\.s2p or \.ts extension"):
        export_touchstone(source, tmp_path / "antenna.s1p")
    alias = tmp_path / "linked.s2p"
    alias.symlink_to(source)
    with pytest.raises(ValueError, match="must not overwrite an input HDF5 file"):
        export_touchstone(source, alias, overwrite=True)

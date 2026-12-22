# Copyright (C) 2015-2026: The University of Edinburgh, United Kingdom
#
# This file is part of the gprMax source code base.
#
# gprMax is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

"""Unit tests for outputfiles_info CLI."""

import json

import h5py
import numpy as np
import pytest

from gprMax.toolboxes.Utilities.outputfiles_info import inspect_output_file, main


def _write_sample_h5(path):
    with h5py.File(path, "w") as f:
        f.attrs["Title"] = "Test Model"
        f.attrs["gprMax"] = "4.0.2"
        f.attrs["Iterations"] = 100
        f.attrs["dt"] = 1e-11
        f.attrs["nrx"] = 1
        rx1 = f.create_group("rxs/rx1")
        rx1.attrs["Name"] = "rx_main"
        rx1.attrs["Position"] = np.array([0.1, 0.2, 0.3])
        rx1.attrs["Recorded"] = True
        rx1.create_dataset("Ez", data=np.zeros(100))

        sub = f.require_group("subgrids/fine")
        sub.attrs["Iterations"] = 200
        sub.attrs["dt"] = 5e-12
        sub.attrs["nrx"] = 1
        srx1 = sub.create_group("rxs/rx1")
        srx1.attrs["Name"] = "rx_sub"
        srx1.attrs["Recorded"] = False
        srx1.create_dataset("Ex", data=np.zeros(200))


def test_outputfiles_info_json_and_text(tmp_path, capsys):
    h5_path = tmp_path / "sample.h5"
    _write_sample_h5(h5_path)

    assert main([str(h5_path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["title"] == "Test Model"
    assert "/" in payload["grids"]
    assert "subgrids/fine" in payload["grids"]
    assert payload["grids"]["/"]["receivers"][0]["fields"] == ["Ez"]
    assert payload["grids"]["subgrids/fine"]["receivers"][0]["recorded"] is False

    assert main([str(h5_path)]) == 0
    text = capsys.readouterr().out
    assert "Test Model" in text
    assert "subgrids/fine" in text


def test_outputfiles_info_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="Output file does not exist"):
        inspect_output_file(tmp_path / "missing.h5")

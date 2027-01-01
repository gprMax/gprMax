# Copyright (C) 2015-2026: The University of Edinburgh, United Kingdom
#
# This file is part of the gprMax source code base.
#
# gprMax is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

"""Unit tests for get_host_spec CLI."""

import json
import logging

from gprMax.toolboxes.Utilities import get_host_spec


def _fake_host_info():
    return {
        "hostname": "test-node",
        "machineID": "TestMfr TestModel",
        "sockets": 1,
        "cpuID": "TestCPU",
        "physicalcores": 8,
        "logicalcores": 16,
        "hyperthreading": True,
        "ram": 16 * 1024**3,
        "osversion": "macOS 15",
    }


def test_get_host_spec_json_output(monkeypatch, capsys):
    monkeypatch.setattr(get_host_spec, "get_host_info", _fake_host_info)
    monkeypatch.setattr(get_host_spec, "detect_cuda_gpus", lambda: [{"name": "RTX", "id": 0}])
    monkeypatch.setattr(get_host_spec, "detect_opencl", lambda: [])
    monkeypatch.setattr(get_host_spec, "detect_metal", lambda: [{"name": "Apple M3"}])

    rc = get_host_spec.main(["--json"])
    assert rc == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["host"]["hostname"] == "test-node"
    assert payload["host"]["physicalcores"] == 8
    assert payload["openmp"] == {"threads": 8}
    assert payload["cuda"] == [{"name": "RTX", "id": 0}]
    assert payload["opencl"] == []
    assert payload["metal"] == [{"name": "Apple M3"}]


def test_get_host_spec_default_text_output(monkeypatch, caplog):
    monkeypatch.setattr(get_host_spec, "get_host_info", _fake_host_info)
    monkeypatch.setattr(get_host_spec, "detect_cuda_gpus", lambda: [])
    monkeypatch.setattr(get_host_spec, "detect_opencl", lambda: [])
    monkeypatch.setattr(get_host_spec, "detect_metal", lambda: [])

    with caplog.at_level(logging.INFO, logger=get_host_spec.__name__):
        rc = get_host_spec.main([])

    assert rc == 0
    assert "test-node" in caplog.text
    assert "OpenMP threads: 8" in caplog.text

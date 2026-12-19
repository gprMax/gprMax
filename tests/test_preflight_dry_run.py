# Copyright (C) 2015-2026: The University of Edinburgh, United Kingdom
#
# This file is part of the gprMax source code base.
#
# gprMax is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

"""Unit tests for --dry-run and --report-json pre-flight model reporting."""

import json
from types import SimpleNamespace

import gprMax.config as config
from gprMax.contexts import Context


def test_build_preflight_report_structure(monkeypatch):
    monkeypatch.setattr(
        config,
        "sim_config",
        SimpleNamespace(general={"solver": "cpu"}),
    )
    grid = SimpleNamespace(
        nx=20,
        ny=30,
        nz=40,
        dx=0.005,
        dy=0.005,
        dz=0.005,
        dt=9.6e-12,
        iterations=521,
        timewindow=5e-9,
        srcs=[object()],
        rxs=[object(), object()],
    )
    model = SimpleNamespace(title="Test", G=grid)
    model_config = SimpleNamespace(mode="3D")

    report = Context._build_preflight_report(model, model_config)
    assert report["title"] == "Test"
    assert report["mode"] == "3D"
    assert report["solver"] == "cpu"
    assert report["grid_cells"] == [20, 30, 40]
    assert report["total_cells"] == 24000
    assert report["nsrc"] == 1
    assert report["nrx"] == 2
    assert json.loads(json.dumps(report)) == report

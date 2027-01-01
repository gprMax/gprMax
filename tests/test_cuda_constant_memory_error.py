# Copyright (C) 2015-2026: The University of Edinburgh, United Kingdom
#
# This file is part of the gprMax source code base.
#
# gprMax is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

"""Regression tests for CUDA constant-memory validation error propagation."""

import logging
from types import SimpleNamespace

import numpy as np
import pytest

from gprMax.updates import cuda_updates as cu_mod


def _make_updater(monkeypatch, *, total_constant_memory=65536, coeff_bytes=65600):
    # Real PyCUDA device objects do not expose a .deviceID attribute;
    # deviceID is stored alongside "dev" in config.get_model_config().device.
    fake_device = SimpleNamespace(
        total_constant_memory=total_constant_memory,
        name=lambda: "NVIDIA TITAN RTX",
    )
    fake_model_cfg = SimpleNamespace(device={"dev": fake_device, "deviceID": 0})
    monkeypatch.setattr(cu_mod.config, "get_model_config", lambda: fake_model_cfg)

    half_bytes = coeff_bytes // 2
    n_floats = half_bytes // 4
    updater = object.__new__(cu_mod.CUDAUpdates)
    updater.grid = SimpleNamespace(
        updatecoeffsE=np.zeros(n_floats, dtype=np.float32),
        updatecoeffsH=np.zeros(n_floats, dtype=np.float32),
        dispersiveCdtype="float2",
        nx=2,
        ny=2,
        nz=2,
        ID=np.zeros((6, 2, 2, 2), dtype=np.uint32),
        snapshots=[],
    )
    return updater


def test_cuda_constant_memory_overflow_carries_reason_and_logs_error(monkeypatch, caplog):
    updater = _make_updater(monkeypatch, total_constant_memory=65536, coeff_bytes=65600)

    with caplog.at_level(logging.ERROR, logger=cu_mod.__name__):
        with pytest.raises(
            ValueError,
            match=r"Too many materials in the model to fit onto .* on 0: NVIDIA TITAN RTX",
        ):
            updater._check_constant_memory_limit()

    assert all(record.exc_info is None for record in caplog.records)


def test_cuda_constant_memory_within_limit_succeeds(monkeypatch):
    updater = _make_updater(monkeypatch, total_constant_memory=65536, coeff_bytes=1024)
    updater._check_constant_memory_limit()


def test_cuda_initialise_checks_constant_memory_before_kernel_compilation(monkeypatch):
    updater = _make_updater(monkeypatch, total_constant_memory=65536, coeff_bytes=65600)
    monkeypatch.setattr(
        cu_mod.config,
        "sim_config",
        SimpleNamespace(dtypes={"C_float_or_double": "float"}),
    )

    compiled = []
    monkeypatch.setattr(updater, "_set_macros", lambda: compiled.append("macros"))
    monkeypatch.setattr(updater, "_set_field_knls", lambda: compiled.append("fields"))

    with pytest.raises(ValueError, match="Too many materials in the model to fit onto"):
        updater._initialise()

    assert compiled == []

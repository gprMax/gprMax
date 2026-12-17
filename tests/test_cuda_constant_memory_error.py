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


def test_cuda_constant_memory_overflow_carries_reason_and_logs_error(monkeypatch, caplog):
    fake_device = SimpleNamespace(
        total_constant_memory=16,
        deviceID=0,
        name=lambda: "Fake GPU",
    )
    fake_model_cfg = SimpleNamespace(device={"dev": fake_device})
    monkeypatch.setattr(cu_mod.config, "get_model_config", lambda: fake_model_cfg)

    updater = object.__new__(cu_mod.CUDAUpdates)
    updater.grid = SimpleNamespace(
        updatecoeffsE=np.zeros(10, dtype=np.float32),
        updatecoeffsH=np.zeros(10, dtype=np.float32),
    )

    with caplog.at_level(logging.ERROR, logger=cu_mod.__name__):
        with pytest.raises(ValueError, match="Too many materials in the model to fit onto"):
            updater._check_constant_memory_limit()

    assert all(record.exc_info is None for record in caplog.records)

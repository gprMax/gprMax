# Copyright (C) 2015-2026: The University of Edinburgh, United Kingdom
#
# This file is part of the gprMax source code base.
#
# gprMax is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

"""Regression tests for HDF5 file handle cleanup in GeometryObjectsRead."""

from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from gprMax.geometry_outputs import geometry_objects_read as gor_mod
from gprMax.geometry_outputs.geometry_objects_read import ReadGeometryObject


def test_geometry_objects_read_closes_handle_when_data_missing(tmp_path, monkeypatch):
    h5_path = tmp_path / "missing_data.h5"
    with h5py.File(h5_path, "w"):
        pass

    opened_handles = []
    real_h5py_file = h5py.File

    def tracking_file(*args, **kwargs):
        handle = real_h5py_file(*args, **kwargs)
        opened_handles.append(handle)
        return handle

    monkeypatch.setattr(gor_mod.h5py, "File", tracking_file)
    monkeypatch.setattr(gor_mod, "read_geometry_tag_names", lambda fh: {})

    grid = SimpleNamespace(size=np.array([10, 10, 10], dtype=np.int32))
    with pytest.raises(KeyError):
        ReadGeometryObject(
            str(h5_path),
            grid,
            np.array([0, 0, 0], dtype=np.int32),
            np.array([0], dtype=np.int32),
        )

    assert len(opened_handles) == 1
    assert not opened_handles[0].id.valid

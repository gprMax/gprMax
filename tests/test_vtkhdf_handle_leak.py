# Copyright (C) 2015-2026: The University of Edinburgh, United Kingdom
#
# This file is part of the gprMax source code base.
#
# gprMax is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

"""Regression tests for HDF5 file handle cleanup in VTKHDF."""

import h5py
import pytest

from gprMax.vtkhdf_filehandlers import vtkhdf as vtkhdf_mod
from gprMax.vtkhdf_filehandlers.vtkhdf import VtkHdfFile


def test_vtkhdf_closes_handle_when_init_fails(tmp_path, monkeypatch):
    h5_path = tmp_path / "empty.vtkhdf"
    with h5py.File(h5_path, "w"):
        pass

    opened_handles = []
    real_h5py_file = h5py.File

    def tracking_file(*args, **kwargs):
        handle = real_h5py_file(*args, **kwargs)
        opened_handles.append(handle)
        return handle

    monkeypatch.setattr(vtkhdf_mod.h5py, "File", tracking_file)

    with pytest.raises((KeyError, OSError, ValueError)):
        VtkHdfFile(h5_path, vtk_file_type="ImageData", mode="r")

    assert len(opened_handles) == 1
    assert not opened_handles[0].id.valid

# Copyright (C) 2015-2026: The University of Edinburgh, United Kingdom
#
# This file is part of the gprMax source code base.
#
# gprMax is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

"""Regression tests ensuring importing gprMax modules does not mutate global NumPy error state."""

import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "module_name",
    [
        "gprMax.fractals.fractal_surface",
        "gprMax.fractals.fractal_volume",
        "gprMax.fractals.grass",
        "gprMax.cython.geometry_primitives",
    ],
)
def test_importing_module_preserves_numpy_errstate(module_name):
    script = (
        "import numpy as np; "
        "before = np.geterr()['divide']; "
        f"__import__({module_name!r}); "
        "after = np.geterr()['divide']; "
        "assert before == after, f'{before!r} != {after!r}'"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr

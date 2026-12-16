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

import numpy as np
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


@pytest.mark.parametrize("bad_range", [0.0, np.nan, np.inf, -np.inf])
def test_validate_fractal_range_rejects_zero_or_nonfinite(bad_range):
    from gprMax.fractals.fractal_surface import _validate_fractal_range

    with pytest.raises(ValueError, match="zero or non-finite range"):
        _validate_fractal_range(bad_range)


def test_fractal_surface_zero_range_raises_value_error(monkeypatch):
    from types import SimpleNamespace

    import gprMax.config as config
    import gprMax.fractals.fractal_surface as fs_mod
    from gprMax.fractals.fractal_surface import FractalSurface

    monkeypatch.setattr(
        config,
        "sim_config",
        SimpleNamespace(
            dtypes={"float_or_double": np.float32},
            get_model_config=lambda: SimpleNamespace(mode="3D", ompthreads=1),
        ),
    )
    monkeypatch.setattr(fs_mod, "generate_fractal2D", lambda *args, **kwargs: None)
    surface = FractalSurface(0, 8, 0, 8, 0, 0, 1.5, seed=1)
    surface.surfaceID = "zplus"
    surface.fractalrange = (0.0, 1.0)
    surface.weighting = np.array([1e20, 1e20])
    with pytest.raises(ValueError, match="zero or non-finite range"):
        surface.generate_fractal_surface()

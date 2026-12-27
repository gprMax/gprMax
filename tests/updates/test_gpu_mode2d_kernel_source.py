# Copyright (C) 2015-2026: The University of Edinburgh, United Kingdom
#
# This file is part of the gprMax source code base.
#
# gprMax is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# gprMax is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with gprMax. If not, see <https://www.gnu.org/licenses/>.

"""Source-generation tests for MODE2D guards in shared GPU field kernels."""

import numpy as np
import pytest
from jinja2 import Environment, PackageLoader

from gprMax import config
from gprMax.cuda_opencl import knl_fields_updates
from gprMax.updates.cuda_updates import CUDA_THREAD_INDEX, CUDAUpdates
from gprMax.updates.metal_updates import MetalUpdates
from gprMax.updates.opencl_updates import OpenCLUpdates

BACKENDS = ("cuda", "opencl", "metal")
UPDATE_CLASSES = (
    ("cuda", CUDAUpdates),
    ("opencl", OpenCLUpdates),
    ("metal", MetalUpdates),
)
MODE_NAMES = (
    ("3D", -1),
    ("2D TMx", 0),
    ("2D TMy", 1),
    ("2D TMz", 2),
    ("2D TEx", 3),
    ("2D TEy", 4),
    ("2D TEz", 5),
)


def _render_common(backend, mode2d):
    env = Environment(loader=PackageLoader("gprMax", "cuda_opencl"))
    return env.get_template(f"knl_common_{backend}.tmpl").render(
        REAL="float",
        DRUDELORENTZ=False,
        N_updatecoeffsE=16,
        N_updatecoeffsH=16,
        updatecoeffsE=np.zeros(16),
        updatecoeffsH=np.zeros(16),
        NY_MATCOEFFS=5,
        NY_MATDISPCOEFFS=1,
        NX_FIELDS=5,
        NY_FIELDS=5,
        NZ_FIELDS=5,
        NX_ID=4,
        NY_ID=4,
        NZ_ID=4,
        NX_T=1,
        NY_T=1,
        NZ_T=1,
        NX_SNAPS=0,
        NY_SNAPS=0,
        NZ_SNAPS=0,
        NY_RXCOORDS=3,
        NX_RXS=6,
        NY_RXS=10,
        NZ_RXS=0,
        NY_SRCINFO=4,
        NY_SRCWAVES=11,
        MODE2D=mode2d,
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("mode2d", [code for _, code in MODE_NAMES])
def test_common_template_defines_mode2d_macro(backend, mode2d):
    assert f"#define MODE2D {mode2d}" in _render_common(backend, mode2d)


class _FakeGrid:
    nx = ny = nz = 4
    maxpoles = 0
    drudelorentz = False
    dispersiveCdtype = None
    iterations = 10
    rxs = []
    snapshots = []
    updatecoeffsE = np.zeros((3, 5))
    updatecoeffsH = np.zeros((3, 5))
    ID = np.zeros((6, 5, 5, 5))


@pytest.mark.parametrize("backend,updates_cls", UPDATE_CLASSES)
@pytest.mark.parametrize("mode,expected", MODE_NAMES)
def test_set_macros_bakes_mode2d_from_model_config(
    monkeypatch, backend, updates_cls, mode, expected
):
    monkeypatch.setattr(
        config,
        "get_model_config",
        lambda: type(
            "_MC",
            (),
            {"mode": mode, "materials": {"maxpoles": 0, "drudelorentz": False}},
        )(),
    )
    monkeypatch.setattr(config, "sim_config", type("_SC", (), {})())
    config.sim_config.dtypes = {"C_float_or_double": "float"}

    updates = updates_cls.__new__(updates_cls)
    updates.grid = _FakeGrid()
    updates.env = Environment(loader=PackageLoader("gprMax", "cuda_opencl"))
    updates._set_macros()

    assert f"#define MODE2D {expected}" in updates.knl_common


LIVE_E = {
    "Ex": {-1, 0, 4, 5},
    "Ey": {-1, 1, 3, 5},
    "Ez": {-1, 2, 3, 4},
}
LIVE_H = {
    "Hx": {-1, 1, 2, 3},
    "Hy": {-1, 0, 2, 4},
    "Hz": {-1, 0, 1, 5},
}
GUARDED_KERNELS = (
    ("update_electric", knl_fields_updates.update_electric, LIVE_E),
    ("update_magnetic", knl_fields_updates.update_magnetic, LIVE_H),
    (
        "update_electric_dispersive_A",
        knl_fields_updates.update_electric_dispersive_A,
        LIVE_E,
    ),
    (
        "update_electric_dispersive_B",
        knl_fields_updates.update_electric_dispersive_B,
        LIVE_E,
    ),
)


def _preprocess_mode2d(source: str, mode2d: int) -> str:
    """Remove inactive simple ``#if MODE2D ...`` blocks for source inspection."""
    kept = []
    active = True
    stack = []
    for line in source.splitlines():
        stripped = line.strip()
        if stripped.startswith("#if "):
            expression = stripped[4:].replace("||", " or ").replace("&&", " and ")
            condition = bool(eval(expression, {"__builtins__": {}}, {"MODE2D": mode2d}))
            stack.append((active, condition))
            active = active and condition
        elif stripped == "#else":
            parent_active, condition = stack.pop()
            stack.append((parent_active, condition))
            active = parent_active and not condition
        elif stripped == "#endif":
            parent_active, _ = stack.pop()
            active = parent_active
        elif active:
            kept.append(line)
    assert not stack
    return "\n".join(kept)


def _render_kernel(backend, kernel, mode2d):
    common = _render_common(backend, mode2d)
    args = kernel[f"args_{backend}"].substitute(REAL="float", COMPLEX="cfloat_t")
    body = kernel["func"].substitute(
        REAL="float",
        CUDA_IDX=CUDA_THREAD_INDEX if backend == "cuda" else "",
        NX_FIELDS=5,
        NY_FIELDS=5,
        NZ_FIELDS=5,
        NX_ID=4,
        NY_ID=4,
        NZ_ID=4,
        NX_T=1,
        NY_T=1,
        NZ_T=1,
    )
    return common + "\n" + args + "{" + body + "}"


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("mode2d", [code for _, code in MODE_NAMES])
@pytest.mark.parametrize("kernel_name,kernel,live_map", GUARDED_KERNELS)
def test_dead_components_are_compile_time_guarded(backend, mode2d, kernel_name, kernel, live_map):
    source = _preprocess_mode2d(_render_kernel(backend, kernel, mode2d), mode2d)
    for component, live_modes in live_map.items():
        marker = f"// {component} component"
        assert (marker in source) is (
            mode2d in live_modes
        ), f"{kernel_name} {component} MODE2D={mode2d}"


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "mode2d,component,condition",
    (
        (3, "Hx", "x > 0 && x < NX"),
        (4, "Hy", "y > 0 && y < NY"),
        (5, "Hz", "z > 0 && z < NZ"),
    ),
)
def test_te_live_magnetic_component_uses_interior_layer(backend, mode2d, component, condition):
    source = _preprocess_mode2d(
        _render_kernel(backend, knl_fields_updates.update_magnetic, mode2d),
        mode2d,
    )
    assert f"// {component} component" in source
    assert condition in source
    for other in set(LIVE_H) - {component}:
        assert f"// {other} component" not in source


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("mode2d", (-1, 0, 1, 2))
def test_non_te_magnetic_conditions_are_unchanged(backend, mode2d):
    source = _preprocess_mode2d(
        _render_kernel(backend, knl_fields_updates.update_magnetic, mode2d),
        mode2d,
    )
    if mode2d in (-1, 1, 2):
        assert "x <= NX" in source
    if mode2d in (-1, 0, 2):
        assert "y <= NY" in source
    if mode2d in (-1, 0, 1):
        assert "z <= NZ" in source


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kernel_name,kernel,live_map", GUARDED_KERNELS)
def test_mode2d_guards_do_not_change_kernel_signatures(backend, kernel_name, kernel, live_map):
    assert "MODE2D" not in kernel[f"args_{backend}"].template

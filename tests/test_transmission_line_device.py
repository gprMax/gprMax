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

"""Device-data and shared-template tests for transmission-line sources."""

import ctypes
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

import gprMax.config as config
from gprMax.cuda_opencl import knl_transmission_line
from gprMax.sources import (
    TransmissionLine,
    dtoh_transmission_line_outputs,
    transmission_line_host_arrays,
)
from gprMax.updates.cuda_updates import CUDAUpdates
from gprMax.updates.metal_updates import MetalUpdates
from gprMax.updates.opencl_updates import OpenCLUpdates


def _interior_loop(polarisation, x, y, z):
    """Loop weights of an edge away from every domain face."""
    return (1, 1, 1, 1)


def _line(polarisation="z", coord=(2, 3, 4)):
    iterations = 4
    return SimpleNamespace(
        ID="tl",
        xcoord=coord[0],
        ycoord=coord[1],
        zcoord=coord[2],
        polarisation=polarisation,
        nl=3,
        srcpos=1,
        antpos=2,
        start=0.15,
        stop=0.30,
        resistance=50.0,
        abcv0=0.25,
        abcv1=-0.5,
        voltage=np.array([1.0, 2.0, 3.0]),
        current=np.array([4.0, 5.0, 6.0]),
        waveformvalues_wholedt=np.arange(iterations + 1, dtype=np.float64),
        waveformvalues_halfdt=np.arange(iterations + 1, dtype=np.float64) + 0.5,
        Vtotal=np.zeros(iterations + 1, dtype=np.float64),
        Itotal=np.zeros(iterations + 1, dtype=np.float64),
    )


@pytest.fixture
def float64_config(monkeypatch):
    monkeypatch.setattr(
        config,
        "sim_config",
        SimpleNamespace(dtypes={"float_or_double": np.float64}),
    )


def test_transmission_line_host_arrays_pack_state_and_activity(float64_config):
    line = _line()
    grid = SimpleNamespace(iterations=4, dt=0.1, current_loop_weights=_interior_loop)

    arrays = transmission_line_host_arrays([line], grid)

    # Every line is active for the whole run: the excitation window bounds
    # only the precomputed drive arrays, not device activity.
    assert arrays["info"].tolist() == [[2, 3, 4, 2, 0, 3, 1, 2, 1, 1, 1, 1]]
    np.testing.assert_array_equal(arrays["voltage"], line.voltage)
    np.testing.assert_array_equal(arrays["current"], line.current)
    np.testing.assert_array_equal(arrays["waveform_whole"][0], line.waveformvalues_wholedt)
    np.testing.assert_array_equal(arrays["waveform_half"][0], line.waveformvalues_halfdt)
    assert arrays["resistance"].dtype == np.float64


def test_transmission_line_host_arrays_ignore_excitation_window(float64_config):
    grid = SimpleNamespace(iterations=4, dt=0.1, current_loop_weights=_interior_loop)
    reference = transmission_line_host_arrays([_line()], grid)["info"]

    for start, stop in ((0.0, 0.2), (0.1, 0.2), (10.0, 20.0)):
        line = _line()
        line.start, line.stop = start, stop
        arrays = transmission_line_host_arrays([line], grid)
        np.testing.assert_array_equal(arrays["info"], reference)


def test_transmission_line_host_arrays_keep_coincident_line_states_separate(float64_config):
    grid = SimpleNamespace(iterations=4, dt=0.1, current_loop_weights=_interior_loop)
    first = _line()
    second = _line()
    second.voltage *= 2
    second.current *= 3
    second.resistance = 75.0

    arrays = transmission_line_host_arrays([first, second], grid)

    np.testing.assert_array_equal(arrays["info"][:, :4], [[2, 3, 4, 2]] * 2)
    np.testing.assert_array_equal(arrays["info"][:, 4], [0, first.nl])
    np.testing.assert_array_equal(
        arrays["voltage"], np.concatenate((first.voltage, second.voltage))
    )
    np.testing.assert_array_equal(
        arrays["current"], np.concatenate((first.current, second.current))
    )
    np.testing.assert_array_equal(arrays["resistance"], [50.0, 75.0])


@pytest.fixture(scope="module")
def compiled_transmission_line_electric(tmp_path_factory):
    """Execute the shared kernel body on CPU without a device dependency."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("A C++ compiler is required to exercise the shared source kernel")
    path = tmp_path_factory.mktemp("transmission-line-kernel")
    arguments = (
        knl_transmission_line.update_transmission_line_electric["args_cuda"]
        .substitute(REAL="double")
        .replace("__global__ void", 'extern "C" void')
        .replace(
            "update_transmission_line_electric(",
            "update_transmission_line_electric(int thread_index,",
        )
    )
    body = knl_transmission_line.update_transmission_line_electric["func"].substitute(
        CUDA_IDX="int i = thread_index;",
        REAL="double",
        NY_TLINFO=12,
        NY_TLWAVES=5,
    )
    source = path / "kernel.cpp"
    source.write_text(
        "#define IDX3D_FIELDS(x,y,z) ((x)*25+(y)*5+(z))\n" + arguments + " {\n" + body + "\n}\n"
    )
    library_path = path / "kernel.so"
    subprocess.run(
        [compiler, "-shared", "-fPIC", "-O0", str(source), "-o", str(library_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    library = ctypes.CDLL(str(library_path))
    kernel = library.update_transmission_line_electric
    kernel.argtypes = (
        [ctypes.c_int] * 3
        + [ctypes.c_double] * 5
        + [np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")]
        + [np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")] * 9
    )
    kernel.restype = None
    return kernel


@pytest.mark.parametrize("polarisation", ["x", "y", "z"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("future_start", [False, True])
def test_coincident_transmission_lines_match_cpu_order_and_state(
    float64_config,
    compiled_transmission_line_electric,
    polarisation,
    reverse,
    future_start,
):
    grid = SimpleNamespace(
        iterations=4, dt=0.1, dx=0.01, dy=0.02, dz=0.03, current_loop_weights=_interior_loop
    )
    lines = []
    for scale in (1, 2):
        line = TransmissionLine(80, grid.dt)
        for name, value in vars(_line(polarisation)).items():
            setattr(line, name, value)
        line.voltage *= scale
        line.current *= scale + 1
        line.resistance *= scale
        line.start, line.stop = 0.0, 0.3
        lines.append(line)
    if reverse:
        lines.reverse()
    if future_start:
        # The excitation starts after iterations 0 and 1, but the line must
        # still be active and coupled before that start time.
        lines[-1].start, lines[-1].stop = 0.25, 0.35
        initial_voltage = lines[-1].voltage.copy()
    arrays = transmission_line_host_arrays(lines, grid)
    expected = [np.full((5, 5, 5), value) for value in (1.0, 2.0, 3.0)]
    actual = [field.copy() for field in expected]
    line_coefficient = config.c * grid.dt / lines[0].dl
    abc_coefficient = (config.c * grid.dt - lines[0].dl) / (config.c * grid.dt + lines[0].dl)

    for iteration in range(grid.iterations):
        for line in lines:
            line.update_electric(iteration, None, None, *expected, grid)
        # Visiting non-owner work items first also catches a return to the
        # former one-work-item-per-line write ordering without a GPU race.
        for work_item in (3, 2, 1, 0):
            compiled_transmission_line_electric(
                work_item,
                len(lines),
                iteration,
                grid.dx,
                grid.dy,
                grid.dz,
                line_coefficient,
                abc_coefficient,
                arrays["info"],
                arrays["resistance"],
                arrays["waveform_whole"],
                arrays["voltage"],
                arrays["current"],
                arrays["abcv0"],
                arrays["abcv1"],
                *actual,
            )
        if future_start and iteration == 0:
            np.testing.assert_array_equal(arrays["voltage"][-3:], lines[-1].voltage)
            assert not np.array_equal(lines[-1].voltage, initial_voltage)
        for observed, reference in zip(actual, expected):
            np.testing.assert_allclose(observed, reference, rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(
            arrays["voltage"], np.concatenate([line.voltage for line in lines])
        )
        np.testing.assert_allclose(
            arrays["current"], np.concatenate([line.current for line in lines])
        )
        np.testing.assert_allclose(arrays["abcv0"], [line.abcv0 for line in lines])
        np.testing.assert_allclose(arrays["abcv1"], [line.abcv1 for line in lines])


@pytest.fixture(scope="module")
def compiled_transmission_line_magnetic(tmp_path_factory):
    """Execute the shared magnetic kernel body on CPU without a device."""
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("A C++ compiler is required to exercise the shared source kernel")
    path = tmp_path_factory.mktemp("transmission-line-magnetic-kernel")
    arguments = (
        knl_transmission_line.update_transmission_line_magnetic["args_cuda"]
        .substitute(REAL="double")
        .replace("__global__ void", 'extern "C" void')
        .replace(
            "update_transmission_line_magnetic(",
            "update_transmission_line_magnetic(int thread_index,",
        )
    )
    body = knl_transmission_line.update_transmission_line_magnetic["func"].substitute(
        CUDA_IDX="int i = thread_index;",
        REAL="double",
        NY_TLINFO=12,
        NY_TLWAVES=5,
        NY_TLOUTPUTS=5,
    )
    source = path / "kernel.cpp"
    source.write_text(
        "#define IDX3D_FIELDS(x,y,z) ((x)*25+(y)*5+(z))\n" + arguments + " {\n" + body + "\n}\n"
    )
    library_path = path / "kernel.so"
    subprocess.run(
        [compiler, "-shared", "-fPIC", "-O0", str(source), "-o", str(library_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    library = ctypes.CDLL(str(library_path))
    kernel = library.update_transmission_line_magnetic
    kernel.argtypes = (
        [ctypes.c_int] * 3
        + [ctypes.c_double] * 4
        + [np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")]
        + [np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")] * 9
    )
    kernel.restype = None
    return kernel


def test_compiled_magnetic_kernel_updates_line_before_start(
    float64_config,
    compiled_transmission_line_magnetic,
):
    grid = SimpleNamespace(
        iterations=4, dt=0.1, dx=0.01, dy=0.02, dz=0.03, current_loop_weights=_interior_loop
    )
    line = TransmissionLine(80, grid.dt)
    for name, value in vars(_line("z")).items():
        setattr(line, name, value)
    line.start, line.stop = 0.25, 0.35
    # calculate_waveform_values precomputes zero drive outside the window.
    line.waveformvalues_halfdt[:] = 0
    line.waveformvalues_wholedt[:] = 0
    Hx = np.zeros((5, 5, 5))
    Hy = np.zeros((5, 5, 5))
    Hz = np.zeros((5, 5, 5))
    Hx[2, 2, 4] = 5.0
    Hy[1, 3, 4] = 10.0
    grid.calculate_Iz = lambda i, j, k: (
        grid.dx * (Hx[i, j - 1, k] - Hx[i, j, k]) + grid.dy * (Hy[i, j, k] - Hy[i - 1, j, k])
    )
    arrays = transmission_line_host_arrays([line], grid)
    initial_current = arrays["current"].copy()
    initial_voltage = arrays["voltage"].copy()

    line.update_magnetic(0, None, None, None, None, None, grid)
    line_coefficient = config.c * grid.dt / line.dl

    compiled_transmission_line_magnetic(
        1,
        1,
        0,
        grid.dx,
        grid.dy,
        grid.dz,
        line_coefficient,
        arrays["info"],
        arrays["resistance"],
        arrays["waveform_half"],
        arrays["voltage"],
        arrays["current"],
        arrays["Vtotal"],
        arrays["Itotal"],
        Hx,
        Hy,
        Hz,
    )
    np.testing.assert_array_equal(arrays["current"], initial_current)
    np.testing.assert_array_equal(arrays["voltage"], initial_voltage)

    compiled_transmission_line_magnetic(
        0,
        1,
        0,
        grid.dx,
        grid.dy,
        grid.dz,
        line_coefficient,
        arrays["info"],
        arrays["resistance"],
        arrays["waveform_half"],
        arrays["voltage"],
        arrays["current"],
        arrays["Vtotal"],
        arrays["Itotal"],
        Hx,
        Hy,
        Hz,
    )
    # The output histories record the pre-advance terminal state, and the
    # antenna current is refreshed from the grid even before the start time.
    assert arrays["Vtotal"][0, 0] == pytest.approx(initial_voltage[2])
    assert arrays["Itotal"][0, 0] == pytest.approx(initial_current[2])
    np.testing.assert_allclose(arrays["current"], line.current, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(arrays["voltage"], line.voltage, rtol=1e-14, atol=1e-14)
    assert line.current[2] == pytest.approx(-0.15)
    assert not np.array_equal(line.current, initial_current)


def test_dtoh_transmission_line_outputs(float64_config):
    line = _line()
    grid = SimpleNamespace(iterations=4, transmissionlines=[line])
    voltage = np.arange(5, dtype=np.float64).reshape(1, 5)
    current = -voltage

    dtoh_transmission_line_outputs(voltage, current, grid)

    np.testing.assert_array_equal(line.Vtotal, voltage[0])
    np.testing.assert_array_equal(line.Itotal, current[0])


def test_incident_calculation_preserves_histories_but_resets_update_state(float64_config):
    iterations = 80
    dt = 1e-12
    line = TransmissionLine(iterations, dt)
    line.resistance = 50.0
    line.waveformvalues_wholedt = np.ones(iterations + 1, dtype=np.float64)
    line.waveformvalues_halfdt = np.ones(iterations + 1, dtype=np.float64)

    # A repeated setup must not inherit any previous internal line state.
    line.voltage.fill(3.0)
    line.current.fill(-2.0)
    line.abcv0 = 4.0
    line.abcv1 = -5.0

    line.calculate_incident_V_I(SimpleNamespace(dt=dt))

    assert line.Vinc[0] == 0
    assert line.Iinc[0] == 0
    assert np.any(line.Vinc != 0)
    assert np.any(line.Iinc != 0)
    assert line.nl == line.antpos + 1
    np.testing.assert_array_equal(line.voltage, 0)
    np.testing.assert_array_equal(line.current, 0)
    assert line.abcv0 == 0
    assert line.abcv1 == 0


@pytest.mark.parametrize("backend", ["cuda", "opencl", "metal"])
@pytest.mark.parametrize(
    "kernel",
    [
        knl_transmission_line.update_transmission_line_magnetic,
        knl_transmission_line.update_transmission_line_electric,
    ],
)
def test_transmission_line_template_substitutions_are_complete(backend, kernel):
    arguments = kernel[f"args_{backend}"].substitute({"REAL": "double"})
    body = kernel["func"].substitute(
        {
            "CUDA_IDX": "int i = 0;" if backend == "cuda" else "",
            "REAL": "double",
            "NY_TLINFO": 12,
            "NY_TLWAVES": 5,
            "NY_TLOUTPUTS": 5,
        }
    )

    assert "$" not in arguments
    assert "$" not in body


def test_metal_transmission_line_dispatch_preserves_kernel_contract(
    float64_config,
):
    calls = []
    updates = MetalUpdates.__new__(MetalUpdates)
    updates._dispatch_1d = lambda pipeline, scalars, buffers, count: calls.append(
        (pipeline, scalars, buffers, count)
    )
    updates.pso_transmission_line_magnetic = "magnetic_pipeline"
    updates.pso_transmission_line_electric = "electric_pipeline"
    updates.tl_line_coefficient = np.float64(0.25)
    updates.tl_abc_coefficient = np.float64(-0.5)
    for name in (
        "info",
        "resistance",
        "waveform_half",
        "waveform_whole",
        "voltage",
        "current",
        "abcv0",
        "abcv1",
        "Vtotal",
        "Itotal",
    ):
        setattr(updates, f"tl_{name}_dev", name)
    updates.grid = SimpleNamespace(
        transmissionlines=[object()],
        magneticdipoles=[],
        magneticfrillsources=[],
        voltagesources=[],
        hertziandipoles=[],
        dx=0.001,
        dy=0.002,
        dz=0.003,
        Hx_dev="Hx",
        Hy_dev="Hy",
        Hz_dev="Hz",
        Ex_dev="Ex",
        Ey_dev="Ey",
        Ez_dev="Ez",
        iteration=0,
    )

    updates.update_magnetic_sources(iteration=3)
    assert calls == []
    updates.update_magnetic_edge_devices(iteration=3)
    updates.update_electric_sources(iteration=3)

    assert [call[0] for call in calls] == [
        "magnetic_pipeline",
        "electric_pipeline",
    ]
    assert len(calls[0][1]) == 6
    assert calls[0][2] == (
        "info",
        "resistance",
        "waveform_half",
        "voltage",
        "current",
        "Vtotal",
        "Itotal",
        "Hx",
        "Hy",
        "Hz",
    )
    assert len(calls[1][1]) == 7
    assert calls[1][2] == (
        "info",
        "resistance",
        "waveform_whole",
        "voltage",
        "current",
        "abcv0",
        "abcv1",
        "Ex",
        "Ey",
        "Ez",
    )
    assert calls[0][3] == calls[1][3] == 1


@pytest.mark.parametrize("updates_cls", [CUDAUpdates, OpenCLUpdates])
def test_transmission_line_dispatch_follows_magnetic_writers(float64_config, updates_cls):
    calls = []
    updates = updates_cls.__new__(updates_cls)
    updates.update_transmission_line_magnetic_dev = lambda *args, **kwargs: calls.append(
        ("transmission_line", args, kwargs)
    )
    updates.update_magnetic_dipole_dev = lambda *args, **kwargs: calls.append(
        ("magnetic_dipole", args, kwargs)
    )

    def buffer(name):
        return SimpleNamespace(gpudata=name) if updates_cls is CUDAUpdates else name

    updates.tl_line_coefficient = np.float64(0.25)
    updates.tl_tpb = (32, 1, 1)
    updates.tl_bpg = (1, 1, 1)
    for name in ("info", "resistance", "waveform_half", "voltage", "current", "Vtotal", "Itotal"):
        setattr(updates, f"tl_{name}_dev", buffer(name))
    for name in ("srcinfo1", "srcinfo2", "srcwaves"):
        setattr(updates, f"{name}_magnetic_dev", buffer(name))
    updates.grid = SimpleNamespace(
        transmissionlines=[object(), object()],
        magneticdipoles=[object()],
        magneticfrillsources=[],
        dx=0.001,
        dy=0.002,
        dz=0.003,
        ID_dev=buffer("ID"),
        Hx_dev=buffer("Hx"),
        Hy_dev=buffer("Hy"),
        Hz_dev=buffer("Hz"),
    )

    updates.update_magnetic_sources(iteration=3)
    assert [call[0] for call in calls] == ["magnetic_dipole"]
    updates.update_magnetic_edge_devices(iteration=3)
    assert [call[0] for call in calls] == ["magnetic_dipole", "transmission_line"]
    _, args, kwargs = calls[1]
    assert args[:6] == (2, 3, 0.001, 0.002, 0.003, 0.25)
    assert all(isinstance(value, np.int32) for value in args[:2])
    assert all(isinstance(value, np.float64) for value in args[2:6])
    assert args[6:] == (
        "info",
        "resistance",
        "waveform_half",
        "voltage",
        "current",
        "Vtotal",
        "Itotal",
        "Hx",
        "Hy",
        "Hz",
    )
    expected_kwargs = (
        {"block": (32, 1, 1), "grid": (1, 1, 1)}
        if updates_cls is CUDAUpdates
        else {"range": slice(0, 2)}
    )
    assert kwargs == expected_kwargs


@pytest.mark.parametrize("updates_cls", [CUDAUpdates, OpenCLUpdates, MetalUpdates])
def test_transmission_line_magnetic_stage_is_noop_without_lines(updates_cls):
    updates = updates_cls.__new__(updates_cls)
    updates.grid = SimpleNamespace(transmissionlines=[])

    updates.update_magnetic_edge_devices(iteration=3)

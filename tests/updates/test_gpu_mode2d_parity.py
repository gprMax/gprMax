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

"""GPU/CPU parity for 2D TE modes after compile-time MODE2D guards.

Each solve runs in a subprocess because gprMax has known cross-run config
state leakage for 2D models with different invariant axes in one process.
"""

import subprocess
import sys
import textwrap

import numpy as np
import pytest

AXES = ("x", "y", "z")
DISPERSIVE = (False, True)
SOLVERS = (
    pytest.param("cuda", "single", marks=pytest.mark.gpu),
    pytest.param("cuda", "double", marks=pytest.mark.gpu),
    pytest.param("opencl", "single", marks=pytest.mark.gpu),
    pytest.param("opencl", "double", marks=pytest.mark.gpu),
    pytest.param("metal", "single", marks=pytest.mark.gpu),
)
ALL_COMPONENTS = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")
LIVE_COMPONENTS = {
    "x": ("Ey", "Ez", "Hx"),
    "y": ("Ex", "Ez", "Hy"),
    "z": ("Ex", "Ey", "Hz"),
}

_DRIVER = textwrap.dedent(
    """
    import sys

    import h5py
    import numpy as np

    import gprMax

    outfile, axis_name, material, backend, precision, device_name, pml = sys.argv[1:]
    axis = "xyz".index(axis_name)
    dispersive = material == "lorentz"
    device = None if device_name == "none" else int(device_name)

    dl = 1e-3
    inf = float("inf")
    domain = [0.02, 0.02, 0.02]
    domain[axis] = inf
    source = [0.01, 0.01, 0.01]
    source[axis] = inf
    receiver = [0.01, 0.01, 0.01]
    # Offset 4 cells from source along a transverse axis (y for TEx, whose
    # invariant axis is x).
    receiver[1 if axis == 0 else 0] = 0.014
    receiver[axis] = inf
    polarisation = "y" if axis == 0 else "x"

    scene = gprMax.Scene()
    scene.add(gprMax.DomainMode(mode="TE"))
    scene.add(gprMax.Discretisation(p1=(dl, dl, dl)))
    scene.add(gprMax.Domain(p1=tuple(domain)))
    # PML thickness in cells (0 = none). The gprMax default of 10 does not
    # fit the 20-cell transverse domain; any non-zero thickness exercises
    # the PML-on path. The Rx sits at cell 14, outside the 5-cell slabs, so
    # dead-component Rx traces stay exactly zero in both solvers.
    scene.add(gprMax.PMLThickness(thickness=int(pml)))
    scene.add(gprMax.OMPThreads(n=1))
    scene.add(gprMax.TimeWindow(time=8e-11))
    scene.add(gprMax.Waveform(wave_type="ricker", amp=1, freq=10e9, id="w"))
    scene.add(
        gprMax.HertzianDipole(
            polarisation=polarisation, p1=tuple(source), waveform_id="w"
        )
    )
    scene.add(gprMax.Rx(p1=tuple(receiver), id="rx1"))

    if dispersive:
        scene.add(gprMax.Material(er=3, se=0, mr=1, sm=0, id="diel"))
        scene.add(
            gprMax.AddLorentzDispersion(
                poles=2,
                er_delta=[2.0, 1.0],
                omega=[1.5e10, 2.5e10],
                delta=[5e9, 8e9],
                material_ids=["diel"],
            )
        )
        upper = [0.02, 0.02, 0.02]
        upper[axis] = 2 * dl
        scene.add(
            gprMax.Box(
                p1=(0.0, 0.0, 0.0), p2=tuple(upper), material_id="diel"
            )
        )

    options = {"hide_progress_bars": True, "log_level": 40}
    if backend == "cpu":
        options["cpu_precision"] = precision
    elif backend == "cuda":
        options["gpu"] = [device]
        options["gpu_precision"] = precision
    elif backend == "opencl":
        options["opencl"] = [device]
        options["gpu_precision"] = precision
    elif backend == "metal":
        options["metal"] = True
        options["gpu_precision"] = precision
    else:
        raise ValueError(backend)

    gprMax.run(scenes=[scene], n=1, outputfile=outfile, **options)

    with h5py.File(outfile + ".h5", "r") as output:
        fields = {
            component: output[f"rxs/rx1/{component}"][...]
            for component in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")
        }
        fields["dt"] = float(output.attrs["dt"])
    np.savez(outfile + "_fields.npz", **fields)
    """
)


def _run_driver(directory, axis, dispersive, pml, backend, precision, device, label):
    script = directory / "mode2d_parity_driver.py"
    script.write_text(_DRIVER)
    outfile = directory / label
    arguments = [
        sys.executable,
        str(script),
        str(outfile),
        axis,
        "lorentz" if dispersive else "normal",
        backend,
        precision,
        "none" if device is None else str(device),
        str(pml),
    ]
    result = subprocess.run(arguments, capture_output=True, text=True)
    assert result.returncode == 0, f"driver failed:\n{result.stdout}\n{result.stderr}"
    with np.load(str(outfile) + "_fields.npz") as data:
        return {key: data[key] for key in data.files}


def _device(request, backend, precision):
    if backend == "cuda":
        return request.getfixturevalue("gpu_device")
    if backend == "opencl":
        device = request.getfixturevalue("opencl_device")
        if precision == "double":
            import pyopencl as cl

            devices = [item for platform in cl.get_platforms() for item in platform.get_devices()]
            if "cl_khr_fp64" not in devices[device].extensions:
                pytest.skip("Selected OpenCL device does not support double precision")
        return device
    metal = pytest.importorskip("Metal", reason="Apple Metal/PyObjC is unavailable")
    if metal.MTLCreateSystemDefaultDevice() is None:
        pytest.skip("No Apple Metal device is available")
    return None


@pytest.fixture(scope="module")
def cpu_reference(tmp_path_factory):
    directory = tmp_path_factory.mktemp("mode2d_parity_cpu")
    cache = {}

    def reference(axis, dispersive, precision, pml):
        key = (axis, dispersive, precision, pml)
        if key not in cache:
            material = "lorentz" if dispersive else "normal"
            label = f"cpu_{material}_te{axis}_pml{pml}_{precision}"
            cache[key] = _run_driver(
                directory, axis, dispersive, pml, "cpu", precision, None, label
            )
        return cache[key]

    return reference


@pytest.mark.integration
@pytest.mark.parametrize("backend,precision", SOLVERS)
@pytest.mark.parametrize("dispersive", DISPERSIVE, ids=("normal", "lorentz"))
@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("pml", (0, 5), ids=("nopml", "pml5"))
def test_gpu_te_mode2d_matches_cpu(
    tmp_path, request, cpu_reference, axis, dispersive, pml, backend, precision
):
    device = _device(request, backend, precision)
    expected = cpu_reference(axis, dispersive, precision, pml)
    material = "lorentz" if dispersive else "normal"
    label = f"gpu_{backend}_{material}_te{axis}_pml{pml}_{precision}"
    actual = _run_driver(tmp_path, axis, dispersive, pml, backend, precision, device, label)

    live = LIVE_COMPONENTS[axis]
    dead = [component for component in ALL_COMPONENTS if component not in live]
    assert any(np.max(np.abs(expected[component])) > 0.0 for component in live)
    for component in dead:
        assert np.max(np.abs(expected[component])) == 0.0, component
        assert np.max(np.abs(actual[component])) == 0.0, component
    assert actual["dt"] == expected["dt"]

    scale = max(float(np.max(np.abs(expected[component]))) for component in live)
    tolerance = 5e-5 if precision == "single" else 2e-10
    for component in live:
        assert np.isfinite(actual[component]).all(), component
        np.testing.assert_allclose(
            actual[component],
            expected[component],
            rtol=tolerance,
            atol=tolerance * scale,
            err_msg=f"{backend} {precision} TE{axis} {material} pml{pml} {component}",
        )

"""Device aperture updates with no physical cell behind the matched port."""

import h5py
import numpy as np
import pytest

import gprMax as g
from tests.eigenmode.ports.test_matched_port_clearance import _guide
from tests.updates.test_hard_source_timing_solve import backend_options


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize("axis, drive, exterior", [(0, 1, True), (1, 2, True), (2, 1, True), (2, 2, False)])
@pytest.mark.parametrize("backend, fixture", [("gpu", "gpu_device"), ("opencl", "opencl_device")])
def test_device_ports_match_extended_cpu_guide(tmp_path, request, backend, fixture, axis, drive, exterior):
    device = request.getfixturevalue(fixture)
    _compare_ports(tmp_path, {backend: [device]}, axis, None, drive, exterior, "graded")


@pytest.mark.integration
@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["cuda", "metal"])
@pytest.mark.parametrize(
    "axis, mode, drive, exterior, fill",
    [
        (0, "TM", 1, False, "graded"),
        (1, "TE", 2, False, "graded"),
        (1, None, 2, True, "debye"),
        (0, "TE", 1, True, "debye"),
        (1, "TM", 2, True, "debye"),
    ],
)
def test_device_reduced_and_dispersive_ports(
    tmp_path, request, backend, axis, mode, drive, exterior, fill
):
    device = backend_options(request, backend, "single")
    _compare_ports(tmp_path, device, axis, mode, drive, exterior, fill)


def _compare_ports(tmp_path, device, axis, mode, drive, exterior, fill):
    placement = {"exterior": True} if exterior else {"clearance": 0}
    for name, options in (("extended", {}), ("end", device)):
        geometry = {} if name == "extended" else placement
        g.run(
            scenes=[_guide(axis, mode, drive, fill=fill, **geometry)],
            outputfile=tmp_path / name,
            hide_progress_bars=True,
            log_level=40,
            **options,
        )

    with h5py.File(tmp_path / "extended.h5") as expected, h5py.File(tmp_path / "end.h5") as actual:
        field = "Ey" if axis == 2 else "Ez"
        if mode == "TE":
            field = ("Ey", "Ex")[axis]
        assert np.any(expected[f"rxs/rx1/{field}"][:])
        assert abs(expected[f"eigenmode_ports/port{3 - drive}/S"][0, 0]) > 0.1
        incident = np.abs(expected[f"eigenmode_ports/port{drive}/incident"][:]).max()
        assert incident > 0
        for path in (
            f"rxs/rx1/{field}",
            *(
                f"eigenmode_ports/port{i}/{channel}"
                for i in (1, 2)
                for channel in ("incident", "outgoing", "S")
            ),
        ):
            reference = expected[path][:]
            assert np.all(np.isfinite(reference))
            atol = 1e-5 * np.abs(reference).max()
            if path.startswith("eigenmode_ports/"):
                # Modal subtraction can leave a very small reflected wave.
                # Bound roundoff by four float epsilons of the incident wave.
                scale = 1.0 if path.endswith("/S") else incident
                atol = max(atol, 4 * np.finfo(reference.dtype).eps * scale)
            np.testing.assert_allclose(
                actual[path][:], reference, rtol=5e-5, atol=atol, err_msg=path
            )

"""Exercise the center A-scan from both self-contained buried-pipe examples."""

from importlib.util import find_spec

import h5py
import numpy as np
import pytest

from examples.dgtd.buried_pipe import run as standalone
from examples.dgtd_subgrid.buried_pipe import run as coupled


@pytest.mark.integration
@pytest.mark.skipif(find_spec("gmsh") is None, reason="requires Gmsh")
@pytest.mark.parametrize("example", [standalone, coupled], ids=["standalone", "coupled"])
def test_center_shot(tmp_path, example):
    midpoints, time_ns, field = example.run_scan(tmp_path, single=True)
    np.testing.assert_allclose(midpoints, [180])
    assert field.shape == (len(time_ns), 1)
    assert np.isfinite(field).all()
    assert time_ns[0] == 0 and time_ns[-1] >= 3.19
    with h5py.File(tmp_path / "pipe.h5") as file:
        attrs = file["dgtd"].attrs
        if example is standalone:
            assert attrs["time_integrator"] == "lts-ab3"
            np.testing.assert_allclose(attrs["pml_thickness_m"], [0.04, 0.04, 0] * 2)
        else:
            assert attrs["time_integrator"] == "lts-verlet"
            assert attrs["interface_matching"] == "broadband"

    example.summarise(tmp_path, midpoints, time_ns, field)
    x, crest, amplitude = np.loadtxt(tmp_path / "picks.csv", delimiter=",", skiprows=1)
    assert x == pytest.approx(180)
    # Ricker peak at 0.94 ns plus about 0.93 ns of two-way propagation.
    assert 1.75 < crest < 1.95
    assert amplitude > 0.1 * abs(field).max()
    assert abs(field[time_ns > 2.7]).max() < 0.2 * amplitude
    assert (tmp_path / "trace.png").stat().st_size > 0

"""Verify the B-scan depth axis and its CLI entry point."""

import h5py
import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from gprMax.toolboxes.Plotting.plot_Bscan import _depth_edges, main


def test_layered_depth_axis_uses_physical_sample_edges(tmp_path):
    filename = tmp_path / "scan.h5"
    with h5py.File(filename, "w") as output:
        output.attrs.update(nrx=1, dt=4e-9)
        samples = output.create_dataset("rxs/rx1/Ez", data=[[1, 2], [3, 4], [5, 6]])
        samples.attrs["TimeSampleOffset"] = 2e-9

    result = main(
        [
            str(filename),
            "Ez",
            "-save",
            "--depth-layer",
            ".4",
            "2e8",
            "--halfspace-velocity",
            "1e8",
        ]
    )
    figure = result.gcf()
    ax = figure.axes[0]
    assert ax.get_ylabel() == "Depth [m]"
    assert ax.yaxis_inverted()
    np.testing.assert_allclose(ax.collections[0].get_coordinates()[:, 0, 1], [0, 0.4, 0.6, 0.8])
    assert (tmp_path / "scan_rx1_depth.png").is_file()
    plt.close(figure)


def test_homogeneous_depth_and_layer_boundaries():
    times = np.array([-2, 0, 4, 8, 12]) * 1e-9
    np.testing.assert_allclose(_depth_edges(times, (), 2e8), [-0.2, 0, 0.4, 0.8, 1.2])
    np.testing.assert_allclose(
        _depth_edges(times, [(0.4, 2e8), (0.2, 1e8)], 3e8), [-0.2, 0, 0.4, 0.6, 1.2]
    )


@pytest.mark.parametrize(
    ("layers", "velocity", "message"),
    [([(-1, 1e8)], 1e8, "thickness"), ([(1, 0)], 1e8, "velocities"), ([], np.nan, "velocities")],
)
def test_depth_axis_rejects_invalid_layers(layers, velocity, message):
    with pytest.raises(ValueError, match=message):
        _depth_edges(np.arange(3), layers, velocity)

"""Plot the two A-scans above the buried copper cylinder."""

import argparse
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np


def time_ns(dataset):
    """Use the stored sample times, including the Yee offset for magnetic fields."""
    return 1e9 * (
        dataset.attrs["TimeSampleOffset"] + dataset.attrs["SampleInterval"] * np.arange(len(dataset))
    )


def plot(directory):
    fig, axes = plt.subplots(2, 1, figsize=(8, 4.8), sharex=True, layout="constrained")
    for ax, mode, field, label, color in (
        (axes[0], "TM", "Ez", "Ez (V/m)", "#08695b"),
        (axes[1], "TE", "Hz", "Hz (A/m)", "#b54c18"),
    ):
        with h5py.File(directory / f"copper_{mode}.h5") as result:
            probe = result[f"rxs/rx1/{field}"]
            ax.plot(time_ns(probe), probe[:], color=color)
            ax.set(title=f"{mode} polarization", ylabel=label)
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.margins(x=0)
    axes[-1].set_xlabel("Time (ns)")
    fig.savefig(directory / "traces.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("results/copper_cylinder_2d"))
    plot(parser.parse_args().directory)

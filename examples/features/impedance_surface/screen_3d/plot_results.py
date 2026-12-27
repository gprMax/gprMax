"""Compare the on-axis field and the two independent traces on the screen."""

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
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True, layout="constrained")
    for target, label, color in (
        ("air", "Air", "#525a6d"),
        ("screen", "Screen", "#08695b"),
        ("cylinder", "Oblique cylinder", "#b54c18"),
    ):
        with h5py.File(directory / f"{target}.h5") as result:
            probe = result["rxs/rx1/Ez"]
            axes[0].plot(time_ns(probe), probe[:], label=label, color=color)
    axes[0].set(title="Probe behind the target", ylabel="Ez (V/m)")
    with h5py.File(directory / "screen.h5") as result:
        primary = result["rxs/rx2/Ez"]
        extra = result[primary.attrs["ExtraTraces"]]
        masks = [primary.attrs["RegionMask"], *extra.attrs["RegionMasks"]]
        traces = np.column_stack((primary[:], extra[:]))
        for mask, values in zip(masks, traces.T):
            axes[1].plot(time_ns(primary), values, label=f"Mask {mask}")
    axes[1].set(title="Probe on the copper screen", ylabel="Ez (V/m)")
    for axis in axes:
        axis.legend(loc="upper right", frameon=False)
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.margins(x=0)
    axes[-1].set_xlabel("Time (ns)")
    fig.savefig(directory / "traces.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("results/screen_3d"))
    plot(parser.parse_args().directory)

"""Compare the three tangential electric field probes at the copper block."""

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
    with h5py.File(directory / "pec_pmc_contacts.h5") as result:
        for rx in result["rxs"].values():
            if "Ez" not in rx:
                continue
            probe = rx["Ez"]
            name = rx.attrs["Name"]
            if name == "air_contact":
                axes[0].plot(time_ns(probe), probe[:], color="#08695b")
            else:
                style = "--" if name == "pmc_contact" else "-"
                axes[1].plot(time_ns(probe), probe[:], style, label=name)
    axes[0].set(title="Copper face in air", ylabel="Ez (V/m)")
    axes[1].set(title="Copper faces touching PEC and PMC", ylabel="Ez (V/m)")
    axes[1].legend(frameon=False)
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.margins(x=0)
    axes[-1].set_xlabel("Time (ns)")
    fig.savefig(directory / "traces.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("results/pec_pmc_contacts"))
    plot(parser.parse_args().directory)

"""Plot the start of the drive and the port reflection for the two guide examples."""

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
    for ax, case, field, label, color in (
        (axes[0], "TM_pmc", "Ez", "Ez (V/m)", "#08695b"),
        (axes[1], "TE_foster", "Hz", "Hz (A/m)", "#b54c18"),
    ):
        with h5py.File(directory / f"{case}.h5") as result:
            probe = result[f"rxs/rx1/{field}"]
            port = result["eigenmode_ports/port1"]
            s11 = port["S"][0, 0]
            if port["power_wave_valid_S"][0, 0] and port["coefficient_valid_S"][0, 0]:
                reflection = f"S11 at 22 GHz = {20 * np.log10(abs(s11)):.2f} dB"
            else:
                reflection = "No valid power wave at 22 GHz"
            time = time_ns(probe)
            start = time <= 0.45
            ax.plot(time[start], probe[:][start], color=color)
            ax.set(title=f"{case.replace('_', ' ')}    {reflection}", ylabel=label)
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.margins(x=0)
    axes[-1].set_xlabel("Time (ns)")
    fig.savefig(directory / "traces.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("results/matched_port_2d"))
    plot(parser.parse_args().directory)

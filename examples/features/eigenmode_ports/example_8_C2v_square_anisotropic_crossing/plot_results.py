"""Plot two-port response and polarization through the anisotropic crossing."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXAMPLE_DIR = Path(__file__).resolve().parent
PLOT_FLOOR_DB = -120.0
MODE_LABELS = {3: 'TE02 / Ex', 4: 'TE10 / Ey'}


def read_sparameters(stem):
    """Read valid port-1 power waves, grouped by destination port and mode."""
    path = stem.with_name(stem.name + "_sparameters.csv")
    traces = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if int(row["source_port"]) == 1 and int(row["power_wave_valid"]):
                key = (int(row["destination_port"]), int(row["destination_mode"]))
                traces[key].append(
                    (float(row["frequency_hz"]) * 1e-9, float(row["S_magnitude_db"]))
                )
    if not traces:
        raise ValueError(f"No valid port-1 power-wave samples found in {path}")
    return {key: np.asarray(sorted(values)) for key, values in traces.items()}


def crossing_frequency(frequencies, neff):
    """Linearly locate the crossing of two tracked phase-index branches."""
    difference = np.real(neff[:, 0] - neff[:, 1])
    exact = np.flatnonzero(difference == 0)
    if exact.size:
        return float(frequencies[exact[0]])
    changes = np.flatnonzero(difference[:-1] * difference[1:] < 0)
    if not changes.size:
        raise ValueError("The retained anchors do not bracket a crossing")
    index = int(changes[0])
    fraction = difference[index] / (difference[index] - difference[index + 1])
    return float(frequencies[index] + fraction * (frequencies[index + 1] - frequencies[index]))


def plot_results(stem):
    """Create one modal S11/S21 and polarization summary."""
    stem = Path(stem)
    traces = read_sparameters(stem)
    with h5py.File(stem.with_suffix(".h5")) as output:
        port = output["eigenmode_ports/port1"]
        launched_mode = int(port.attrs["ExcitationModes"][0])
        tracking = port["mode_tracking"]
        initial = tracking["requested_frequencies"].size
        added = tracking["adaptive_frequencies"].size
        receiver = output["rxs/rx1"]
        ex = np.asarray(receiver["Ex"][...])
        ey = np.asarray(receiver["Ey"][...])
        time_ns = np.arange(ex.size) * float(output.attrs["dt"]) * 1e9
        crossing_ghz = crossing_frequency(
            np.asarray(port.attrs["AnchorFrequencies"]) * 1e-9,
            np.asarray(port["anchor_complex_neff"]),
        )

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    for (port_number, mode), values in sorted(traces.items()):
        axes[0].plot(
            values[:, 0],
            np.maximum(values[:, 1], PLOT_FLOOR_DB),
            marker="o",
            markersize=3,
            label=f"S{port_number}1 into mode {mode} ({MODE_LABELS[mode]})",
        )
    axes[0].axvline(
        crossing_ghz,
        color="0.35",
        linestyle=":",
        label=f"tracked crossing ({crossing_ghz:.2f} GHz)",
    )
    axes[0].set(
        title="Reflection and transmission through the crossing",
        xlabel="Frequency (GHz)",
        ylabel=f"Magnitude (dB, floor {PLOT_FLOOR_DB:g} dB)",
        ylim=(PLOT_FLOOR_DB - 4, 5),
    )

    scale = max(float(np.max(np.abs(ex))), float(np.max(np.abs(ey))), np.finfo(float).tiny)
    axes[1].plot(time_ns, ex / scale, label="Ex")
    axes[1].plot(time_ns, ey / scale, label="Ey", linestyle="--")
    axes[1].set(
        title="Interior probe polarization",
        xlabel="Time (ns)",
        ylabel="Normalized electric field",
        ylim=(-1.05, 1.05),
    )
    for axis in axes:
        axis.grid(True, alpha=0.3)
    axes[0].legend(loc="upper right", bbox_to_anchor=(1, 0.91), fontsize=9)
    axes[1].legend()
    figure.suptitle(
        f"Square anisotropic guide  ·  mode {launched_mode} ({MODE_LABELS[launched_mode]})"
        f"  ·  {initial} initial + {added} added anchors"
    )
    path = stem.with_name(stem.name + "_results.png")
    figure.savefig(path, dpi=180)
    plt.close(figure)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", type=int, choices=(3, 4), default=3)
    parser.add_argument("--input", type=Path, help="simulation output path without .h5")
    args = parser.parse_args()
    stem = args.input or EXAMPLE_DIR / f"square_crossing_mode{args.mode}"
    print(plot_results(stem))


if __name__ == "__main__":
    main()

"""Plot S-parameters and transient fields for the curved waveguide."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


EXAMPLE_DIR = Path(__file__).resolve().parent
OUTPUT_STEM = EXAMPLE_DIR / "curved_waveguide"
SPARAMETER_PLOT_PATH = EXAMPLE_DIR / "curved_waveguide_sparameters.png"
FIELD_PLOT_PATH = EXAMPLE_DIR / "curved_waveguide_field_propagation.png"
PLOT_FLOOR_DB = -100.0


def read_sparameters(stem: Path):
    """Return valid CSV rows grouped by source/destination port and mode."""

    path = stem.with_name(stem.name + "_sparameters.csv")
    traces = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["coefficient_valid"] != "1" or row["power_wave_valid"] != "1":
                continue
            key = (
                int(row["source_port"]),
                int(row["source_mode"]),
                int(row["destination_port"]),
                int(row["destination_mode"]),
            )
            traces[key].append((float(row["frequency_hz"]) * 1e-9, float(row["S_magnitude_db"])))
    if not traces:
        raise ValueError(f"No valid S-parameter rows found in {path}")
    return {key: np.asarray(sorted(values), dtype=np.float64) for key, values in traces.items()}


def plot_sparameters(axis, traces):
    """Plot every valid source/destination port and mode combination."""

    for (
        source_port,
        source_mode,
        destination_port,
        destination_mode,
    ), data in sorted(traces.items()):
        axis.plot(
            data[:, 0],
            np.maximum(data[:, 1], PLOT_FLOOR_DB),
            marker="o",
            markevery=5,
            markersize=4,
            linewidth=1.7,
            label=f"S{destination_port}{source_port}, mode {source_mode} → {destination_mode}",
        )
    axis.set_title("Mode conversion at a 90° bend between matched ports")
    axis.set_xlabel("Frequency (GHz)")
    axis.set_ylabel("Magnitude (dB)")
    axis.set_ylim(max(PLOT_FLOOR_DB, axis.get_ylim()[0] - 5), 2)
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize="small", ncols=2, loc="lower left")


def read_field_snapshots(stem: Path, field: str = "Ez"):
    """Read adjacent 2D snapshots in physical-time order."""

    snapshot_dir = stem.with_name(stem.name + "_snaps")
    paths = list(snapshot_dir.glob("*.h5"))
    if not paths:
        raise FileNotFoundError(f"No snapshots found in {snapshot_dir}; run the model before plotting")

    # Ignore snapshots left over from an earlier run on a different grid.
    with h5py.File(stem.with_suffix(".h5")) as run:
        shape = run.attrs["nx_ny_nz"]
    snapshots = []
    for path in paths:
        with h5py.File(path, "r") as output:
            if field not in output:
                raise KeyError(f"Snapshot {path} does not contain field {field!r}")
            if not np.array_equal(output[field].shape, shape):
                continue
            values = np.squeeze(output[field][...])
            if values.ndim != 2:
                raise ValueError(f"Snapshot {path} field {field!r} is not two-dimensional")
            spacing = np.asarray(output.attrs["dx_dy_dz"], dtype=np.float64)
            extent = (
                0.0,
                values.shape[0] * spacing[0] * 1e3,
                0.0,
                values.shape[1] * spacing[1] * 1e3,
            )
            snapshots.append((float(output.attrs["time"]) * 1e9, values.T, extent))
    if not snapshots:
        raise ValueError(f"No snapshots match the main grid in {snapshot_dir}")
    return sorted(snapshots, key=lambda snapshot: snapshot[0])


def draw_bend(axis):
    """Mark the two matched apertures and the edges of the slab in mm."""
    angle = np.linspace(-np.pi / 2, 0, 65)
    for radius in (5, 25):
        x = np.r_[20, 100 + radius * np.cos(angle), 100 + radius]
        y = np.r_[65 - radius, 65 + radius * np.sin(angle), 165]
        axis.plot(x, y, color="#16374e", linewidth=0.8, alpha=0.55)
    axis.plot([20, 20], [5, 95], color="#bd590e", linewidth=2.5)
    axis.plot([70, 160], [165, 165], color="#157657", linewidth=2.5)


def plot_field_snapshots(stem: Path, plot_path: Path, field: str = "Ez"):
    """Write one common-scale panel for each requested snapshot time."""

    snapshots = read_field_snapshots(stem, field)
    limit = max(float(np.max(np.abs(values))) for _, values, _ in snapshots)
    if not np.isfinite(limit) or limit == 0:
        raise ValueError(f"Snapshots contain no finite non-zero {field} values")

    columns = min(4, (len(snapshots) + 1) // 2)
    rows = int(np.ceil(len(snapshots) / columns))
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(4.2 * columns, 3.5 * rows),
        constrained_layout=True,
        squeeze=False,
    )
    image = None
    active_axes = []
    for axis, (time_ns, values, extent) in zip(axes.flat, snapshots):
        active_axes.append(axis)
        image = axis.imshow(
            values,
            origin="lower",
            extent=extent,
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
            interpolation="nearest",
            aspect="equal",
        )
        draw_bend(axis)
        axis.set_title(f"t = {time_ns:.2f} ns")
        axis.set_xlabel("x (mm)")
        axis.set_ylabel("y (mm)")
    for axis in axes.flat[len(snapshots) :]:
        axis.set_visible(False)
    figure.colorbar(image, ax=active_axes, label=f"{field} (V/m)")
    figure.suptitle("Pulse propagation from port 1 (orange) to port 2 (green)")
    figure.savefig(plot_path, dpi=180)
    plt.close(figure)
    print(f"Wrote {plot_path}")


def main():
    traces = read_sparameters(OUTPUT_STEM)
    figure, axis = plt.subplots(figsize=(9.2, 5.4), constrained_layout=True)
    plot_sparameters(axis, traces)
    figure.savefig(SPARAMETER_PLOT_PATH, dpi=180)
    plt.close(figure)
    print(f"Wrote {SPARAMETER_PLOT_PATH}")
    plot_field_snapshots(OUTPUT_STEM, FIELD_PLOT_PATH)


if __name__ == "__main__":
    main()

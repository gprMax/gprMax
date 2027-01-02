"""Plot the matched guide, measured S-parameters, modal anchors and pulse."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle


EXAMPLE_DIR = Path(__file__).resolve().parent
OUTPUT_STEM = EXAMPLE_DIR / "straight_waveguide"
GEOMETRY_PLOT_PATH = EXAMPLE_DIR / "straight_waveguide_geometry.png"
AUXILIARY_PLOT_PATH = EXAMPLE_DIR / "straight_waveguide_auxiliary.png"
SPARAMETER_PLOT_PATH = EXAMPLE_DIR / "straight_waveguide_sparameters.png"
FIELD_PLOT_PATH = EXAMPLE_DIR / "straight_waveguide_field_propagation.png"
PLOT_FLOOR_DB = -200.0
BLUE, ORANGE, GREEN = "#1f6f9e", "#bd590e", "#157657"


INK, CORE, PML = "#16374e", "#dcecf4", "#cdd8e0"


def _pulse(ax, start, end, label):
    ax.annotate(
        "", (end, 47), (start, 47), arrowprops={"arrowstyle": "-|>", "lw": 2.4, "color": BLUE}
    )
    ax.text((start + end) / 2, 52, label, ha="center", color=BLUE, weight="bold")


def plot_geometry(path: Path):
    """Draw just the main grid, with both matched planes at the ends of the slab."""
    fig, ax = plt.subplots(figsize=(11.5, 4.55), layout="constrained")
    ax.add_patch(Rectangle((30, 40), 240, 20, facecolor=CORE))
    for y in (0, 95):
        ax.add_patch(Rectangle((0, y), 300, 5, facecolor=PML))
        ax.text(150, y + 2.5, "PML", ha="center", va="center", fontsize=9, color=INK)
    for x in (0, 295):
        ax.add_patch(Rectangle((x, 5), 5, 90, facecolor=PML))
        ax.text(x + 2.5, 50, "PML", ha="center", va="center", rotation=90, fontsize=9, color=INK)

    for x, color, label, gap_center in (
        (30, ORANGE, "Port 1   ·   driven", 17.5),
        (270, GREEN, "Port 2   ·   passive", 282.5),
    ):
        ax.plot([x, x], [5, 95], color=color, lw=3.5, solid_capstyle="butt")
        ax.text(x, 106, label, ha="center", color=color, weight="bold")
        ax.text(gap_center, 50, "Air", ha="center", va="center", color=INK)
        ax.annotate(
            "",
            (gap_center + 12.5, 30),
            (gap_center - 12.5, 30),
            arrowprops={"arrowstyle": "<->", "color": INK},
        )
        ax.text(gap_center, 23, "25 mm", ha="center", color=INK, fontsize=9)

    ax.text(150, 106, "Main grid", ha="center", color=INK, weight="bold")
    ax.text(150, 76, "Air cladding", ha="center", color=INK)
    ax.text(
        90,
        50,
        r"Dielectric core, $\varepsilon_r = 9$",
        ha="center",
        va="center",
        color=INK,
        weight="bold",
    )
    _pulse(ax, 150, 252, "4–6 GHz pulse")
    ax.annotate("", (130, 40), (130, 5), arrowprops={"arrowstyle": "<->", "color": INK})
    ax.text(134, 22.5, "35 mm of air", va="center", color=INK)
    ax.set(
        xlim=(0, 300),
        ylim=(0, 100),
        xlabel="x (mm)",
        ylabel="y (mm)",
        xticks=[0, 30, 90, 150, 210, 270, 300],
        yticks=[0, 20, 40, 60, 80, 100],
    )
    ax.set_aspect("equal", adjustable="box")
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(f"Wrote {path}")


def plot_auxiliary(path: Path):
    """Show the two automatic matched guides, with distance measured from each port."""
    fig, axes = plt.subplots(
        1, 2, figsize=(10.8, 3.95), sharey=True, gridspec_kw={"wspace": 0.15}, layout="constrained"
    )
    # Each 1 mm cell counts away from its aperture. Port 1 faces +x, so
    # its auxiliary grid extends to the left. Port 2 is the mirror image.
    for ax, number, color, role in (
        (axes[0], 1, ORANGE, "Driven guide"),
        (axes[1], 2, GREEN, "Passive guide"),
    ):
        ax.set_title(f"Port {number}   ·   {role}", color=color, weight="bold", pad=10)
        ax.axhspan(40, 60, color=CORE)
        ax.axvspan(18, 30, color=PML)
        ax.axvline(0, color=color, lw=4, solid_capstyle="butt", clip_on=False, zorder=4)
        ax.text(24, 50, "PML\n12 cells", color=INK, ha="center", va="center", weight="bold")
        ax.set(ylim=(5, 95), yticks=[5, 40, 60, 95], xlabel=f"Distance from port {number} (mm)")
        ax.tick_params(length=3, color=INK)
        for edge in ax.spines.values():
            edge.set_color(INK)
        ax.text(6 if number == 1 else 9, 20, "Air cladding", ha="center", va="center", color=INK)

    left, right = axes
    left.set(xlim=(30, 0), xticks=[30, 18, 12, 0], ylabel="y on main grid (mm)")
    left.axvline(12, ls="--", color=INK, lw=1.5)
    left.annotate(
        "Launch plane",
        (12, 73),
        (6, 82),
        ha="center",
        color=INK,
        arrowprops={"arrowstyle": "->", "color": INK},
    )
    _pulse(left, 11.7, 0.4, "Launch")
    right.set(xlim=(0, 30), xticks=[0, 18, 30])
    right.text(9, 79, "No source", ha="center", color=INK)
    _pulse(right, 0.4, 17.6, "Transmission")
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(f"Wrote {path}")


def read_sparameters(stem: Path):
    """Return valid CSV rows grouped by source/destination port and mode."""

    path = stem.with_name(stem.name + "_sparameters.csv")
    traces = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["power_wave_valid"] != "1" or row["coefficient_valid"] != "1":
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
    """Plot all valid source/destination port and mode combinations."""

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
            markersize=4,
            linewidth=2,
            label=f"S{destination_port}{source_port}, mode {source_mode} → {destination_mode}",
        )
    axis.set_title("Transmission and reflection between matched ports")
    axis.set_xlabel("Frequency (GHz)")
    axis.set_ylabel("Magnitude (dB)")
    axis.set_ylim(PLOT_FLOOR_DB, 10)
    axis.grid(True, alpha=0.3)
    axis.legend(ncols=2, loc="upper center", bbox_to_anchor=(0.5, 0.84))


def plot_frequencies(axis, stem):
    """Contrast the adaptive port solves with the requested measurement grid."""
    with h5py.File(stem.with_suffix(".h5")) as output:
        port = output["eigenmode_ports/port1"]
        tracking = port["mode_tracking"]
        initial = tracking["requested_frequencies"][:] * 1e-9
        refined = tracking["adaptive_frequencies"][:] * 1e-9
        measured = port["frequency"][:] * 1e-9
    axis.axvspan(measured[0], measured[-1], color=BLUE, alpha=0.08)
    axis.set_yticks(
        [2, 1, 0],
        [
            f"Initial anchors ({len(initial)})",
            f"Added ({len(refined)})",
            f"DFT bins ({len(measured)})",
        ],
    )
    for level, values, color in ((2, initial, ORANGE), (1, refined, GREEN), (0, measured, BLUE)):
        axis.plot(
            values, np.full_like(values, level), "|", color=color, markersize=13, markeredgewidth=2
        )
    axis.set(
        ylim=(-0.55, 2.55),
        title="Port 1 solve frequencies and measurement band",
        xlabel="Frequency (GHz)",
    )
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(axis="y", length=0)


def read_field_snapshots(
    stem: Path,
    field: str = "Ez",
    maximum_time_ns: float | None = None,
):
    """Read adjacent 2D snapshots in physical-time order, optionally capped."""

    snapshot_dir = stem.with_name(stem.name + "_snaps")
    paths = list(snapshot_dir.glob("*.h5"))
    if not paths:
        raise FileNotFoundError(
            f"No snapshots found in {snapshot_dir}; run the model before plotting"
        )

    # A previous version of the example used a narrower domain and
    # different snapshot times. Only plot full-grid fields for this run.
    shape = None
    if stem.with_suffix(".h5").exists():
        with h5py.File(stem.with_suffix(".h5")) as run:
            shape = run.attrs.get("nx_ny_nz")
    snapshots = []
    for path in paths:
        with h5py.File(path, "r") as output:
            if field not in output:
                raise KeyError(f"Snapshot {path} does not contain field {field!r}")
            if shape is not None and not np.array_equal(output[field].shape, shape):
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
    snapshots.sort(key=lambda snapshot: snapshot[0])
    if maximum_time_ns is not None:
        snapshots = [snapshot for snapshot in snapshots if snapshot[0] <= maximum_time_ns + 0.01]
    if not snapshots:
        raise ValueError(f"No snapshots at or before {maximum_time_ns:g} ns in {snapshot_dir}")
    return snapshots


def plot_field_snapshots(
    stem: Path,
    plot_path: Path,
    title: str,
    field: str = "Ez",
    maximum_time_ns: float | None = None,
):
    """Write one common-scale panel for each requested snapshot time."""

    snapshots = read_field_snapshots(stem, field, maximum_time_ns)
    limit = max(float(np.max(np.abs(values))) for _, values, _ in snapshots)
    if not np.isfinite(limit) or limit == 0:
        raise ValueError(f"Snapshots contain no finite non-zero {field} values")

    columns = len(snapshots) if len(snapshots) <= 4 else min(4, (len(snapshots) + 1) // 2)
    rows = int(np.ceil(len(snapshots) / columns))
    figure = plt.figure(figsize=(3.8 * columns, 2.6 * (rows + 1)), layout="constrained")
    grid = figure.add_gridspec(rows + 1, columns)
    trace = figure.add_subplot(grid[0, :])
    with h5py.File(stem.with_suffix(".h5")) as output:
        for receiver in output["rxs"].values():
            samples = receiver[field][:]
            time = np.arange(len(samples)) * output.attrs["dt"] * 1e9
            x = receiver.attrs["Position"][0] * 1e3
            trace.plot(time, samples, label=f"x = {x:g} mm")
    trace.set(xlabel="Time (ns)", ylabel=f"{field} (V/m)", xlim=(0, time[-1]))
    trace.legend(loc="upper left")
    trace.grid(alpha=0.25)
    image = None
    active_axes = []
    for index, (time_ns, values, extent) in enumerate(snapshots):
        axis = figure.add_subplot(grid[1 + index // columns, index % columns])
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
        axis.plot([30, 30], [5, 95], color=ORANGE, lw=2, clip_on=False)
        axis.plot([270, 270], [5, 95], color=GREEN, lw=2, clip_on=False)
        axis.set_xticks([0, 75, 150, 225, 300])
        axis.set_title(f"t = {time_ns:.2f} ns")
        axis.set_xlabel("x (mm)")
        axis.set_ylabel("y (mm)")
    figure.colorbar(image, ax=active_axes, label=f"{field} (V/m)")
    figure.suptitle(title)
    figure.savefig(plot_path, dpi=180)
    plt.close(figure)
    print(f"Wrote {plot_path}")


def main():
    plot_geometry(GEOMETRY_PLOT_PATH)
    plot_auxiliary(AUXILIARY_PLOT_PATH)
    traces = read_sparameters(OUTPUT_STEM)
    figure, (response, frequencies) = plt.subplots(
        2, 1, figsize=(8.2, 6.6), height_ratios=[3, 1], layout="constrained"
    )
    plot_sparameters(response, traces)
    plot_frequencies(frequencies, OUTPUT_STEM)
    figure.savefig(SPARAMETER_PLOT_PATH, dpi=180)
    plt.close(figure)
    print(f"Wrote {SPARAMETER_PLOT_PATH}")
    plot_field_snapshots(
        OUTPUT_STEM,
        FIELD_PLOT_PATH,
        "Broadband pulse travelling from port 1 to port 2",
    )


if __name__ == "__main__":
    main()

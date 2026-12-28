"""Compare measured TE10 transmission loss with the copper mode prediction."""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

RESULTS = Path("results/rectangular_waveguide_comparison")
FMIN = 130e9
FMAX = 150e9
C0 = 299_792_458.0


def read_ports(path: Path):
    """Read the power waves and spacing of the two x-normal reference planes."""
    with h5py.File(path, "r") as output:
        left, right = [output[f"eigenmode_ports/port{number}"] for number in (1, 2)]
        frequency = left["frequency"][:]
        if not np.array_equal(frequency, right["frequency"][:]):
            raise ValueError(f"{path} has different input and output frequency grids")
        for port in (left, right):
            valid = port["power_wave_valid_S"][0] & port["coefficient_valid_S"][0]
            if not np.all(valid & np.isfinite(port["S"][0])):
                raise ValueError(f"{path} has invalid power-wave samples at {port.name}")
        distance = (right.attrs["PlaneIndex"] - left.attrs["PlaneIndex"]) * output.attrs["dx_dy_dz"][0]
        if distance <= 0 or np.any(right["S"][0] == 0):
            raise ValueError(f"Check port positions and transmission in {path}")
        return frequency, distance, left["S"][0], right["S"][0]


def read_neff(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read valid mode-1 FDFD anchor effective indices in the plotted band."""

    with h5py.File(path, "r") as output:
        group = output["eigenmode_ports/port1"]
        frequencies = np.asarray(
            group.attrs["CandidateAnchorFrequencies"],
            dtype=np.float64,
        )
        neff = np.asarray(group["anchor_complex_neff"], dtype=np.complex128)[:, 0]
        valid = np.asarray(group["anchor_mode_valid"], dtype=bool)[:, 0]
        reference_valid = np.asarray(
            group["anchor_mode_reference_valid"],
            dtype=bool,
        )[:, 0]
    selected = valid & reference_valid & (frequencies >= FMIN) & (frequencies <= FMAX)
    if np.count_nonzero(selected) < 2:
        raise RuntimeError(f"{path} has fewer than two valid in-band TE10 anchors")
    order = np.argsort(frequencies[selected])
    return frequencies[selected][order], neff[selected][order]


def read_receiver(path: Path, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Read one named receiver's Ez samples and their stagger-aware times."""

    with h5py.File(path, "r") as output:
        receivers = output.get("rxs")
        if receivers is None:
            raise KeyError(f"{path} contains no receiver outputs")
        for group in receivers.values():
            stored_name = group.attrs.get("Name", "")
            if isinstance(stored_name, bytes):
                stored_name = stored_name.decode("utf-8")
            if stored_name != name:
                continue
            dataset = group["Ez"]
            values = np.asarray(dataset, dtype=np.float64)
            interval = float(dataset.attrs["SampleInterval"])
            offset = float(dataset.attrs["TimeSampleOffset"])
            time = offset + interval * np.arange(values.size, dtype=np.float64)
            return time, values
    raise KeyError(f"{path} has no receiver named {name!r}")


def wall_trace(path: Path) -> tuple[np.ndarray, np.ndarray, float]:
    """Return wall Ez normalized by peak centre Ez and its peak ratio."""

    centre_time, centre = read_receiver(path, "aperture_centre")
    wall_time, wall = read_receiver(path, "lower_sidewall_tangential")
    if not np.array_equal(centre_time, wall_time):
        raise RuntimeError(f"receiver sample times differ in {path}")
    centre_peak = float(np.max(np.abs(centre), initial=0.0))
    if not np.isfinite(centre_peak) or centre_peak == 0:
        raise RuntimeError(f"{path} has no finite non-zero aperture-centre Ez")
    normalized = wall / centre_peak
    ratio = float(np.max(np.abs(normalized), initial=0.0))
    return wall_time, normalized, ratio


def attenuation_db_per_m(frequency: np.ndarray, neff: np.ndarray) -> np.ndarray:
    """Convert the passive e^(-j beta x) neff convention to positive dB/m."""

    alpha = -(2 * np.pi * frequency / C0) * np.imag(neff)
    return 20 / np.log(10) * alpha


def plot_comparison(pec_path: Path, copper_path: Path, destination: Path) -> None:
    """Compare the two port measurements, the modal prediction and the local field."""

    frequency, length, pec_s11, pec_s21 = read_ports(pec_path)
    copper_bins, copper_length, copper_s11, copper_s21 = read_ports(copper_path)
    if not np.array_equal(frequency, copper_bins) or length != copper_length:
        raise ValueError("Use the same measurement frequencies and port spacing for both guides")
    # Divide out the small transmission error in the equal-length PEC control.
    measured = -20 * np.log10(np.abs(copper_s21 / pec_s21)) / length
    pec_frequency, pec_neff = read_neff(pec_path)
    copper_frequency, copper_neff = read_neff(copper_path)
    predicted = attenuation_db_per_m(copper_frequency, copper_neff)
    # Each port refines independently. The automatic set includes the band centre.
    pec_index = int(np.argmin(np.abs(pec_frequency - 140e9)))
    centre_index = int(np.argmin(np.abs(copper_frequency - 140e9)))
    centre_bin = int(np.argmin(np.abs(frequency - 140e9)))
    if any(value != 140e9 for value in (frequency[centre_bin], pec_frequency[pec_index], copper_frequency[centre_index])):
        raise RuntimeError("Both guides need a valid 140 GHz TE10 reference")

    pec_time, pec_wall, pec_ratio = wall_trace(pec_path)
    copper_time, copper_wall, copper_ratio = wall_trace(copper_path)
    if not np.array_equal(pec_time, copper_time):
        raise ValueError("Use the same time step and record length for both guides")
    if copper_ratio == 0:
        raise RuntimeError("copper wall-tangential Ez is unexpectedly zero")

    figure = Figure(figsize=(9.6, 7.2), constrained_layout=True)
    FigureCanvasAgg(figure)
    grid = figure.add_gridspec(2, 2)
    transmission = figure.add_subplot(grid[0, 0])
    loss = figure.add_subplot(grid[0, 1])
    wall = figure.add_subplot(grid[1, :])
    copper, control = "#b34416", "#006b70"

    ghz = frequency * 1e-9
    transmission.plot(ghz, 20 * np.log10(np.abs(pec_s21)), "s-", color=control, label="PEC")
    transmission.plot(ghz, 20 * np.log10(np.abs(copper_s21)), "o-", color=copper, label="Copper")
    transmission.set(title="Transmission between matched ports", ylabel=r"$|S_{21}|$ (dB)")
    transmission.legend(loc="center left")

    loss.plot(copper_frequency * 1e-9, predicted, color=control, lw=2, label="Modal index")
    loss.plot(ghz, measured, "o", mfc="white", mec=copper, mew=2, label="Port measurement")
    loss.set(title="Copper attenuation", ylabel="Loss (dB/m)")
    loss.legend()
    for ax in (transmission, loss):
        ax.set(xlabel="Frequency (GHz)", xticks=ghz)

    wall.plot(copper_time * 1e12, copper_wall * 1e4, color=copper, label="Copper")
    wall.plot(pec_time * 1e12, pec_wall * 1e4, "--", color=control, label="PEC")
    wall.set(
        title="Tangential electric field at the lower side wall",
        xlabel="Time (ps)",
        ylabel=r"$10^4 E_{z,\,wall}/\max|E_{z,\,centre}|$",
        xlim=(0, 160),
    )
    wall.legend(loc="upper right")
    for ax in (transmission, loss, wall):
        ax.grid(alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
    figure.suptitle(f"TE10 in a {1e3 * length:g} mm rectangular guide", weight="bold", size=15)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=180)
    figure.clear()

    print(f"Both guides have valid power waves at all {frequency.size} frequencies.")
    for label, s11, s21 in (("PEC", pec_s11, pec_s21), ("Copper", copper_s11, copper_s21)):
        print(f"{label} peak S11 {20 * np.log10(np.max(np.abs(s11))):.2f} dB, "
              f"140 GHz S21 {20 * np.log10(abs(s21[centre_bin])):.6f} dB")
    print(f"140 GHz effective index   PEC {pec_neff[pec_index]:.9g}   copper {copper_neff[centre_index]:.9g}")
    print(f"140 GHz attenuation   measured {measured[centre_bin]:.6g} dB/m   modal {predicted[centre_index]:.6g} dB/m")
    print(f"Peak |Ez_wall|/|Ez_centre|   PEC {pec_ratio:.6g}   copper {copper_ratio:.6g}")
    print(f"Wrote {destination}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=RESULTS)
    parser.add_argument("--pec", type=Path, help="override the PEC result path")
    parser.add_argument("--copper", type=Path, help="override the copper result path")
    parser.add_argument("--output", type=Path, help="override the figure path")
    args = parser.parse_args()
    plot_comparison(
        args.pec or args.directory / "pec_rectangular_waveguide.h5",
        args.copper or args.directory / "copper_rectangular_waveguide.h5",
        args.output or args.directory / "rectangular_waveguide_eigenmode_comparison.png",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

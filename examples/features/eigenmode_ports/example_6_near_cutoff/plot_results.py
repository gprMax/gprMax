"""Plot generalized and physical TE10 S parameters across cutoff."""

from __future__ import annotations

import csv
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "near_cutoff_sparameters.csv"
OUTPUT = ROOT / "near_cutoff_sparameters.png"
C = 299_792_458.0
WIDTH = 0.006
CUTOFF = C / (2 * WIDTH)


def series(destination_port):
    with CSV_PATH.open(newline="", encoding="utf-8") as stream:
        rows = [
            row for row in csv.DictReader(stream)
            if int(row["source_port"]) == 1
            and int(row["source_mode"]) == 1
            and int(row["destination_port"]) == destination_port
            and int(row["destination_mode"]) == 1
        ]
    rows.sort(key=lambda row: float(row["frequency_hz"]))
    return {
        "frequency": np.asarray([float(row["frequency_hz"]) for row in rows]),
        "value": np.asarray([
            float(row["S_real"]) + 1j * float(row["S_imag"]) for row in rows
        ]),
        "coefficient_valid": np.asarray([
            bool(int(row["coefficient_valid"]))
            for row in rows
        ]),
        "power_wave_valid": np.asarray([
            bool(int(row["power_wave_valid"])) for row in rows
        ]),
    }


def analytical_s21(frequency):
    k0 = 2 * np.pi * frequency / C
    kc = np.pi / WIDTH
    beta = np.empty(frequency.shape, dtype=complex)
    propagating = frequency > CUTOFF
    beta[propagating] = np.sqrt(k0[propagating] ** 2 - kc ** 2)
    beta[~propagating] = -1j * np.sqrt(kc ** 2 - k0[~propagating] ** 2)
    return np.exp(-1j * beta * 0.012)


def plot_anchors(axis, s21):
    """Show how the automatic modal solves bracket the measurement bins near cutoff."""
    with h5py.File(ROOT / "near_cutoff.h5") as result:
        tracking = result["eigenmode_ports/port1/mode_tracking"]
        initial = tracking["requested_frequencies"][:]
        added = tracking["adaptive_frequencies"][:]
    axis.set_xlim(24.2, 25.8)
    rows = [(initial, "Initial anchors", "#bd590e")]
    if added.size:
        rows.append((added, "Added solves", "#157657"))
    axis.set_ylim(-0.6, len(rows) + 0.75)
    axis.set_yticks(range(len(rows) + 1), ["DFT bins"] + [label for _, label, _ in rows])
    axis.tick_params(axis="y", length=0)
    for row, (values, _, colour) in enumerate(rows, start=1):
        axis.plot(values * 1e-9, np.full_like(values, row), "|", color=colour, ms=14, mew=2)
    for mask, marker, label in (
        (s21["coefficient_valid"] & ~s21["power_wave_valid"], "o", "Coefficient only"),
        (s21["coefficient_valid"] & s21["power_wave_valid"], "s", "Valid power wave"),
    ):
        frequency = s21["frequency"][mask] * 1e-9
        axis.plot(
            frequency, np.zeros_like(frequency), marker, color="#1f6f9e",
            fillstyle="none" if marker == "o" else "full", label=label,
        )
    axis.legend(loc="upper right", ncols=2, fontsize="small")
    axis.set_title(f"Port 1 across the band ({initial.size} initial anchors, {added.size} added solves)")
    axis.set_xlabel("Frequency (GHz)")


def main():
    s11 = series(1)
    s21 = series(2)
    frequency_ghz = s21["frequency"] * 1e-9
    theory = analytical_s21(s21["frequency"])
    with np.errstate(divide="ignore"):
        s11_db = 20 * np.log10(np.abs(s11["value"]))
        s21_db = 20 * np.log10(np.abs(s21["value"]))
        theory_db = 20 * np.log10(np.abs(theory))

    figure, (magnitude_axis, phase_axis, anchor_axis) = plt.subplots(
        3, 1, figsize=(9, 9), height_ratios=[3, 2.4, 1.6], constrained_layout=True
    )
    for axis in (magnitude_axis, phase_axis):
        axis.set_xlim(frequency_ghz[0], frequency_ghz[-1])
    plot_anchors(anchor_axis, s21)
    for axis in (magnitude_axis, phase_axis, anchor_axis):
        axis.axvspan(axis.get_xlim()[0], CUTOFF * 1e-9, color="0.9")
        axis.axvline(CUTOFF * 1e-9, color="0.3", linestyle="--")
        axis.grid(True, alpha=0.3)
    for label, values, valid in (
        ("S11", s11_db, s11["coefficient_valid"]),
        ("S21", s21_db, s21["coefficient_valid"]),
    ):
        magnitude_axis.plot(frequency_ghz, np.where(valid, values, np.nan), label=label)
    magnitude_axis.plot(frequency_ghz, theory_db, "k:", label="Analytical TE10 S21")
    magnitude_axis.set_ylabel("Magnitude (dB)")
    magnitude_axis.legend(ncols=3)
    magnitude_axis.set_title("Reflection and transmission between matched ports 12 mm apart")

    valid = s21["coefficient_valid"]
    phase_axis.plot(
        frequency_ghz[valid],
        np.rad2deg(np.unwrap(np.angle(s21["value"][valid]))),
        label="gprMax S21",
    )
    phase_axis.plot(
        frequency_ghz,
        np.rad2deg(np.unwrap(np.angle(theory))),
        "k:", label="Analytical TE10",
    )
    phase_axis.set_xlabel("Frequency (GHz)")
    phase_axis.set_ylabel("Unwrapped phase (degrees)")
    phase_axis.legend()
    figure.savefig(OUTPUT, dpi=180)
    plt.close(figure)
    print(f"Wrote {OUTPUT}")
    print(f"{np.count_nonzero(s21['frequency'] < CUTOFF)} bins below the analytical TE10 cutoff")
    print(f"{np.count_nonzero(valid)} valid S21 coefficients")
    print(f"{np.count_nonzero(valid & s21['power_wave_valid'])} valid S21 power waves")


if __name__ == "__main__":
    main()

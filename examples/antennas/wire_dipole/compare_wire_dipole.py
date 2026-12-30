"""Export native wire-dipole samples and plot the saved FDTD and DGTD results."""

import argparse
import csv
import json
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
STYLES = {
    "yee": ("FDTD, 1 mm", "#193e59", "-"),
    "baseline": ("DGTD, baseline", "#007973", ":"),
    "graded": ("DGTD, graded", "#bf5014", "--"),
}


def conductor_area(mesh):
    """Average cross section of the faceted PEC arms, including all four images."""
    # Vacuum fills the domain except for the two arms of total length 149 mm.
    xyz = mesh["vertices"][...] * 1e3
    cells = xyz[mesh["tet"][...]]
    volumes = np.abs(np.linalg.det(cells[:, 1:] - cells[:, :1])) / 6
    return float(4 * (np.prod(np.ptp(xyz, axis=0)) - volumes.sum()) / 149)


def port_samples(filename, case):
    """Read voltage-wave quantities, restoring full-antenna impedance for a quadrant."""
    line = case == "tl"
    with h5py.File(filename) as output:
        port = output["tls/tl1" if line else "ports/feed"]
        dt = float(output.attrs["dt"])
        count = int(output.attrs["Iterations"])
        duration = (count - 1) * dt
        target = {"fs": 60e-9, "pattern": 40e-9, "tl": 10e-9}[case]
        if abs(duration - target) > dt or port.attrs["Window"] != "rectangular":
            raise ValueError(f"Unexpected time window in {filename}")
        images = 1
        info = {"samples": count, "dt_s": dt, "end_s": duration}
        if "dgtd" in output:
            mesh = output["dgtd"].attrs
            if tuple(mesh["symmetry_plane_types"]) != (b"pmc", b"pmc"):
                raise ValueError(f"Expected a quarter-domain wire in {filename}")
            images = 4
            info.update(
                tetrahedra=int(mesh["tetrahedra"]),
                field_order=int(mesh["order"]),
                geometry_order=int(mesh["geometry_order"]),
                gmsh_version=str(mesh["gmsh_version"]),
                mesh_sha256=str(mesh["mesh_sha256"]),
                mean_wire_area_mm2=conductor_area(output["dgtd"]),
                time_integrator=str(mesh["time_integrator"]),
                integration_dt_s=float(mesh["integration_dt"]),
            )
        reference = float(port.attrs["ReferenceImpedance"]) / images
        if reference != (73 if line else 50) or port.attrs["Polarisation"] != "z":
            raise ValueError(f"Unexpected feed in {filename}")
        drive = port["Vinc" if line else "Vgenerator"][...]
        peak = int(drive.argmax())
        response = float(port["Vtotal"][peak])
        if not np.isclose(drive.max(), 1, atol=1e-3) or response <= 0:
            raise ValueError(f"Expected a positive 1 V pulse in {filename}")
        offset = float(port.attrs.get("TimeSampleOffset", 0))
        info.update(
            reference_ohm=reference,
            drive_peak_v=float(drive.max()),
            drive_peak_s=peak * dt + offset,
            gap_voltage_at_peak_v=response,
            tail_db=float(port.attrs["TailRelativeLevelDB"]),
        )
        freq = port["frequency"][...].astype(float)
        valid = port["valid_S11"][...].astype(bool) & port["valid_Zin"][...].astype(bool)
        # Select each run's native FFT bins nearest the two ends of the plotting band.
        start, end = [int(np.argmin(abs(freq - f))) for f in (0.5e9, 1.5e9)]
        band = slice(start, end + 1)
        if not valid[band].all():
            raise ValueError(f"Invalid S11 or impedance in the comparison band in {filename}")
        s = port["S11"][band].astype(complex)
        z = port["Zin"][band].astype(complex) / images
        freq = freq[band]
        if not np.allclose(s, (z - reference) / (z + reference), atol=2e-6):
            raise ValueError(f"Voltage-wave S11 and Zin disagree in {filename}")
        point = int(np.argmin(abs(freq - (1e9 if line else 950e6))))
        info.update(
            bin_hz=float(freq[point]),
            s11_db=float(20 * np.log10(abs(s[point]))),
            resistance_ohm=float(z[point].real),
            reactance_ohm=float(z[point].imag),
        )
        if case == "fs":
            crossings = np.flatnonzero((z.imag[:-1] < 0) & (z.imag[1:] >= 0))
            if len(crossings):
                pair = slice(crossings[0], crossings[0] + 2)
                info["interpolated_resonance_hz"] = float(np.interp(0, z.imag[pair], freq[pair]))
        return info, np.column_stack((freq, s.real, s.imag, z.real, z.imag))


def pattern_samples(filename):
    """Retain the whole 5 degree grid for validation and plotting."""
    with h5py.File(filename) as output:
        transform = output["ntff/dipole_surface/frequency/dipole_pattern"]
        if transform.attrs["window"] != "rectangular" or tuple(transform["frequencies"]) != (950e6,):
            raise ValueError(f"Expected the 950 MHz rectangular transform in {filename}")
        if "dgtd" in output and transform.attrs["symmetry_image_count"] != 4:
            raise ValueError(f"Incomplete Huygens surface in {filename}")
        sphere = transform["far_field/full_sphere"]
        power = sphere["port_power"]
        if not (power["gain_valid"][0] and power["realized_gain_valid"][0]):
            raise ValueError(f"Invalid gain normalization in {filename}")
        pattern = {key: sphere[key][...] for key in ("theta", "phi")}
        for key in ("directivity_dbi", "gain_dbi", "realized_gain_dbi"):
            pattern[key] = sphere["fields"][key][0]
        for key in ("radiation_efficiency", "total_efficiency"):
            pattern[key] = float(sphere["fields"][key][0])
        mismatch = float(power["accepted_power"][0]) / float(power["incident_power"][0])
    theta, phi = np.meshgrid(np.arange(0, 181, 5), np.arange(0, 360, 5), indexing="ij")
    if not (
        np.array_equal(theta.ravel(), pattern["theta"])
        and np.array_equal(phi.ravel(), pattern["phi"])
    ):
        raise ValueError(f"Expected a full 5 degree sphere in {filename}")
    info = {
        "peak_directivity_dbi": float(np.max(pattern["directivity_dbi"])),
        "peak_gain_dbi": float(np.max(pattern["gain_dbi"])),
        "peak_realized_gain_dbi": float(np.max(pattern["realized_gain_dbi"])),
        "radiation_efficiency": pattern["radiation_efficiency"],
        "mismatch_efficiency": mismatch,
        "total_efficiency": pattern["total_efficiency"],
    }
    fields = ("theta", "phi", "directivity_dbi", "gain_dbi", "realized_gain_dbi")
    return info, np.column_stack([pattern[name] for name in fields])


def export(directory, results):
    """Validate all runs before replacing the published measurements."""
    summary, rows = {}, {}
    for case in ("fs", "tl", "pattern"):
        summary[case], rows[case] = {}, []
        for mesh in STYLES:
            filename = directory / f"{mesh}_{case}.h5"
            info, samples = port_samples(filename, case)
            if case == "pattern":
                pattern, samples = pattern_samples(filename)
                info.update(pattern)
            summary[case][mesh] = info
            for row in samples:
                rows[case].append((mesh, *(f"{value:.10g}" for value in row)))
    metadata = json.dumps(summary, indent=2, allow_nan=False)
    results.mkdir(parents=True, exist_ok=True)
    for case, samples in rows.items():
        with (results / f"{case}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            names = ("frequency_hz", "s11_real", "s11_imag", "resistance_ohm", "reactance_ohm")
            if case == "pattern":
                names = ("theta_deg", "phi_deg", "directivity_dbi", "gain_dbi", "realized_gain_dbi")
            writer.writerow(("mesh", *names))
            writer.writerows(samples)
    (results / "summary.json").write_text(metadata + "\n")


def plot(results, figure):
    data = {
        case: np.genfromtxt(
            results / f"{case}.csv", delimiter=",", names=True, dtype=None, encoding="utf-8"
        )
        for case in ("fs", "tl", "pattern")
    }
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    reflection, impedance, line, pattern = axes.ravel()
    for mesh, (label, colour, style) in STYLES.items():
        kwargs = dict(color=colour, linestyle=style, lw=2, label=label)
        for case, axis in (("fs", reflection), ("tl", line)):
            p = data[case][data[case]["mesh"] == mesh]
            frequency = p["frequency_hz"] / 1e9
            level = 20 * np.log10(np.hypot(p["s11_real"], p["s11_imag"]))
            axis.plot(frequency, level, marker="o" if case == "tl" else None, ms=3.5, **kwargs)
            if case == "fs":
                zoom = (frequency > 0.79) & (frequency < 1.11)
                impedance.plot(frequency[zoom], p["resistance_ohm"][zoom], **kwargs)
        cut = data["pattern"]
        cut = cut[(cut["mesh"] == mesh) & (cut["phi_deg"] == 0)]
        pattern.plot(cut["theta_deg"], cut["realized_gain_dbi"], **kwargs)
    for axis, title, ylabel in (
        (reflection, "50 Ω voltage source", "Reflection |S₁₁| (dB)"),
        (impedance, "50 Ω voltage source near resonance", "Input resistance (Ω)"),
        (line, "73 Ω transmission line", "Reflection |S₁₁| (dB)"),
        (pattern, "950 MHz elevation cut, φ = 0°", "Realized gain (dBi)"),
    ):
        axis.set_title(title, loc="left", fontweight="bold", fontsize=11)
        axis.set_ylabel(ylabel)
        axis.grid(color="#e0e7ec", lw=0.8)
        axis.spines[["right", "top"]].set_visible(False)
        if axis is not pattern:
            axis.set(xlim=(0.5, 1.5), xlabel="Frequency (GHz)")
    impedance.set(xlim=(0.8, 1.1))
    pattern.set(
        xlim=(0, 180), xticks=np.arange(0, 181, 30), ylim=(-30, 3), xlabel="Angle from +z (°)"
    )
    fig.legend(*reflection.get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=1.7, w_pad=1.8)
    figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure, dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, help="Refresh CSV and JSON from the HDF5 runs.")
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument(
        "--figure", type=Path,
        default=HERE.parents[2] / "images_shared" / "antenna_wire_dipole_comparison.png",
    )
    args = parser.parse_args()
    if args.input_dir:
        export(args.input_dir, args.results)
    plot(args.results, args.figure)

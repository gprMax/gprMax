"""Export raw antenna data and compare two 2.45 GHz patch simulations."""

import argparse
import csv
import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import h5py
import numpy as np
from scipy.constants import mu_0

from examples.dgtd._shared.coax_impedance import dg_impedance, renormalize, vacuum_coax_impedance
from examples.dgtd.patch_2450.run import FREQUENCIES, GEOMETRY, PATTERNS, SWEEP

UNIFORM = np.isin(FREQUENCIES, SWEEP)


def write_csv(path, **columns):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(zip(*columns.values(), strict=True))


def spectrum(port, output):
    """Validate the vacuum TEM mode and preserve both validity flags."""
    np.testing.assert_array_equal(port["frequency"][:], FREQUENCIES)
    z = dg_impedance(port)
    expected = vacuum_coax_impedance(GEOMETRY["pin_radius"], GEOMETRY["bore_radius"])
    native = port["S"][0]
    cv, pv = (port[name][0].astype(bool) for name in ("coefficient_valid_S", "power_wave_valid_S"))
    valid = cv & pv & np.isfinite(native)
    s = np.full_like(native, np.nan)
    s[valid] = renormalize(native[valid], z[valid], 50.0)
    write_csv(
        output, frequency_Hz=FREQUENCIES, uniform=UNIFORM, coefficient_valid=cv, power_valid=pv,
        impedance_ohm=z, S11_real=native.real, S11_imag=native.imag,
        S11_50ohm_real=s.real, S11_50ohm_imag=s.imag,
    )
    tracking = port["mode_tracking"]
    info = dict(
        TEM_impedance_ohm=float(expected),
        max_relative_impedance_error=float(np.max(abs(z / expected - 1))),
        native_solves=int(tracking.attrs["NativeSolveCount"]),
        verification_solves=int(tracking.attrs["VerificationSolveCount"]),
        adaptive_anchors=tracking["adaptive_frequencies"].size,
        valid_bins=int(valid.sum()),
        excluded_Hz=FREQUENCIES[~valid].tolist(),
    )
    return s[UNIFORM], native[np.searchsorted(FREQUENCIES, PATTERNS)], info


def patterns(transform, reflection, output):
    """Check power balance at the native port reference before exporting cuts."""
    np.testing.assert_array_equal(transform["frequencies"][:], PATTERNS)
    if transform.attrs["trace"] != "upwind" or transform.attrs["window"] != "rectangular":
        raise ValueError("This benchmark requires rectangular DFTs of the upwind trace")
    cuts = transform["far_field/cuts"]
    theta, phi = cuts["theta"][:], cuts["phi"][:]
    fields, power = cuts["fields"], cuts["port_power"]
    et, ep = fields["Etheta"][:], fields["Ephi"][:]
    magnitude = np.hypot(abs(et), abs(ep))
    peak = magnitude.max(axis=1)
    if not np.isfinite(magnitude).all() or not (peak > 0).all():
        raise ValueError("Missing or nonfinite far field")
    normalized = magnitude / peak[:, None]
    write_csv(
        output.with_name(output.name + "_patterns.csv"),
        frequency_Hz=np.repeat(PATTERNS, len(theta)), theta_deg=np.tile(theta, len(PATTERNS)),
        phi_deg=np.tile(phi, len(PATTERNS)), Etheta_real=et.real.ravel(), Etheta_imag=et.imag.ravel(),
        Ephi_real=ep.real.ravel(), Ephi_imag=ep.imag.ravel(), normalized_E=normalized.ravel(),
        gain=fields["gain"][:].ravel(), realized_gain=fields["realized_gain"][:].ravel(),
    )
    acc, inc = power["accepted_power"][:], power["incident_power"][:]
    valid = power["gain_valid"][:] & power["realized_gain_valid"][:]
    np.testing.assert_allclose(acc[valid] / inc[valid], 1 - abs(reflection[valid]) ** 2, atol=1e-12)
    write_csv(
        output.with_name(output.name + "_power.csv"),
        frequency_Hz=PATTERNS, incident=inc, accepted=acc, radiated=cuts["radiated_power"][:],
        gain_valid=power["gain_valid"][:], realized_gain_valid=power["realized_gain_valid"][:],
        radiation_efficiency=fields["radiation_efficiency"][:], total_efficiency=fields["total_efficiency"][:],
    )
    return normalized, np.array([theta, phi]), np.array(PATTERNS)[~valid].tolist()


def convergence(group):
    """Check the last three completed intervals, excluding any that overlap the drive."""
    attrs = group.attrs
    t, energy, change, streak = (
        group[k][:] for k in ("time_s", "relative_energy", "relative_dft_change", "consecutive_passes")
    )
    passed = (
        attrs["reason"] == "converged" and len(t) >= 4 and t[-4] >= attrs["eligible_after_s"]
        and streak[-1] >= 3 and np.all(energy[-3:] <= 1e-4) and np.all(change[-3:] <= 1e-3)
    )
    return dict(
        stop_reason=attrs["reason"], time_converged=bool(passed),
        completed_samples=int(attrs["completed_samples"]), cap_samples=int(attrs["requested_samples"]),
        relative_energy=float(energy[-1]) if len(t) else None,
        relative_dft_change=float(change[-1]) if len(t) and np.isfinite(change[-1]) else None,
        consecutive_passes=int(streak[-1]) if len(t) else 0,
    )


def volume(group, count):
    np.testing.assert_array_equal(group["frequency"][:], [PATTERNS[1]])
    if group.attrs["SampleCount"] != count:
        raise ValueError("Time and volume sample counts disagree")
    valid = group["valid"][:]
    if not valid.any():
        raise ValueError("No valid volume samples")
    for name in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
        values = group[name][0]
        if not np.isfinite(values[valid]).all() or not np.isnan(values[~valid]).all():
            raise ValueError(f"Invalid volume mask or field values in {name}")
    return dict(points=valid.size, valid=int(valid.sum()), backend=group.attrs["CollectionBackend"])


def check_copper(dg, tracking):
    """Compare the stored state-space fit with the bulk-conductor surface impedance."""
    model = json.loads(dg["impedance_models"][()])["copper"]
    lo, hi = model["fit_fmin_hz"], model["fit_fmax_hz"]
    if not lo <= tracking[0] < tracking[-1] <= hi:
        raise ValueError("The copper fit does not cover the excitation support")
    f = np.geomspace(lo, hi, 1001)
    a = np.asarray(model["A"])
    if not (np.linalg.eigvals(a).real < 0).all():
        raise ValueError("The copper fit has unstable poles")
    lhs = 2j * np.pi * f[:, None, None] * np.eye(len(a)) - a
    response = model["D"] + np.linalg.solve(lhs, np.asarray(model["B"])) @ model["C"]
    expected = (1 + 1j) * np.sqrt(np.pi * f * mu_0 / GEOMETRY["copper_S_per_m"])
    error = np.max(abs(response / expected - 1))
    if not (response.real >= 0).all() or not error <= model["fit_tolerance"]:
        raise ValueError("Invalid copper surface impedance")
    return dict(poles=len(a), fit_band_Hz=[lo, hi], max_relative_error=float(error))


def gpu_samples(path, pid):
    """Read optional nvidia-smi samples, retaining only the process for this solve."""
    if not path.exists():
        return None
    with path.open() as stream:
        rows = [row for row in csv.reader(stream, skipinitialspace=True) if len(row) == 4 and row[1] == str(pid)]
    if rows:
        return dict(device=rows[0][2], samples=len(rows), max_sampled_MiB=max(int(r[3]) for r in rows))
    return None


def read_run(path, prefix):
    metadata = json.loads(path.with_suffix(".json").read_text())
    if metadata["geometry"] != GEOMETRY:
        raise ValueError(f"Unrecognized patch geometry in {path}")
    with h5py.File(path) as h:
        dg = h["dgtd"]
        trace = h["ntff/box/frequency/ff"]
        stop = convergence(dg["convergence"])
        samples = stop["completed_samples"]
        if samples != h.attrs["Iterations"] or samples != trace.attrs["sample_count"]:
            raise ValueError("Time and radiation sample counts disagree")
        port = h["eigenmode_ports/port1"]
        s, native, feed = spectrum(port, prefix.with_name(prefix.name + "_s11.csv"))
        tracking = port["tracking_frequency"][:]
        feed["tracking_range_Hz"] = [float(tracking[0]), float(tracking[-1])]
        if metadata["case"] == "copper":
            metadata["copper_fit"] = check_copper(dg, tracking)
        if metadata["gpu"] is not None:
            metadata["gpu_memory"] = gpu_samples(path.parent / "cuda-memory.csv", metadata["pid"])
        cuts, angles, excluded = patterns(trace, native, prefix)
        passes = []
        if "mesh_refinement" in dg:
            for name, group in dg["mesh_refinement"].items():
                if name.startswith("pass_"):
                    passes.append(dict(accepted=bool(group.attrs["accepted"]), reason=group.attrs["reason"]))
        metadata.update(
            hdf5=str(path), feed=feed, volume=volume(h["volume_dft/volume1"], samples),
            stop=stop, completed_ns=float((samples - 1) * h.attrs["dt"] * 1e9),
            excluded_power_Hz=excluded, ntff_accumulator_bytes=int(trace.attrs["accumulator_bytes"]),
            backend=dg.attrs["backend"], precision=str(dg["final_fields"].dtype),
            order=int(dg.attrs["order"]), geometry_order=int(dg.attrs["geometry_order"]),
            gmsh_version=dg.attrs["gmsh_version"], mesh_hash=dg.attrs["mesh_sha256"],
            tetrahedra=int(dg.attrs["tetrahedra"]), refinement=passes,
            time_loop_seconds=float(dg.attrs["time_loop_seconds"]),
        )
    return metadata, s, cuts, angles


def compare_s11(a, b):
    """Use only common valid samples on the uniform sweep for both minima."""
    valid = np.isfinite(a) & np.isfinite(b)
    if not valid.any():
        raise ValueError("No common valid S11 samples")
    f = SWEEP[valid]
    delta = abs(b[valid] - a[valid])
    first, second = (f[np.argmin(abs(s[valid]))] for s in (a, b))
    return dict(
        common_bins=len(f), excluded_Hz=SWEEP[~valid].tolist(),
        max_complex_change=float(delta.max()), max_change_Hz=float(f[np.argmax(delta)]),
        first_minimum_Hz=float(first), second_minimum_Hz=float(second),
        minimum_shift_Hz=float(second - first), sweep_step_Hz=float(SWEEP[1] - SWEEP[0]),
    )


def plot_cuts(output, summary, s, patterns, angles):
    """Overlay the unsmoothed samples, keeping any invalid gaps in the sweep."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))
    sweep, *cuts = axes.ravel()
    for run, signal, pattern, colour in zip(("first", "second"), s, patterns, ("#135774", "#bb491b")):
        m = summary[run]
        label = f"{m['case'].upper()}, {m['tetrahedra']:,} tetrahedra, {m['completed_ns']:.2f} ns"
        sweep.plot(SWEEP / 1e9, abs(signal), ".-", color=colour, label=label)
        for cut, values in zip(cuts, pattern):
            for plane, style in ((0, "-"), (90, "--")):
                mask = angles[1] == plane
                cut.plot(angles[0, mask], values[mask], style, color=colour)
    sweep.set(title="Reflection at 50 Ω", xlabel="Frequency (GHz)", ylabel="|S₁₁|")
    fig.legend(loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.96), fontsize=9)
    for cut, frequency in zip(cuts, PATTERNS):
        cut.set(title=f"{frequency / 1e9:g} GHz", xlabel="θ (degrees)", ylabel="Normalized |E|")
        cut.set_xticks(np.arange(0, 181, 30))
    for axis in axes.ravel():
        axis.grid(alpha=0.2)
    title = "Solid lines show φ = 0°, dashed lines show φ = 90°"
    if summary["exploratory"] or not summary["both_time_converged"]:
        title = "Exploratory comparison. " + title
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(output / "comparison.png", dpi=150)
    plt.close(fig)


def compare(first, second, output, *, plot=False):
    output.mkdir(parents=True, exist_ok=True)
    a, s1, e1, angles1 = read_run(first, output / "first")
    b, s2, e2, angles2 = read_run(second, output / "second")
    np.testing.assert_array_equal(angles1, angles2)
    if (a["order"], a["geometry_order"]) != (b["order"], b["geometry_order"]):
        raise ValueError("Compare simulations of equal field and geometry order")
    if a["case"] != b["case"]:
        kind = "materials"
    elif a["requested_passes"] != b["requested_passes"]:
        kind = "mesh"
        if a["mesh_hash"] == b["mesh_hash"] or not b["refinement"] or not b["refinement"][-1]["accepted"]:
            raise ValueError("A mesh comparison requires an accepted, distinct refined mesh")
    else:
        kind = "time"
        if a["mesh_hash"] != b["mesh_hash"] or b["completed_ns"] <= a["completed_ns"]:
            raise ValueError("A time comparison requires a longer repeat on the same mesh")
    summary = dict(
        first=a, second=b, comparison=kind,
        exploratory=not (a["verify_feed"] and b["verify_feed"]),
        both_time_converged=all(m["stop"]["time_converged"] for m in (a, b)),
        s11_50ohm=compare_s11(s1, s2), pattern_frequency_Hz=PATTERNS,
        max_normalized_pattern_change=abs(e2 - e1).max(axis=1).tolist(),
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    if plot:
        plot_cuts(output, summary, (s1, s2), (e1, e2), angles1)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--plot", action="store_true", help="Plot the raw sweep and antenna cuts")
    args = parser.parse_args()
    result = compare(args.first, args.second, args.output, plot=args.plot)
    print(args.output / "summary.json")
    if result["exploratory"]:
        print("Exploratory comparison. The full aperture checks were omitted.")
    if not result["both_time_converged"]:
        print("Diagnostic comparison only. At least one transient failed the stopping criteria.")

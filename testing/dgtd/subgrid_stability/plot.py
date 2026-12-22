"""Plot nonoverlapping field energy and its time-discrete invariant in the closed cavity."""

import argparse
import json
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FOLDER = Path(__file__).resolve().parent
RESULTS = FOLDER / "results"
CASES = {
    "yee": ("yee.json", "Yee reference, vacuum", "#555555", ":"),
    "vacuum": ("vacuum/dgtd_subgrid_p2.json", "DGTD subgrid, vacuum", "#006c75", "-"),
    "loaded": ("loaded/dgtd_subgrid_p2.json", "DGTD subgrid, dielectric", "#34579c", "--"),
}
SUBGRID = dict(
    order=2,
    interface_flux="alternating",
    interface_time="symmetric",
    interior_flux="centered",
    yee_trace="whitney",
    time_integrator="verlet",
    yee_exchange="dgtd_subgrid",
    magnetic_space="nodal",
)


def check_case(case, report, path, integrator="lts-verlet"):
    """Reject mismatched source pulses, solver settings and incomplete trajectories."""
    loaded = case == "loaded"
    sphere = case == "sphere"
    courant = report.get("host_courant")
    if courant not in (0.5, 1.0):
        raise ValueError(f"Unexpected host Courant factor in {path}")
    expected = dict(
        method="yee" if case == "yee" else "dgtd_subgrid",
        host_spacing_m=0.003,
        host_cells=[20] * 3,
        dielectric_inclusion=loaded,
        pec_inclusion=False,
        precision="double",
        source_frequency_hz=4e9 if loaded or sphere else 8e9,
        source_stop_s=8e-10 if loaded or sphere else 4e-10,
    )
    if case != "yee":
        interface = dict(SUBGRID, time_integrator=integrator)
        if sphere:
            expected.update(
                pec_sphere=True, sphere_radius_m=0.006, box_cells=8, source_index=[1, 6, 7]
            )
            interface.update(
                order=report["order"],
                geometry_order=report["geometry_order"],
                curved_tetrahedra=report["curved_tetrahedra"],
            )
        if "interface_matching" in report:
            profile = report["interface_matching"]
            rows = {"none": 1, "compact": 3, "broadband": 4, "broadband-phase": 4}
            if profile not in rows or (profile != "none" and courant != 1):
                raise ValueError(f"Invalid interface matching in {path}")
            interface.update(
                yee_trace="transverse-whitney" if rows[profile] == 4 else "whitney",
                interface_matching=profile,
                interface_matching_requested=report["interface_matching_requested"],
                interface_matching_version=1,
                interface_matching_rows=rows[profile],
                phase_correction="aperture" if profile == "broadband-phase" else "none",
            )
        expected.update(interface)
        # The original two-cell cases activate the filter at full Courant.
        # On the wider box the interface bound depends on the selected masses.
        weight = report.get("exchange_filter_s2", np.nan)
        wide = report.get("box_cells") == 8
        if not np.isfinite(weight) or weight < 0 or (not wide and (weight > 0) != (courant == 1.0)):
            raise ValueError(f"Filter does not match the {case} benchmark configuration in {path}")
    if any(report.get(k) != v for k, v in expected.items()):
        raise ValueError(f"{path} does not match the {case} benchmark configuration")
    if (
        report["outcome"] != "completed"
        or report["last_sample_step"] != report["host_steps_requested"]
    ):
        raise ValueError(f"Incomplete cavity run in {path}")
    if case != "yee":
        with h5py.File(path.with_suffix(".h5")) as h:
            dg = h["dgtd"]
            attrs = dg.attrs
            required = dict(
                interface,
                exchange_filter_s2=weight,
                coupling="dgtd_subgrid",
                mesh_sha256=report["mesh_hash"],
                backend=report["backend"],
            )
            if any(attrs.get(k) != v for k, v in required.items()):
                raise ValueError(f"Conflicting DGTD metadata in {path} and HDF5")
            if wide:
                bound = attrs["interface_bound_s2_inv"]
                if not np.isfinite(bound) or (bound * h.attrs["dt"]**2 > np.pi**2) != (weight > 0):
                    raise ValueError(f"Inconsistent interface filter in {path}")
            if integrator == "lts-verlet":
                stride = dg["element_time_stride"][:]
                slow = np.count_nonzero(stride > 1)
                levels = report.get("lts_levels", 0)
                counts = {
                    str(int(s)): int(n) for s, n in zip(*np.unique(stride, return_counts=True))
                }
                if (
                    stride.shape != (report["tetrahedra"],)
                    or levels != attrs.get("lts_levels")
                    or counts != report.get("stride_counts")
                    or levels not in range(1, 5)
                    or not np.isin(stride, (1, 2, 4, 8)[:levels]).all()
                    or slow != report["slow_tetrahedra"]
                    or slow != attrs["slow_tetrahedra"]
                    or report["dg_steps_per_host"] % (2 * int(stride.max()))
                ):
                    raise ValueError(f"Conflicting local time steps in {path} and HDF5")
            np.testing.assert_allclose(h.attrs["dt"], report["host_dt_s"], rtol=1e-12, atol=0)
            np.testing.assert_allclose(
                attrs["dt"] * report["dg_steps_per_host"], report["host_dt_s"], rtol=1e-12, atol=0
            )


def read_trace(path, report):
    trace = pd.read_csv(path.with_suffix(".csv"), converters={"modified_energy_J": float})
    last, interval = report["last_sample_step"], report["sample_interval"]
    steps = np.unique(np.r_[1, np.arange(interval, last + 1, interval), last])
    if not np.array_equal(trace.step, steps) or not np.isfinite(trace.to_numpy()).all():
        raise ValueError(f"Incomplete stability record in {path}")
    np.testing.assert_allclose(trace.time_s, trace.step * report["host_dt_s"], rtol=1e-12, atol=0)
    if report["method"] == "yee" and (trace.dg_field_energy_J != 0).any():
        raise ValueError(f"Unexpected DG energy in the Yee reference {path}")
    if trace.time_s.iat[-1] <= 6e-9 or not trace.time_s.between(2e-9, 6e-9).any():
        raise ValueError(f"The record in {path} is too short for the post-pulse comparison")
    return trace


def energy_summary(case, trace, report, path):
    early = trace.time_s.between(2e-9, 6e-9)
    late = trace.time_s >= trace.time_s.iat[-1] - 4e-9
    energy = trace.exclusive_leapfrog_energy_J
    invariant = trace.modified_energy_J
    if min(energy[early].median(), invariant[early].median()) <= 0:
        raise ValueError(f"No measurable post-pulse energy in {path}")
    deviation = abs(invariant[trace.time_s >= 2e-9] / invariant[early].median() - 1)
    return dict(
        case=case,
        **report,
        last_time_ns=1e9 * trace.time_s.iat[-1],
        late_to_early_energy=energy[late].median() / energy[early].median(),
        max_invariant_deviation=deviation.max(),
    )


def collect_matching(runs):
    """Validate the common wide vacuum box, including the active phase blocks."""
    manifest = json.loads((runs / "manifest.json").read_text())
    profiles = ("none", "compact", "broadband", "broadband-phase", "auto")
    if manifest["status"] != "complete" or set(manifest["completed"]) != set(profiles):
        raise ValueError("Incomplete cavity matching sweep")
    frames, summaries = [], []
    for profile in profiles:
        path = runs / profile / "dgtd_subgrid_p2.json"
        report = json.loads(path.read_text())
        resolved = "broadband" if profile == "auto" else profile
        expected = dict(
            box_cells=8, source_index=[1, 6, 7], host_courant=1.0, tetrahedra=384,
            mesh_hash=manifest["mesh"], host_dt_s=manifest["host_dt_s"],
            host_steps_requested=manifest["steps"], sample_interval=manifest["interval"],
            interface_matching_requested=profile, interface_matching=resolved,
            backend="OpenMP" if manifest["gpu"] is None else "CUDA",
        )
        if any(report.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Inconsistent wide cavity configuration in {path}")
        check_case("vacuum", report, path, "verlet")
        if profile == "broadband-phase":
            with h5py.File(path.with_suffix(".h5")) as h:
                for component in ("E", "H"):
                    blocks = h[f"dgtd/yee_storage/{component}_additions"][:]
                    if not np.all(np.linalg.norm(blocks, axis=(1, 2)) > 0):
                        raise ValueError(f"Inactive phase correction for {component}")
        trace = read_trace(path, report)
        if profile == "broadband":
            reference = trace.copy()
        if profile == "auto":
            np.testing.assert_allclose(trace.iloc[:, 1:], reference.iloc[:, 1:], rtol=1e-11, atol=0)
        summaries.append(energy_summary(profile, trace, report, path))
        trace.insert(0, "case", profile)
        frames.append(trace)
    return pd.concat(frames, ignore_index=True), pd.DataFrame(summaries)


def collect(runs, integrator="lts-verlet"):
    frames, summaries = [], []
    clock = None
    for case, (filename, *_) in CASES.items():
        path = runs / filename
        report = json.loads(path.read_text())
        check_case(case, report, path, integrator)
        settings = tuple(
            report[k]
            for k in ("host_courant", "host_dt_s", "host_steps_requested", "sample_interval")
        )
        if clock is not None and settings != clock:
            raise ValueError(f"Unmatched clocks or sampling intervals in {path}")
        clock = settings
        trace = read_trace(path, report)
        summaries.append(energy_summary(case, trace, report, path))
        trace.insert(0, "case", case)
        frames.append(trace)
    return pd.concat(frames, ignore_index=True), pd.DataFrame(summaries)


def whitney_summary(study):
    """Select one set of Yee, vacuum and loaded records from the Whitney controls."""
    table = pd.read_csv(RESULTS / "whitney_summary.csv", float_precision="round_trip")
    rows = table[table.study == study]
    if len(rows) != len(CASES) or set(rows.case) != set(CASES):
        raise ValueError(f"Missing or duplicate cavity records for {study}")
    return rows.reset_index(drop=True)


def archived(integrator):
    """The Yee and vacuum traces are identical in the two half-Courant runs."""
    data = pd.read_csv(RESULTS / "stability.csv.gz", float_precision="round_trip")
    if integrator == "lts-verlet":
        loaded = pd.read_csv(RESULTS / "stability_lts_loaded.csv.gz", float_precision="round_trip")
        data = pd.concat([data[data.case != "loaded"], loaded], ignore_index=True)
    study = {"verlet": "half_verlet", "lts-verlet": "half_lts"}[integrator]
    return data, whitney_summary(study)


def plot(data, summary, output, filename="stability.png"):
    """Show the energy of the combined physical domain after the pulse."""
    fig, ax = plt.subplots(figsize=(9, 4.3), layout="constrained")
    steps = int(summary.host_steps_requested.iat[0])
    data = data[data.time_s >= 2e-9]
    for item in summary.itertuples():
        _, label, color, style = CASES[item.case]
        if item.case == "vacuum" and getattr(item, "graded", False):
            label = "DGTD subgrid, graded vacuum"
        trace = data[data.case == item.case]
        time = trace.time_s * 1e6
        energy = trace.exclusive_leapfrog_energy_J * 1e9
        if item.case == "yee":
            # The two vacuum traces coincide at this scale. Mark the reference
            # at intervals so the full DGTD curve remains visible underneath.
            ax.plot(
                time,
                energy,
                "o",
                markevery=(len(time) // 30, max(1, len(time) // 15)),
                markersize=5,
                markerfacecolor="none",
                color=color,
                label=label,
                zorder=3,
            )
        else:
            ax.plot(time, energy, linestyle=style, linewidth=1.8, color=color, label=label)
        if item.case != "yee":
            ax.annotate(
                f"{energy.iloc[-1]:.3f} nJ",
                (time.iloc[-1], energy.iloc[-1]),
                xytext=(0, 7),
                textcoords="offset points",
                ha="right",
                color=color,
            )
    method = " · LTS-Verlet" if "lts-verlet" in summary.time_integrator.values else ""
    title = "Field energy after the pulse in a closed PEC cavity"
    if summary.host_courant.iat[0] == 1.0:
        title = "PEC cavity field energy at full Courant"
    ax.set(
        title=f"{title}{method} · {steps:,} host steps",
        xlabel="Time (µs)",
        ylabel="Field energy (nJ)",
        xlim=(0, None),
        ylim=(0, 1.16e9 * data.exclusive_leapfrog_energy_J.max()),
    )
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.savefig(output / filename, dpi=170)
    plt.close(fig)


def plot_matching(data, summary, output):
    """Keep the ordinary energy oscillation and invariant deviation on separate scales."""
    if not __package__:
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from testing.dgtd.subgrid_interface_matching.plot import STYLES

    fig, axes = plt.subplots(2, len(STYLES), sharex=True, sharey="row", figsize=(11.4, 4.9))
    for j, (name, (label, color, _)) in enumerate(STYLES.items()):
        trace = data[(data.case == name) & (data.time_s >= 2e-9)]
        time = trace.time_s * 1e9
        axes[0, j].set_title(label, loc="left", fontsize=11, weight="bold", color=color)
        for axis, key, scale in zip(
            axes[:, j], ("exclusive_leapfrog_energy_J", "modified_energy_J"), (100, 1e15)
        ):
            values = trace[key]
            delta = scale * (values / values[time <= 6].median() - 1)
            axis.axhline(0, lw=0.75, color="#64748b")
            axis.scatter(time, delta, color=color, alpha=0.55, s=2.4, linewidths=0)
            axis.grid(axis="y", alpha=0.22)
            axis.spines[["top", "right"]].set_visible(False)
            axis.set_xlim(left=0)
        axes[1, j].set_xlabel("Time (ns)")
        peak = summary.loc[summary.case == name, "max_invariant_deviation"].item()
        print(f"{label}: maximum invariant deviation {peak:.3e}")
    axes[0, 0].set_ylabel("Field energy change (%)")
    axes[1, 0].set_ylabel("Invariant change (×10⁻¹⁵)")
    for row in axes:
        limit = max(abs(np.array(row[0].get_ylim())))
        row[0].set_ylim(-limit, limit)
    fig.tight_layout()
    fig.savefig(output / "stability_matching.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        type=Path,
        help="Parent directory containing both DGTD subgrid cases and the Yee reference",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--matching", action="store_true", help="Compare the five wide-box profiles")
    parser.add_argument("--integrator", choices=("verlet", "lts-verlet"))
    args = parser.parse_args()
    if args.integrator is None:
        args.integrator = "verlet" if args.matching else "lts-verlet"
    output = args.output or args.runs or FOLDER / "figures"
    filename = "stability.png"
    if not args.runs and not args.output and not args.matching:
        if args.integrator == "lts-verlet":
            filename = "stability_lts.png"
        else:
            output = Path("figures/subgrid_stability/verlet")
    output.mkdir(parents=True, exist_ok=True)
    if args.matching and args.integrator != "verlet":
        parser.error("The wide matching sweep uses uniform Verlet")
    stem = "stability_matching" if args.matching else "stability"
    if args.runs:
        if args.matching:
            data, summary = collect_matching(args.runs)
        else:
            data, summary = collect(args.runs, args.integrator)
        # Keep all samples at full precision, including the roundoff-scale invariant changes.
        data.to_csv(
            output / f"{stem}.csv.gz",
            index=False,
            lineterminator="\n",
            compression={"method": "gzip", "mtime": 0},
        )
        summary.to_csv(
            output / f"{stem}_summary.csv", index=False,
            float_format="%.17g" if args.matching else "%.16g", lineterminator="\n"
        )
    elif args.matching:
        data = pd.read_csv(RESULTS / f"{stem}.csv.gz", float_precision="round_trip")
        summary = pd.read_csv(RESULTS / f"{stem}_summary.csv", float_precision="round_trip")
    else:
        data, summary = archived(args.integrator)
    if args.matching:
        plot_matching(data, summary, output)
    else:
        plot(data, summary, output, filename)

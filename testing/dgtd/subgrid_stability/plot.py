"""Plot nonoverlapping field energy and its time-discrete invariant in the closed cavity."""

import argparse
import json
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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
    yee_trace="mass_corrected",
    time_integrator="verlet",
    yee_exchange="dgtd_subgrid",
    # Both half-Courant P2 cases have an inactive filter in the JSON and HDF5 records.
    exchange_filter_s2=0.0,
    magnetic_space="nodal",
)


def check_case(case, report, path):
    """Reject mismatched source pulses, solver settings and incomplete trajectories."""
    loaded = case == "loaded"
    expected = dict(
        method="yee" if case == "yee" else "dgtd_subgrid",
        host_courant=0.5,
        host_spacing_m=0.003,
        host_cells=[20] * 3,
        dielectric_inclusion=loaded,
        pec_inclusion=False,
        precision="double",
        source_frequency_hz=4e9 if loaded else 8e9,
        source_stop_s=8e-10 if loaded else 4e-10,
    )
    if case != "yee":
        expected.update(SUBGRID)
    if any(report.get(k) != v for k, v in expected.items()):
        raise ValueError(f"{path} does not match the {case} benchmark configuration")
    if (
        report["outcome"] != "completed"
        or report["last_sample_step"] != report["host_steps_requested"]
    ):
        raise ValueError(f"Incomplete cavity run in {path}")
    if case != "yee":
        with h5py.File(path.with_suffix(".h5")) as h:
            attrs = h["dgtd"].attrs
            required = dict(
                SUBGRID,
                coupling="dgtd_subgrid",
                mesh_sha256=report["mesh_hash"],
                backend=report["backend"],
            )
            if any(attrs.get(k) != v for k, v in required.items()):
                raise ValueError(f"Conflicting DGTD metadata in {path} and HDF5")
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


def collect(runs):
    frames, summaries = [], []
    clock = None
    for case, (filename, *_) in CASES.items():
        path = runs / filename
        report = json.loads(path.read_text())
        check_case(case, report, path)
        settings = tuple(
            report[k] for k in ("host_dt_s", "host_steps_requested", "sample_interval")
        )
        if clock is not None and settings != clock:
            raise ValueError(f"Unmatched clocks or sampling intervals in {path}")
        clock = settings
        trace = read_trace(path, report)
        early = trace.time_s.between(2e-9, 6e-9)
        late = trace.time_s >= trace.time_s.iat[-1] - 4e-9
        energy = trace.exclusive_leapfrog_energy_J
        invariant = trace.modified_energy_J
        if min(energy[early].median(), invariant[early].median()) <= 0:
            raise ValueError(f"No measurable post-pulse energy in {path}")
        deviation = abs(invariant[trace.time_s >= 2e-9] / invariant[early].median() - 1)
        summaries.append(
            dict(
                case=case,
                **report,
                last_time_ns=1e9 * trace.time_s.iat[-1],
                late_to_early_energy=energy[late].median() / energy[early].median(),
                max_invariant_deviation=deviation.max(),
            )
        )
        trace.insert(0, "case", case)
        frames.append(trace)
    return pd.concat(frames, ignore_index=True), pd.DataFrame(summaries)


def plot(data, summary, output):
    """Show the energy of the combined physical domain after the pulse."""
    fig, ax = plt.subplots(figsize=(9, 4.3), layout="constrained")
    steps = int(summary.host_steps_requested.iat[0])
    data = data[data.time_s >= 2e-9]
    for item in summary.itertuples():
        _, label, color, style = CASES[item.case]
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
    ax.set(
        title=f"Field energy after the pulse in a closed PEC cavity · {steps:,} host steps",
        xlabel="Time (µs)",
        ylabel="Field energy (nJ)",
        xlim=(0, None),
        ylim=(0, 1.16e9 * data.exclusive_leapfrog_energy_J.max()),
    )
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.savefig(output / "stability.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        type=Path,
        help="Parent directory containing both DGTD subgrid cases and the Yee reference",
    )
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data_path = args.output / "stability.csv.gz"
    summary_path = args.output / "stability_summary.csv"
    if args.runs:
        data, summary = collect(args.runs)
        # Keep all samples at full precision, including the roundoff-scale invariant changes.
        data.to_csv(
            data_path, index=False, lineterminator="\n", compression={"method": "gzip", "mtime": 0}
        )
        summary.to_csv(summary_path, index=False, float_format="%.16g", lineterminator="\n")
    else:
        data = pd.read_csv(data_path)
        summary = pd.read_csv(summary_path)
    plot(data, summary, args.output)

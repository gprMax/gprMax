"""Collect the closed-cavity runs and plot post-pulse field-energy growth."""

import argparse
import json
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CASES = {
    "yee": ("yee.json", "yee", False),
    "direct": ("direct/direct_p2.json", "direct", False),
    "huygens": ("huygens/huygens_p2.json", "huygens", False),
    "direct_loaded": ("direct_loaded/direct_p2.json", "direct", True),
    "huygens_loaded": ("huygens_loaded/huygens_p2.json", "huygens", True),
}
LABELS = {"yee": "gprMax FDTD", "direct": "gprMax DGTD direct", "huygens": "gprMax DGTD Huygens"}
COLORS = {"yee": "#333333", "direct": "#2f668c", "huygens": "#ab5827"}


def collect(runs):
    frames, summaries = [], []
    for case, (filename, method, loaded) in CASES.items():
        path = runs / filename
        report = json.loads(path.read_text())
        completed = report["outcome"] == "completed"
        config = dict(report, coupling=report["method"])
        if completed and method != "yee":
            with h5py.File(path.with_suffix(".h5")) as h:
                config.update(h["dgtd"].attrs)
                if config["mesh_sha256"] != report["mesh_hash"]:
                    raise ValueError(f"Conflicting mesh hashes in {path} and HDF5")
                np.testing.assert_allclose(h.attrs["dt"], report["host_dt_s"], rtol=1e-12, atol=0)
        expected = dict(coupling=method, dielectric_inclusion=loaded, host_courant=0.5 if method == "direct" else 1.0)
        if method == "direct":
            expected.update(interface_flux="alternating", interface_time="symmetric", order=2)
        if method == "huygens":
            expected.update(huygens_filter=True, absorber="auto", local_absorber="graded_loss", is_os_sep=2, order=2)
        if any(config.get(key) != value for key, value in expected.items()):
            raise ValueError(f"{path} does not match the {case} benchmark configuration")
        trace = pd.read_csv(path.with_suffix(".csv"))
        if method == "yee" and (trace.dg_field_energy_J != 0).any():
            raise ValueError(f"Unexpected DG energy in the Yee reference {path}")
        last, interval = report["last_sample_step"], report["sample_interval"]
        steps = np.unique(np.r_[1, np.arange(interval, last + 1, interval), last])
        if not np.array_equal(trace.step, steps):
            raise ValueError(f"Incomplete stability record in {path}")
        dt = report["host_dt_s"]
        np.testing.assert_allclose(trace.time_s, trace.step * dt, rtol=1e-12, atol=0)
        energy = trace.yee_field_energy_J + trace.dg_field_energy_J
        if completed and (last != report["host_steps_requested"] or not np.isfinite(energy).all()):
            raise ValueError(f"Invalid completion status in {path}")
        peak = energy[trace.time_s <= report["source_stop_s"] + 2 * interval * dt].max()
        if not completed and np.isfinite(energy.iloc[-1]) and energy.iloc[-1] <= 1e6 * peak:
            raise ValueError(f"Reported growth does not exceed the measured threshold in {path}")
        early = energy[trace.time_s.between(2e-9, 6e-9)].median()
        late = energy[trace.time_s >= trace.time_s.iloc[-1] - 4e-9].median()
        summaries.append(dict(case=case, **expected, backend=report["backend"], precision=report["precision"],
                              host_dt_s=dt, requested_steps=report["host_steps_requested"], last_step=last,
                              last_time_ns=1e9 * trace.time_s.iloc[-1], mesh_hash=report.get("mesh_hash"),
                              tetrahedra=report.get("tetrahedra"), dg_steps_per_host=report.get("dg_steps_per_host"),
                              outcome=report["outcome"], late_to_early_energy=late / early if completed else np.nan))
        trace.insert(0, "case", case)
        frames.append(trace)
    return pd.concat(frames, ignore_index=True), pd.DataFrame(summaries)


def plot(data, summary, output):
    fig, ax = plt.subplots(figsize=(8.2, 4.5), layout="constrained")
    ax.axhline(0, color="0.6", linewidth=0.8)
    for item in summary.itertuples():
        trace = data[(data.case == item.case) & (data.time_s >= 2e-9)]
        energy = trace.yee_field_energy_J + trace.dg_field_energy_J
        reference = energy[trace.time_s <= 6e-9].median()
        sample_period = np.median(np.diff(trace.time_s))
        window = int(np.floor(4e-9 / sample_period)) + 1
        if len(trace) < window or not np.isfinite(reference) or reference <= 0:
            raise ValueError(f"The {item.case} record is too short for the post-pulse energy comparison")
        level = 10 * np.log10(energy.rolling(window).median() / reference)
        load = "dielectric" if item.dielectric_inclusion else "vacuum"
        color = COLORS[item.coupling]
        ax.plot(trace.time_s * 1e9, level, "--" if item.dielectric_inclusion else "-",
                color=color, linewidth=1.6, label=f"{LABELS[item.coupling]}, {load}")
        ax.plot(trace.time_s.iloc[-1] * 1e9, level.iloc[-1], "o" if item.outcome == "completed" else "x",
                color=color, markersize=4)
    ax.set(xlabel="Physical time (ns)", ylabel="Post-pulse field-energy change (dB)", xlim=(0, None))
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.savefig(output / "stability.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, help="Parent directory containing all five cavity records")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data_path = args.output / "stability.csv"
    summary_path = args.output / "stability_summary.csv"
    if args.runs:
        data, summary = collect(args.runs)
        data.to_csv(data_path, index=False, float_format="%.12g", lineterminator="\n")
        summary.to_csv(summary_path, index=False, float_format="%.12g", lineterminator="\n")
    plot(pd.read_csv(data_path), pd.read_csv(summary_path), args.output)

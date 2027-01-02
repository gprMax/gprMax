"""Validate and plot the local-time-step sphere order studies in either domain."""

import argparse
import sys
import json
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from testing.dgtd.pec_sphere.run_orders import evaluate
from examples.dgtd.pec_sphere.sampling import ANGLE, FREQ, read_fields, read_rcs, relative_error, rms
from testing.dgtd.subgrid_pec_sphere.plot import mie_cuts


def extract(folders, mode):
    rows, references = [], {}
    grid = np.meshgrid(FREQ / 1e9, ["H", "E"], ANGLE, indexing="ij")
    cols = dict(zip(("GHz", "plane", "angle_deg"), (s.ravel() for s in grid)))
    cols["Mie_m2"] = mie_cuts(None).ravel()
    for folder in folders:
        m = json.loads((folder / "manifest.json").read_text())
        expected = [f"{domain}_p{p}_q{q}_{i}" for domain, p, q, i in m["jobs"] if domain == mode]
        complete = [r for r in m["completed"] if r["mode"] == mode]
        if (
            m["status"] not in ("complete", "running")
            or not m["refine"]
            or not expected
            or [r["case"] for r in complete] != expected
        ):
            raise ValueError(f"Expected a complete adaptive {mode} sweep in {folder}")
        for item in complete:
            prefix = folder / item["case"]
            p, q = item["p"], item["q"]
            row = evaluate(prefix, mode, p, q, True)
            for key in ("mesh", "base_hash", "integrator", "backend", "tetrahedra", "accepted"):
                if row[key] != item[key]:
                    raise ValueError(f"Inconsistent {key} for {prefix}")
            np.testing.assert_allclose(row.pop("errors"), item["errors"], rtol=1e-10)
            with h5py.File(prefix.with_suffix(".h5")) as h:
                fields = read_fields(h)
                sigma = read_rcs(h)
            key = f"p{p}_q{q}"
            if key not in references:
                references[key] = (row["mesh"], fields)
                cols[key + "_m2"] = sigma.ravel()
            mesh, field = references[key]
            if mesh != row["mesh"] or not np.linalg.norm(field):
                raise ValueError(f"Missing signal or mismatched mesh for {key}")
            difference = np.linalg.norm(fields - field) / np.linalg.norm(field)
            if not np.isfinite(difference) or difference > 1.0e-8:
                raise ValueError(f"Complex field mismatch for {key}: {difference:g}")
            rows.append(dict(**row, wall_s=item["wall_s"], relative_field_difference=difference))
    if not rows:
        raise ValueError(f"No {mode} results")
    return pd.DataFrame(rows).sort_values(["p", "q", "backend"]), pd.DataFrame(cols)


def plot(data, cuts, path):
    reference = mie_cuts(None)
    np.testing.assert_allclose(cuts.Mie_m2, reference.ravel(), rtol=1e-10)
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.2, 3.9), layout="constrained")
    orders = data.drop_duplicates(["p", "q"])
    matched = orders[orders.q == np.minimum(orders.p, 3)]
    colors = ["#214b77", "#087969", "#ca6726", "#79539d"]
    for r in orders.itertuples():
        values = cuts[f"p{r.p}_q{r.q}_m2"].to_numpy().reshape(reference.shape)
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError("Invalid angular samples")
        errors = relative_error(values, reference)
        np.testing.assert_allclose(rms(errors), r.band_rms, rtol=1e-9)
        if r.q == min(r.p, 3):
            left.plot(
                FREQ / 1e9,
                100 * errors,
                marker="os^D"[r.p - 1],
                ms=4,
                color=colors[r.p - 1],
                label=f"P{r.p}/Q{r.q}",
            )
    left.set(xlabel="Frequency (GHz)", ylabel="Angular RCS error (%)", yscale="log")
    lo, hi = left.get_ylim()
    ticks = [
        v
        for v in (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20)
        if lo <= v <= hi
    ]
    left.set_yticks(ticks, labels=[f"{v:g}" for v in ticks])
    left.tick_params(axis="y", which="minor", labelleft=False)
    left.legend(
        ncol=4,
        frameon=False,
        fontsize=8.5,
        loc="lower center",
        columnspacing=0.9,
        handlelength=1.5,
        bbox_to_anchor=(0.5, 1.07),
    )
    left.set_title("Error against Mie theory", loc="left", weight="bold", fontsize=11)
    labels = [f"P{r.p}/Q{r.q}" for r in matched.itertuples()]
    counts = matched[["n_h", "n_2h", "n_4h", "n_8h"]].to_numpy()
    np.testing.assert_array_equal(counts.sum(1), matched.tetrahedra)
    start = np.zeros(len(labels))
    for level, (amount, color) in enumerate(
        zip(counts.T, ["#254d77", "#277f84", "#78bfa6", "#ebba62"])
    ):
        if not amount.any():
            continue
        right.barh(
            labels,
            amount,
            left=start,
            label=("h", "2h", "4h", "8h")[level],
            color=color,
            height=0.58,
        )
        start += amount
    right.invert_yaxis()
    right.set(xlabel="Tetrahedra in the production mesh")
    right.set_title("Local time steps", loc="left", weight="bold", fontsize=11)
    right.legend(ncol=4, frameon=False, fontsize=9, loc="lower center", bbox_to_anchor=(0.5, 1.07))
    for ax in (left, right):
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y" if ax is left else "x", alpha=0.2)
    fig.savefig(path, dpi=165)
    plt.close(fig)


def plot_geometry(data, path):
    """Compare adaptive subgrid workflows when the Q1 control series is available."""
    times = data.groupby(["backend", "p", "q"]).solve_s.median()
    orders = sorted(data.p.unique())
    fig, (accuracy, cost) = plt.subplots(1, 2, figsize=(10.2, 3.6), layout="constrained")
    y = np.arange(len(orders))
    labels = [f"P{p}" for p in orders]
    q_auto = [min(p, 3) for p in orders]
    summary = data.groupby(["p", "q"]).band_rms.median()
    for straight, name, color, offset in (
        (True, "Q1", "#73889d", -0.17),
        (False, "Automatic Q", "#007a70", 0.17),
    ):
        keys = [(p, 1 if straight else q) for p, q in zip(orders, q_auto)]
        errors = 100 * summary.loc[keys].to_numpy()
        bars = accuracy.barh(y + offset, errors, height=0.30, color=color, label=name)
        accuracy.bar_label(bars, fmt="%.3f%%", padding=3, fontsize=8)
    accuracy.set(xlabel="Band RMS error (%)", xlim=(0, 1.32 * summary.max() * 100))
    accuracy.set_title("RCS against Mie theory", loc="left", weight="bold", fontsize=11)
    for backend, straight, label, marker, color in (
        ("OpenMP", True, "CPU Q1", "o", "#73889d"),
        ("OpenMP", False, "CPU auto", "s", "#007a70"),
        ("CUDA", True, "CUDA Q1", "D", "#725495"),
        ("CUDA", False, "CUDA auto", "^", "#ba5b29"),
    ):
        keys = [(backend, p, 1 if straight else q) for p, q in zip(orders, q_auto)]
        if all(key in times for key in keys):
            cost.plot(times.loc[keys], y, marker=marker, ms=6, label=label, color=color, lw=1.4)
    cost.set(xlabel="Solve time (s)", xscale="log")
    lo, hi = cost.get_xlim()
    ticks = [
        m * 10.0**e
        for e in range(int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi))) + 1)
        for m in (1, 2, 5)
        if lo <= m * 10.0**e <= hi
    ]
    if 2 <= len(ticks) <= 9:
        cost.set_xticks(ticks, labels=[f"{v:g}" for v in ticks])
        cost.tick_params(axis="x", which="minor", labelbottom=False)
    cost.set_title("Production solve", loc="left", weight="bold", fontsize=11)
    for ax in (accuracy, cost):
        ax.set_yticks(y, labels)
        ax.set_ylim(len(orders) - 0.5, -0.5)
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.2)
        ax.legend(
            ncol=4,
            frameon=False,
            fontsize=8,
            columnspacing=0.9,
            handlelength=1.5,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.07),
        )
    fig.savefig(path, dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("standalone", "subgrid"), required=True)
    parser.add_argument(
        "--runs", nargs="+", type=Path, help="Completed directories from run_orders"
    )
    parser.add_argument(
        "--output", type=Path, help="Defaults to <first run>/<mode> or the case figures directory"
    )
    args = parser.parse_args()
    case = Path(__file__).resolve().parents[1] / (
        "pec_sphere" if args.mode == "standalone" else "subgrid_pec_sphere"
    )
    # Both domains may share a manifest. Keep their tables and plots separate.
    output = args.output or (args.runs[0] / args.mode if args.runs else case / "figures")
    tables = output if args.runs else case / "results"
    summary, angles = tables / "orders.csv", tables / "orders_rcs.csv"
    output.mkdir(parents=True, exist_ok=True)
    if args.runs:
        data, cuts = extract(args.runs, args.mode)
        for table, path in ((data, summary), (cuts, angles)):
            table.to_csv(path, index=False, float_format="%.14g", lineterminator="\n")
    data = pd.read_csv(summary, float_precision="round_trip")
    plot(data, pd.read_csv(angles, float_precision="round_trip"), output / "orders.png")
    if (
        args.mode == "subgrid"
        and data.p.max() > 1
        and set(data[data.q == 1].p) == set(data.p)
        and set(data[data.q == np.minimum(data.p, 3)].p) == set(data.p)
    ):
        plot_geometry(data, output / "geometry.png")

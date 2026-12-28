"""Compare WR-90 horn reflection and directivity. Fresh HDF5 traces can replace archived gprMax curves."""

import argparse
import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from examples.dgtd._shared.antenna import STYLES, read_samples, run_metadata, style_axes, write_summary, yee_metadata

DATA = Path(__file__).resolve().parent / "results"


def read_run(path, solver):
    from examples.dgtd.horn.spectra import FREQUENCIES, cut, gprmax_results

    run = gprmax_results(path)
    s = run["s"]
    reflection = pd.DataFrame(
        dict(
            frequency_Hz=run["port_f"],
            solver=solver,
            S11_real=s.real,
            S11_imag=s.imag,
            S11_dB=20 * np.log10(abs(s)),
        )
    )
    cuts = []
    for idx, frequency in enumerate(FREQUENCIES):
        for plane, azimuth in (("E", 90), ("H", 0)):
            angles, values = cut(run, idx, azimuth)
            cuts.append(
                pd.DataFrame(
                    dict(
                        frequency_Hz=frequency,
                        solver=solver,
                        plane=plane,
                        signed_theta_deg=angles,
                        directivity_dBi=values,
                    )
                )
            )
    return reflection, pd.concat(cuts), dict(zip(FREQUENCIES, run["power_fraction"]))


def compare(output, runs=()):
    # Preserve the archived solver rows exactly when refreshing one set of curves.
    reflection, cuts = (
        read_samples(DATA / name) for name in ("s11.csv", "far_field_cuts.csv")
    )
    metrics = read_samples(DATA / "metrics.csv")
    for solver, path in runs:
        new_s, new_cuts, power_fraction = read_run(path, solver)
        # Use the same angular interval as the archived FEM main-beam comparison.
        for index, row in metrics[metrics.solver == solver].iterrows():
            selection = (cuts.frequency_Hz == row.frequency_Hz) & (cuts.plane == row.plane)
            reference = cuts[selection & (cuts.solver == "COMSOL")].set_index("signed_theta_deg")
            sample = new_cuts[
                (new_cuts.frequency_Hz == row.frequency_Hz) & (new_cuts.plane == row.plane)
            ].set_index("signed_theta_deg")
            angles = reference.index[
                reference.index.to_series().between(row.beam_min_deg, row.beam_max_deg)
            ]
            if len(angles) != row.beam_sample_count:
                raise ValueError("Incomplete COMSOL main-beam angular cut")
            error = sample.loc[angles, "directivity_dBi"] - reference.loc[angles, "directivity_dBi"]
            metrics.loc[
                index,
                [
                    "boresight_dBi",
                    "main_beam_rms_error_dB",
                    "main_beam_max_error_dB",
                    "radiated_to_accepted",
                ],
            ] = (
                sample.at[0, "directivity_dBi"],
                np.sqrt(np.mean(error**2)),
                np.max(abs(error)),
                power_fraction[row.frequency_Hz],
            )

        for ref in reflection[reflection.solver == "COMSOL"].itertuples():
            mask = np.isclose(new_s.frequency_Hz, ref.frequency_Hz, atol=1, rtol=0)
            trial = new_s.loc[mask]
            new_s.loc[mask, "S11_dB_minus_FEM_dB"] = trial.S11_dB - ref.S11_dB
            new_s.loc[mask, "abs_complex_S11_minus_FEM"] = np.hypot(
                trial.S11_real - ref.S11_real, trial.S11_imag - ref.S11_imag
            )
        reflection = pd.concat([reflection[reflection.solver != solver], new_s])
        cuts = pd.concat([cuts[cuts.solver != solver], new_cuts])
    for table in (reflection, cuts):
        if set(table.solver) != set(STYLES):
            raise ValueError(f"Unexpected horn solver labels: {sorted(table.solver.unique())}")
    if runs:
        summary = json.loads((DATA / "summary.json").read_text(encoding="utf-8"))
        for solver, path in runs:
            if solver == "gprMax DGTD":
                summary["dgtd"] = run_metadata(path, np.linspace(8e9, 12e9, 41))
            else:
                summary["fdtd"] = yee_metadata(path, np.linspace(8e9, 12e9, 41))
        write_summary(output, summary)
        reflection.to_csv(output / "s11.csv", index=False, lineterminator="\n")
        cuts.to_csv(output / "far_field_cuts.csv", index=False, lineterminator="\n")
        metrics.to_csv(output / "metrics.csv", index=False, lineterminator="\n")

    fig, axes = plt.subplots(
        2, 5, figsize=(14, 5.8), sharex=True, sharey=True, layout="constrained"
    )
    for ax_row, plane in zip(axes, ("E", "H")):
        for ax, (frequency, group) in zip(
            ax_row, cuts[cuts.plane == plane].groupby("frequency_Hz")
        ):
            for name, style in STYLES.items():
                rows = group[group.solver == name]
                ax.plot(
                    rows.signed_theta_deg,
                    rows.directivity_dBi,
                    label=name,
                    **{**style, "lw": 1.25, "ms": 3},
                    markevery=4,
                )
            ax.set(title=f"{frequency / 1e9:g} GHz · {plane}-plane", xticks=(-180, -90, 0, 90, 180))
    style_axes(axes)
    fig.supxlabel("Signed angle from boresight (°)")
    fig.supylabel("Directivity (dBi)")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="outside upper center",
        ncol=len(STYLES),
        frameon=False,
    )
    fig.savefig(output / "patterns.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    for name, style in STYLES.items():
        rows = reflection[reflection.solver == name]
        if name == "COMSOL":
            style = dict(style, ls="none")
        ax.plot(rows.frequency_Hz / 1e9, rows.S11_dB, **style, label=name)
    ax.set(xlabel="Frequency (GHz)", ylabel="Input reflection (dB)")
    style_axes(ax)
    ax.legend(frameon=False)
    fig.savefig(output / "reflection.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Override the output directory")
    parser.add_argument("--runs", type=Path, help="Directory containing dgtd.h5 and fdtd.h5")
    parser.add_argument("--dgtd", type=Path, help="Fresh standalone DGTD result")
    parser.add_argument("--fdtd", type=Path, help="Fresh standalone Yee result")
    args = parser.parse_args()
    if args.runs:
        if args.dgtd or args.fdtd:
            parser.error("Use --runs or individual solver paths")
        args.dgtd, args.fdtd = args.runs / "dgtd.h5", args.runs / "fdtd.h5"
    if args.output is None:
        source_dir = (args.dgtd or args.fdtd).parent if args.dgtd or args.fdtd else None
        args.output = source_dir / "comparison" if source_dir else Path("figures/horn")
    args.output.mkdir(exist_ok=True, parents=True)
    runs = (("gprMax DGTD", args.dgtd), ("gprMax FDTD", args.fdtd))
    compare(args.output, [(name, path) for name, path in runs if path is not None])

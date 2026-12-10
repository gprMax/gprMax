"""Compare WR-90 horn reflection and directivity. Fresh HDF5 traces can replace archived gprMax curves."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DATA = Path(__file__).resolve().parent
COUPLED = DATA.parents[1] / "dgtd_subgrid" / "horn"
STYLES = {"COMSOL FEM": "k.-", "gprMax DGTD": "C0--", "gprMax FDTD": "C1-.",
          "Hybrid · inside DG": "C2:", "Hybrid · outside on Yee": "C4--"}


def read_run(path, solver):
    from .spectra import FREQUENCIES, cut, gprmax_results

    run = gprmax_results(path)
    s = run["s"]
    reflection = pd.DataFrame(dict(frequency_Hz=run["port_f"], solver=solver,
                                   S11_real=s.real, S11_imag=s.imag, S11_dB=20 * np.log10(abs(s))))
    cuts = []
    for idx, frequency in enumerate(FREQUENCIES):
        for plane, azimuth in (("E", 90), ("H", 0)):
            angles, values = cut(run, idx, azimuth)
            cuts.append(pd.DataFrame(dict(frequency_Hz=frequency, solver=solver, plane=plane,
                                          signed_theta_deg=angles, directivity_dBi=values)))
    return reflection, pd.concat(cuts)


def compare(output, subgrid=False, runs=()):
    folders = [DATA, COUPLED] if subgrid else [DATA]
    reflection, cuts = [pd.concat([pd.read_csv(p / name) for p in folders], ignore_index=True)
                        for name in ("s11.csv", "far_field_cuts.csv")]
    for solver, path in runs:
        new_s, new_cuts = read_run(path, solver)
        reflection = pd.concat([reflection[reflection.solver != solver], new_s])
        cuts = pd.concat([cuts[cuts.solver != solver], new_cuts])
    if runs:
        reflection[["frequency_Hz", "solver", "S11_real", "S11_imag", "S11_dB"]].to_csv(output / "s11.csv", index=False)
        cuts.to_csv(output / "far_field_cuts.csv", index=False)

    fig, axes = plt.subplots(2, 5, figsize=(15, 6), sharex=True, sharey=True, layout="constrained")
    for ax_row, plane in zip(axes, ("E", "H")):
        for ax, (frequency, group) in zip(ax_row, cuts[cuts.plane == plane].groupby("frequency_Hz")):
            for name, rows in group.groupby("solver"):
                ax.plot(rows.signed_theta_deg, rows.directivity_dBi, STYLES[name], label=name, ms=2)
            ax.set(title=f"{frequency / 1e9:g} GHz · {plane}-plane", xticks=(-180, -90, 0, 90, 180))
            ax.grid(alpha=.25)
    fig.supxlabel("Signed angle from boresight (°)")
    fig.supylabel("Directivity (dBi)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=len(folders) + 2)
    fig.savefig(output / "patterns.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    for name, rows in reflection.groupby("solver"):
        ax.plot(rows.frequency_Hz / 1e9, rows.S11_dB, STYLES[name], label=name)
    ax.set(xlabel="Frequency (GHz)", ylabel="Input reflection (dB)")
    ax.grid(alpha=.25)
    ax.legend()
    fig.savefig(output / "reflection.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path.cwd())
    parser.add_argument("--subgrid", action="store_true", help="Include the two Yee–DGTD monitor placements")
    parser.add_argument("--dgtd", type=Path, help="Fresh standalone DGTD result")
    parser.add_argument("--fdtd", type=Path, help="Fresh standalone Yee result")
    parser.add_argument("--inside", type=Path, help="Fresh hybrid result with the DG monitor")
    parser.add_argument("--outside", type=Path, help="Fresh hybrid result with the exterior Yee monitor")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    runs = zip(("gprMax DGTD", "gprMax FDTD", "Hybrid · inside DG", "Hybrid · outside on Yee"),
               (args.dgtd, args.fdtd, args.inside, args.outside))
    compare(args.output, args.subgrid or args.inside is not None or args.outside is not None,
            [(name, path) for name, path in runs if path is not None])

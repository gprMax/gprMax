"""Plot the matched through-line and monopole from CSV or fresh gprMax outputs."""

import argparse
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.constants import c

from examples.dgtd._shared.antenna import STYLES, read_samples, run_metadata, style_axes, write_summary, yee_metadata
from examples.dgtd.coaxial_monopole.spectra import BAND, db, load
from examples.dgtd._shared.coax_impedance import renormalize, vacuum_coax_impedance


DATA = Path(__file__).resolve().parent / "results"


def from_runs(folder, include_through, dgtd_only=False):
    reference = np.loadtxt(DATA / "comsol_monopole_cut.csv", delimiter=",", comments="%").reshape(
        7, 37, 10
    )
    np.testing.assert_allclose(reference[:, 0, 0], BAND)
    np.testing.assert_allclose(reference[:, :, 1], np.tile(np.arange(0, 181, 5), (7, 1)))
    if not np.isfinite(reference).all():
        raise ValueError("Incomplete COMSOL export")
    theory = np.exp(-2j * np.pi * BAND * 0.012 / c)
    samples, meshes = [], []
    metadata = json.loads((DATA / "summary.json").read_text(encoding="utf-8"))
    for backend in ("cpu", "cuda") if include_through else ():
        case = "through_" + backend
        (s11, s21), _, meta, _ = load(folder / (case + ".h5"))
        metadata[case] = dict(
            run_metadata(folder / (case + ".h5"), BAND),
            line_impedance_ohm=meta["line_impedance_ohm"],
            max_S11_dB=float(db(s11).max()),
            max_abs_S21_error_dB=float(np.max(abs(db(s21)))),
            max_phase_error_deg=float(np.max(abs(np.angle(s21 / theory, deg=True)))),
        )
        meshes.append(meta["mesh_hash"])
        samples.append(
            pd.DataFrame(
                dict(
                    case=case,
                    Hz=BAND,
                    S11_re=s11.real,
                    S11_im=s11.imag,
                    S21_re=s21.real,
                    S21_im=s21.imag,
                    theory_S21_re=theory.real,
                    theory_S21_im=theory.imag,
                )
            )
        )
    if include_through:
        if meshes[0] != meshes[1]:
            raise ValueError("CPU and CUDA through-lines use different meshes")
        for field in (
            "order",
            "geometry_order",
            "time_integrator",
            "integration_dt_s",
            "stride_counts",
        ):
            if metadata["through_cpu"][field] != metadata["through_cuda"][field]:
                raise ValueError(f"CPU and CUDA through-lines differ in {field}")
        if (metadata["through_cpu"]["backend"], metadata["through_cuda"]["backend"]) != (
            "OpenMP",
            "CUDA",
        ):
            raise ValueError("Expected one OpenMP and one CUDA through-line")
        delta = (
            samples[1].filter(regex="^S[12]1_").to_numpy()
            - samples[0].filter(regex="^S[12]1_").to_numpy()
        )
        metadata["through_backend_max_complex_delta"] = float(
            abs(delta[:, ::2] + 1j * delta[:, 1::2]).max()
        )
    else:
        samples.append(read_samples(DATA / "through.csv"))
    reference_s = renormalize(
        reference[:, 0, 2] + 1j * reference[:, 0, 3], vacuum_coax_impedance(2.0, 4.6), 50.0
    )
    field = np.linalg.norm(reference[:, :, 4::2] + 1j * reference[:, :, 5::2], axis=2)
    field /= field.max(axis=1, keepdims=True)
    methods = {"COMSOL": (reference_s, field[[0, 3, 6]])}
    for label, case, modes in (
        ("gprMax FDTD", "fdtd", folder / "monopole_feed.modes.h5"),
        ("gprMax DGTD", "dgtd", None),
    ):
        if dgtd_only and case == "fdtd":
            continue
        (s,), impedance, meta, cuts = load(folder / (case + ".h5"), modes)
        if case == "dgtd":
            meta.update(run_metadata(folder / "dgtd.h5", BAND))
        else:
            meta.update(yee_metadata(folder / "fdtd.h5", BAND))
        s = renormalize(s, impedance, 50.0)
        methods[label] = s, cuts
        metadata[case] = dict(
            meta,
            max_complex_S11_error=float(abs(s - reference_s).max()),
            max_abs_S11_error_dB=float(abs(db(s) - db(reference_s)).max()),
            relative_cut_amplitude_errors=(
                np.linalg.norm(cuts - field[[0, 3, 6]], axis=1)
                / np.linalg.norm(field[[0, 3, 6]], axis=1)
            ).tolist(),
        )
    reflection, patterns = [], []
    if dgtd_only:
        for frames, name in ((reflection, "monopole_s11"), (patterns, "monopole_patterns")):
            old = read_samples(DATA / (name + ".csv"))
            frames.append(old[old.method != "gprMax DGTD"])
    for method, (s, cuts) in methods.items():
        if dgtd_only and method != "gprMax DGTD":
            continue
        reflection.append(pd.DataFrame(dict(method=method, Hz=BAND, S11_re=s.real, S11_im=s.imag)))
        for i, cut in zip((0, 3, 6), cuts):
            patterns.append(
                pd.DataFrame(
                    dict(method=method, Hz=BAND[i], theta_deg=reference[i, :, 1], normalized_E=cut)
                )
            )
    return (pd.concat(samples), pd.concat(reflection), pd.concat(patterns)), metadata


def plot(through, reflection, patterns, output):
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.55), layout="constrained")
    for case, rows in through.groupby("case"):
        freq = rows.Hz / 1e9
        s11 = rows.S11_re + 1j * rows.S11_im
        s21 = rows.S21_re + 1j * rows.S21_im
        theory = rows.theory_S21_re + 1j * rows.theory_S21_im
        cpu = case.endswith("cpu")
        for ax, values in zip(axes, (db(s11), db(s21), np.angle(s21 / theory, deg=True))):
            ax.plot(
                freq,
                values,
                "o-" if cpu else "x",
                label="OpenMP" if cpu else "CUDA",
                ms=8 if cpu else 5,
                mfc="white",
                mew=1.5,
                color="#007972" if cpu else "#172f48",
            )
    for ax in axes[1:]:
        ax.axhline(0, color="#bf5221", ls="--", label="Ideal TEM")
    for ax, title, label in zip(
        axes,
        ("Reflection", "Transmission", "Phase error against TEM"),
        ("|S₁₁| (dB)", "|S₂₁| (dB)", "Phase difference (°)"),
    ):
        ax.set(xlabel="Frequency (GHz)", ylabel=label, xticks=[3, 4, 5, 6])
        ax.set_title(title, loc="left", weight="bold", fontsize=11)
    style_axes(axes)
    fig.legend(
        *axes[1].get_legend_handles_labels(), ncol=3, loc="outside upper center", frameon=False
    )
    fig.savefig(output / "through.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), layout="constrained")
    for label, style in STYLES.items():
        rows = reflection[reflection.method == label].sort_values("Hz")
        s11 = rows.S11_re + 1j * rows.S11_im
        frequency = rows.Hz / 1e9
        axes[0].plot(frequency, db(s11), **style, label=label)
        axes[1].plot(frequency, np.rad2deg(np.unwrap(np.angle(s11))), **style)
    for ax, title, ylabel in zip(
        axes,
        ("S₁₁ magnitude", "S₁₁ phase"),
        ("Reflection (dB)", "Unwrapped phase (°)"),
    ):
        ax.set_title(title, loc="left", weight="bold", fontsize=11)
        ax.set(xlabel="Frequency (GHz)", ylabel=ylabel, xticks=BAND / 1e9)
    style_axes(axes)
    fig.legend(
        *axes[0].get_legend_handles_labels(), ncol=3, loc="outside upper center", frameon=False
    )
    fig.savefig(output / "monopole_s11.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.6), layout="constrained")
    for label, style in STYLES.items():
        for ax, (frequency, rows) in zip(axes, patterns[patterns.method == label].groupby("Hz")):
            ax.plot(rows.theta_deg, db(rows.normalized_E), **style, label=label, markevery=3)
            ax.set_title(f"{frequency / 1e9:g} GHz", loc="left", weight="bold", fontsize=11)
            ax.set(xlabel="Polar angle (°)", xticks=[0, 45, 90, 135, 180], ylim=(-40, 2))
    axes[0].set_ylabel("Normalized field (dB)")
    style_axes(axes)
    fig.legend(
        *axes[0].get_legend_handles_labels(), ncol=3, loc="outside upper center", frameon=False
    )
    fig.savefig(output / "monopole.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        type=Path,
        help="Directory containing dgtd.h5, fdtd.h5 and the exported Yee port fields",
    )
    parser.add_argument(
        "--through", action="store_true", help="Also extract the two through-line runs"
    )
    parser.add_argument("--output", type=Path, help="Override the output directory")
    parser.add_argument(
        "--dgtd-only",
        action="store_true",
        help="Reuse the archived Yee and COMSOL samples with --runs",
    )
    args = parser.parse_args()
    if (args.through or args.dgtd_only) and not args.runs:
        parser.error("--through and --dgtd-only require --runs")
    if args.output is None:
        args.output = args.runs / "comparison" if args.runs else Path("figures/coaxial_monopole")
    args.output.mkdir(exist_ok=True, parents=True)
    names = ("through", "monopole_s11", "monopole_patterns")
    if args.runs:
        tables, metadata = from_runs(args.runs, args.through, args.dgtd_only)
        write_summary(args.output, metadata)
        for name, frame in zip(names, tables):
            frame.to_csv(args.output / (name + ".csv"), index=False, lineterminator="\n")
    else:
        tables = [
            read_samples(DATA / (name + ".csv")) for name in names
        ]
    plot(*tables, args.output)

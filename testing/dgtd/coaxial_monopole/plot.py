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

from testing.dgtd.coaxial_monopole.spectra import BAND, db, load
from testing.dgtd.coax_impedance import renormalize


DATA = Path(__file__).resolve().parent
STYLES = {"COMSOL": "k-", "gprMax FDTD": "C1-.", "gprMax DGTD": "C0--"}


def from_runs(folder, include_through):
    reference = np.loadtxt(DATA / "comsol_monopole_cut.csv", delimiter=",", comments="%").reshape(7, 37, 10)
    np.testing.assert_allclose(reference[:, 0, 0], BAND)
    np.testing.assert_allclose(reference[:, :, 1], np.tile(np.arange(0, 181, 5), (7, 1)))
    if not np.isfinite(reference).all():
        raise ValueError("Incomplete COMSOL export")
    theory = np.exp(-2j * np.pi * BAND * 0.012 / c)
    samples, meshes, metadata = [], [], {}
    for backend in ("cpu", "cuda") if include_through else ():
        case = "through_" + backend
        (s11, s21), _, meta, _ = load(folder / (case + ".h5"))
        metadata[case] = dict(
            meta,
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
        if metadata["through_cpu"]["order"] != metadata["through_cuda"]["order"]:
            raise ValueError("CPU and CUDA through-lines use different polynomial orders")
        delta = samples[1].filter(regex="^S[12]1_").to_numpy() - samples[0].filter(regex="^S[12]1_").to_numpy()
        metadata["through_backend_max_complex_delta"] = float(abs(delta[:, ::2] + 1j * delta[:, 1::2]).max())
    else:
        samples.append(pd.read_csv(DATA / "through.csv"))
        metadata["through_data"] = "Published reference in testing/dgtd/coaxial_monopole/through.csv"
    reference_s = reference[:, 0, 2] + 1j * reference[:, 0, 3]
    field = np.linalg.norm(reference[:, :, 4::2] + 1j * reference[:, :, 5::2], axis=2)
    field /= field.max(axis=1, keepdims=True)
    methods = {"COMSOL": (reference_s, field[[0, 3, 6]])}
    for label, case, modes in (
        ("gprMax FDTD", "fdtd", folder / "monopole_feed.modes.h5"),
        ("gprMax DGTD", "dgtd", None),
    ):
        (s,), impedance, meta, cuts = load(folder / (case + ".h5"), modes)
        s = renormalize(s, impedance, 49.94)
        methods[label] = s, cuts
        metadata[case] = dict(
            meta,
            max_complex_S11_error=float(abs(s - reference_s).max()),
            max_abs_S11_error_dB=float(abs(db(s) - db(reference_s)).max()),
            relative_cut_amplitude_errors=(
                np.linalg.norm(cuts - field[[0, 3, 6]], axis=1) / np.linalg.norm(field[[0, 3, 6]], axis=1)
            ).tolist(),
        )
    reflection, patterns = [], []
    for method, (s, cuts) in methods.items():
        reflection.append(pd.DataFrame(dict(method=method, Hz=BAND, S11_re=s.real, S11_im=s.imag)))
        for i, cut in zip((0, 3, 6), cuts):
            patterns.append(
                pd.DataFrame(dict(method=method, Hz=BAND[i], theta_deg=reference[i, :, 1], normalized_E=cut))
            )
    return (pd.concat(samples), pd.concat(reflection), pd.concat(patterns)), metadata


def plot(through, reflection, patterns, output):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), layout="constrained")
    for case, rows in through.groupby("case"):
        freq = rows.Hz / 1e9
        s11 = rows.S11_re + 1j * rows.S11_im
        s21 = rows.S21_re + 1j * rows.S21_im
        theory = rows.theory_S21_re + 1j * rows.theory_S21_im
        style, label = ("C0o-", "gprMax DGTD (Cython)") if case.endswith("cpu") else ("C0x--", "gprMax DGTD (CUDA)")
        for ax, values in zip(axes, (db(s11), db(s21), np.angle(s21 / theory, deg=True))):
            ax.plot(freq, values, style, label=label, ms=6, markerfacecolor="none")
    for ax in axes[1:]:
        ax.axhline(0, color="black", ls=":", label="TEM theory")
    for ax, ylabel in zip(axes, ("Reflection (dB)", "Transmission (dB)", "Phase error from TEM (°)")):
        ax.set(xlabel="Frequency (GHz)", ylabel=ylabel)
        ax.grid(alpha=0.25)
    axes[1].legend()
    fig.savefig(output / "through.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.5), layout="constrained")
    for label, style in STYLES.items():
        rows = reflection[reflection.method == label]
        s = rows.S11_re + 1j * rows.S11_im
        axes[0].plot(rows.Hz / 1e9, db(s), style, marker=".", label=label)
        for ax, (frequency, rows) in zip(axes[1:], patterns[patterns.method == label].groupby("Hz")):
            ax.plot(rows.theta_deg, db(rows.normalized_E), style)
            ax.set(
                title=f"{frequency / 1e9:g} GHz",
                xlabel="Polar angle (°)",
                ylabel="Normalized field (dB)",
                ylim=(-40, 2),
            )
    axes[0].set(xlabel="Frequency (GHz)", ylabel="Reflection (dB)")
    axes[0].legend()
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.savefig(output / "monopole.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs", type=Path, help="Directory containing dgtd.h5, fdtd.h5 and the exported Yee port fields"
    )
    parser.add_argument("--through", action="store_true", help="Also extract the two through-line runs")
    parser.add_argument("--output", type=Path, default=Path("figures/coaxial_monopole"))
    args = parser.parse_args()
    if args.through and not args.runs:
        parser.error("--through requires --runs")
    args.output.mkdir(exist_ok=True, parents=True)
    names = ("through", "monopole_s11", "monopole_patterns")
    if args.runs:
        tables, metadata = from_runs(args.runs, args.through)
        (args.output / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n")
        for name, frame in zip(names, tables):
            frame.to_csv(args.output / (name + ".csv"), index=False)
    else:
        tables = [pd.read_csv(DATA / (name + ".csv")) for name in names]
    plot(*tables, args.output)

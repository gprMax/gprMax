"""Plot the matched through-line and monopole from CSV or fresh gprMax outputs."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.constants import c

from .spectra import BAND, db, load


DATA = Path(__file__).resolve().parent


def from_runs(folder):
    reference = np.loadtxt(DATA / "comsol_monopole_cut.csv", delimiter=",", comments="%").reshape(7, 37, 10)
    np.testing.assert_allclose(reference[:, 0, 0], BAND)
    np.testing.assert_allclose(reference[:, :, 1], np.tile(np.arange(0, 181, 5), (7, 1)))
    if not np.isfinite(reference).all():
        raise ValueError("Incomplete COMSOL export")
    theory = np.exp(-2j * np.pi * BAND * 0.012 / c)
    samples, meshes = [], []
    for backend in ("cpu", "cuda"):
        case = "through_" + backend
        (s11, s21), _, meta, _ = load(folder / (case + ".h5"))
        meshes.append(meta["mesh_hash"])
        samples.append(pd.DataFrame(dict(case=case, Hz=BAND, S11_re=s11.real, S11_im=s11.imag,
                                         S21_re=s21.real, S21_im=s21.imag,
                                         theory_S21_re=theory.real, theory_S21_im=theory.imag)))
    if meshes[0] != meshes[1]:
        raise ValueError("CPU and CUDA through-lines use different meshes")

    (s,), impedance, _, cuts = load(folder / "antenna_cuda.h5")
    zin = impedance * (1 + s) / (1 - s)
    s = (zin - 49.94) / (zin + 49.94)
    s11 = pd.DataFrame(dict(case="antenna_cuda", Hz=BAND, DG_S11_re=s.real, DG_S11_im=s.imag,
                            FEM_S11_re=reference[:, 0, 2], FEM_S11_im=reference[:, 0, 3]))
    field = np.linalg.norm(reference[:, :, 4::2] + 1j * reference[:, :, 5::2], axis=2)
    field /= field.max(axis=1, keepdims=True)
    patterns = [pd.DataFrame(dict(case="antenna_cuda", Hz=BAND[i], theta_deg=reference[i, :, 1],
                                  DG_normalized_E=cut, FEM_normalized_E=field[i]))
                for i, cut in zip((0, 3, 6), cuts)]
    return pd.concat(samples), s11, pd.concat(patterns)


def plot(through, reflection, patterns, output):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), layout="constrained")
    for case, rows in through.groupby("case"):
        freq = rows.Hz / 1e9
        s11 = rows.S11_re + 1j * rows.S11_im
        s21 = rows.S21_re + 1j * rows.S21_im
        theory = rows.theory_S21_re + 1j * rows.theory_S21_im
        style, label = ("o-", "Cython") if case.endswith("cpu") else ("x--", "CUDA")
        for ax, values in zip(axes, (db(s11), db(s21), np.angle(s21 / theory, deg=True))):
            ax.plot(freq, values, style, label=label, ms=5)
    for ax in axes[1:]:
        ax.axhline(0, color="black", ls=":", label="TEM theory")
    for ax, ylabel in zip(axes, ("Reflection (dB)", "Transmission (dB)", "Phase error from TEM (°)")):
        ax.set(xlabel="Frequency (GHz)", ylabel=ylabel)
        ax.grid(alpha=.25)
    axes[1].legend()
    fig.savefig(output / "through.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.5), layout="constrained")
    for key, label, style in (("FEM", "COMSOL FEM", "k-"), ("DG", "DGTD P2", "C0--")):
        s = reflection[key + "_S11_re"] + 1j * reflection[key + "_S11_im"]
        axes[0].plot(reflection.Hz / 1e9, db(s), style, marker=".", label=label)
        for ax, (frequency, rows) in zip(axes[1:], patterns.groupby("Hz")):
            ax.plot(rows.theta_deg, db(rows[key + "_normalized_E"]), style)
            ax.set(title=f"{frequency / 1e9:g} GHz", xlabel="Polar angle (°)", ylabel="Normalized field (dB)", ylim=(-40, 2))
    axes[0].set(xlabel="Frequency (GHz)", ylabel="Reflection (dB)")
    axes[0].legend()
    for ax in axes:
        ax.grid(alpha=.25)
    fig.savefig(output / "monopole.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, help="Directory containing through_cpu.h5, through_cuda.h5 and antenna_cuda.h5")
    parser.add_argument("--output", type=Path, default=Path.cwd())
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    names = ("through", "monopole_s11", "monopole_patterns")
    if args.runs:
        tables = from_runs(args.runs)
        for name, frame in zip(names, tables):
            frame.to_csv(args.output / (name + ".csv"), index=False)
    else:
        tables = [pd.read_csv(DATA / (name + ".csv")) for name in names]
    plot(*tables, args.output)

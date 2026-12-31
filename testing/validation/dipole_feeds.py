"""Reproduce the gprMax line and volume dipole mesh study, one case at a time.

Use --case line0, volume0, ..., yee6. Without --case, combine the ten
completed runs in DIRECTORY into refinement.csv. No additional solve is launched.
"""

import argparse
import csv
from pathlib import Path

import h5py
import numpy as np

import gprMax as g
from examples.dgtd.dipole import run_fdtd
from examples.dgtd.dipole.run import impedance, run

CASES = [f"{kind}{level}" for kind in ("line", "volume") for level in range(3)]
CASES += ["yee2", "yee4", "yee5", "yee6"]
FREQUENCIES = np.linspace(2e9, 3e9, 41)


def record(path, name):
    if name.startswith("yee"):
        return run_fdtd.record(path)
    with h5py.File(path) as h5:
        p = h5["tls/tl1"]
        t = p["time"][:]
        v = 2 * p["Vtotal"][:]
        vs = 4 * p["Vgenerator"][:]
        cells = int(h5["dgtd"].attrs["tetrahedra"])
        i = p["Itotal"][: len(t)]
        np.testing.assert_allclose(v + 50 * i, vs, atol=1e-12)
    return cells, t, v, i


def rows(name, cells, t, v, i):
    """Compute the time-window check and the spectrum using the same samples."""
    if t[-1] < 3.498e-9:
        raise ValueError(f"Incomplete record for {name}")

    def at(end):
        keep = t <= end + 1e-19
        z = impedance(t[keep], v[keep], i[keep], FREQUENCIES)
        return z, (z - 50) / (z + 50)

    z, s = at(3.5e-9)
    _, early = at(3.0e-9)
    for f, value, wave, change in zip(FREQUENCIES, z, s, abs(s - early)):
        yield name, cells, f, value.real, value.imag, wave.real, wave.imag, change


def export(directory, records):
    with (directory / "refinement.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            (
                "case",
                "cells",
                "frequency_hz",
                "R_ohm",
                "X_ohm",
                "S_real",
                "S_imag",
                "abs_delta_S_3_to_3_5_ns",
            )
        )
        for name in CASES:
            writer.writerows(rows(name, *records[name]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--gpu", type=int)
    args = parser.parse_args()
    args.directory.mkdir(exist_ok=True, parents=True)
    if args.case:
        n = int(args.case[-1])
        if args.case.startswith("yee"):
            run_fdtd.run(args.directory / args.case, n, args.gpu)
        else:
            run(args.directory / args.case, n, args.case[:-1], args.gpu)
    else:
        export(args.directory, {k: record(args.directory / (k + ".h5"), k) for k in CASES})

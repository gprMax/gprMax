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
from examples.dgtd.dipole.run import impedance, run

CASES = [f"{kind}{level}" for kind in ("line", "volume") for level in range(3)]
CASES += ["yee2", "yee4", "yee5", "yee6"]
FREQUENCIES = np.linspace(2e9, 3e9, 41)


def yee(path, n, gpu):
    """Native Yee volume terminal on a mesh with n cells per millimetre."""

    def point(x, y, z):
        return ((24 + x) * 1e-3, (24 + y) * 1e-3, z * 1e-3)

    scene = g.Scene()
    scene.add(g.Domain(p1=(0.048, 0.048, 0.047)))
    scene.add(g.Discretisation(p1=((1 / n) * 1e-3,) * 3))
    scene.add(g.PMLThickness(thickness=6 * n))
    scene.add(g.SymmetryBoundary(face="z0", type="pec"))
    scene.add(g.TimeWindow(time=4e-9))
    scene.add(g.OMPThreads(4))
    scene.add(g.Box(p1=point(-2, -2, 2), p2=point(2, 2, 25), material_id="pec"))
    scene.add(
        g.Cylinder(
            p1=point(0, 0, 0), p2=point(0, 0, 2), r=0.0005, tag="feed", material_id="free_space"
        )
    )
    scene.add(g.Waveform(wave_type="ricker", amp=0.25, freq=2.5e9, id="pulse"))
    scene.add(g.TransmissionLine(gap="feed", polarisation="z", resistance=25, waveform_id="pulse"))
    g.run(
        scenes=[scene],
        outputfile=path,
        hide_progress_bars=True,
        gpu=[gpu] if gpu is not None else None,
        gpu_precision="double",
        cpu_precision="double",
    )


def record(path, name):
    with h5py.File(path) as h5:
        p = h5["tls/tl1"]
        if name.startswith("yee"):
            t = p["time_current"][:]
            raw = p["Vtotal"][: len(t)]
            # Average two electric samples and double the half-model voltage.
            v = np.r_[0.0, raw[1:] + raw[:-1]]
            vs = 100 * p["Iinc"][: len(t)]
            cells = int(np.prod(h5.attrs["nx_ny_nz"]))
        else:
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
            yee(args.directory / args.case, n, args.gpu)
        else:
            run(args.directory / args.case, n, args.case[:-1], args.gpu)
    else:
        export(args.directory, {k: record(args.directory / (k + ".h5"), k) for k in CASES})

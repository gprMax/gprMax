"""Run independent finite-box checks of the constrained transverse fits."""

import csv
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import cavity, pulse
from .fit import DX, write


def candidates(alternate=False):
    """Prefer joint fits, use planar fits where no joint row count qualifies."""
    results = ({}, {})
    with Path(__file__).with_name("results").joinpath("robust.csv").open() as f:
        for r in csv.DictReader(f):
            if r["success"] != "1" or not all(
                float(r[k]) > 0 for k in ("worst_dB", "worst_fit_dB")
            ):
                continue
            n = int(r["rows"])
            table = np.array([[float(r[f"{c}{j}"]) for c in "CMRB"] for j in range(n)])
            s = tuple(float(r[k]) for k in ("s_tm", "s_te", "s_an"))
            key = int(r["er"]), round(float(r["se"]) * 1000)
            results[int(r["joint"])].setdefault(key, {})[n] = (table, s)
    planar, joint = results
    return {k: v for k, v in planar.items() if k not in joint} if alternate else joint


def stability(folder, gpu, er, se, options):
    dx = DX
    dt = dx / (np.sqrt(3) * cavity.config.c)
    frequency = cavity.config.c / (16 * dx * np.sqrt(er))
    steps = 50_000
    stop = 3.2 / frequency
    release = int(np.ceil(stop / dt)) + 1
    folder.mkdir()
    for n, (table, s) in {0: (None, None), **options}.items():
        print(folder.name, n, flush=True)
        prefix = folder / f"rows{n}"
        scene = cavity._scene(er, se, dx, steps, frequency, stop)
        samples = cavity._solve(scene, prefix, table, steps, 50, er, dx, gpu, release, s)
        path = prefix.with_suffix(".h5")
        report = cavity._summary(path, table, steps, er, se, dt, release, samples)
        if n:
            with cavity.h5py.File(path) as f:
                np.testing.assert_array_equal(f["dgtd/yee_storage/transverse"][:], s)
        yield dict(er=er, se=se, rows=n, steps=steps, dt=dt, **report)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--er", type=int, nargs="+")
    parser.add_argument("--cavity", action="store_true")
    parser.add_argument(
        "--native", action="store_true", help="Mesh the homogeneous subgrid with Gmsh"
    )
    parser.add_argument("--cells", type=int, default=4, choices=[4, 6])
    parser.add_argument("--mm", type=int, nargs="+", default=[2, 3, 4, 6])
    parser.add_argument(
        "--alternate", action="store_true", help="Test remaining planar fits at low loss"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    records = []
    for (er, ms), options in candidates(args.alternate).items():
        if args.er and er not in args.er:
            continue
        if args.cavity:
            folder = args.output / f"e{er}_s{ms}"
            rows = stability(folder, args.gpu, er, ms / 1000, options)
            for row in rows:
                records.append(row)
                write(args.output / "stable.csv", records)
        else:
            for mm in args.mm:
                folder = args.output / f"e{er}_s{ms}_{mm}mm"
                print(folder.name, flush=True)
                dx = mm / 1000
                rows = pulse.compare(
                    folder,
                    args.gpu,
                    er,
                    ms / 1000 * DX / dx,
                    dx,
                    1.5e9,
                    [0, *options],
                    cells=args.cells,
                    candidates=options,
                    native=args.native,
                )
                for row in rows:
                    if not row["rows"]:
                        control = row
                    for metric in ("upstream_residual", "transmission_error"):
                        row[metric + "_gain_dB"] = 20 * np.log10(control[metric] / row[metric])
                    records.append(row)
                write(args.output / "wave.csv", records)


if __name__ == "__main__":
    main()

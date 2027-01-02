"""Evaluate archived row fits on the design set and the separate angular sweep."""

import argparse
import csv
import gzip
from pathlib import Path

import numpy as np

from .fit import DX, cases, holdout, load_maps, write
from .planar import WHITNEY
from .profiles import tables


def score(cache, output):
    output.mkdir(parents=True, exist_ok=True)
    summary = []
    path = output / "reflection.csv.gz"
    with path.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as file:
        import io

        with io.TextIOWrapper(file, newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(
                (
                    "fit",
                    "er",
                    "se",
                    "dx",
                    "rows",
                    "subset",
                    "cpw",
                    "angle",
                    "azimuth",
                    "pol",
                    "whitney_amplitude",
                    "fitted_amplitude",
                    "gain_dB",
                )
            )
            for joint in (False, True):
                family = "joint" if joint else "base"
                for (n, er, se), rows in tables(joint).items():
                    for extra in (False, True):
                        subset = "holdout" if extra else "fit"
                        p = load_maps(cache, int(er), round(se * 1000), extra)
                        w = p.amplitudes(WHITNEY)
                        a = p.amplitudes(rows)
                        gain = 20 * np.log10(w / a)
                        if not np.isfinite(gain).all():
                            raise ArithmeticError("Nonfinite reflection")
                        for i, (_, cpw, theta, phi) in enumerate(holdout() if extra else cases()):
                            for j, pol in enumerate(("TM", "TE")):
                                writer.writerow(
                                    [
                                        family,
                                        er,
                                        se,
                                        DX,
                                        n,
                                        subset,
                                        cpw,
                                        theta,
                                        phi,
                                        pol,
                                        w[i, j],
                                        a[i, j],
                                        gain[i, j],
                                    ]
                                )
                        summary.append(
                            {
                                "fit": family,
                                "er": er,
                                "se": se,
                                "rows": n,
                                "subset": subset,
                                "count": gain.size,
                                "wins": int((gain > 1e-6).sum()),
                                "losses": int((gain < -1e-6).sum()),
                                "median_dB": np.median(gain),
                                "worst_dB": gain.min(),
                                "max_amplitude": a.max(),
                            }
                        )
    write(output / "planar.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    score(args.cache, args.output)

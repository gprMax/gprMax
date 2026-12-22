"""Recheck fitted profiles with the centered modal admittance and new rays."""

import argparse
import csv
import gzip
import io
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import qmc

from .fit import DX
from .ladder import Ladder, filter_ratio
from .planar import WHITNEY, Planar, clock, medium
from .robust import reserved
from .study import cached_maps, design, fresh
from .validate import candidates


def audit():
    """Low-discrepancy sweep in log wavelength, polar angle and azimuth."""
    samples = qmc.Sobol(3, seed=162).random_base2(7)
    return [("audit", 6 * (50 / 6) ** u, 65 * v, 90 * w - 45) for u, v, w in samples]


def evaluate(job):
    cache, er, ms, options = job
    t, gamma = medium(er, ms / 1000, DX)
    records = []
    for label, points in (
        ("design", design()),
        ("fresh", fresh()),
        ("reserved", reserved()),
        ("audit", audit()),
    ):
        data = cached_maps(cache, er, ms, label, points)
        p = Planar(t, gamma, data)
        centered = (data["adm"] * np.cos(p.x[:, 0] / 2)).real
        if not np.all(centered > 0):
            raise ValueError("Expected forward traveling modes")
        # Reweight outgoing and incoming components with the real part of
        # the centered Yee admittance, retaining the common reference plane.
        p.scale = np.sqrt(centered[:, :, None] / centered[:, None, :])
        base = p.amplitudes(WHITNEY)
        for n, (rows, s) in options.items():
            if filter_ratio(t, rows, s) >= 1 or clock(t, gamma, rows)[0] != p.n:
                raise ValueError("Candidate changes filter or subcycle branch")
            model = Ladder(p, points, n)
            x = np.r_[rows[:, 0] - model.geometric[:, 0], rows[:-1, 3] - 1, s]
            amplitude = np.sqrt(model.power(x)[0])
            gain = 20 * np.log10(base / amplitude)
            if not np.isfinite(gain).all():
                raise ValueError("Nonfinite modal amplitude")
            for i, (_, cpw, theta, phi) in enumerate(points):
                for j, pol in enumerate(("TM", "TE")):
                    records.append(
                        (
                            er,
                            ms / 1000,
                            n,
                            label,
                            cpw,
                            theta,
                            phi,
                            pol,
                            base[i, j],
                            amplitude[i, j],
                            gain[i, j],
                        )
                    )
    print(er, ms, "verified", flush=True)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    args.output.mkdir(exist_ok=True, parents=True)
    jobs = [
        (args.cache, er, ms, opt) for (er, ms), opt in (candidates() | candidates(True)).items()
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        groups = pool.map(evaluate, jobs)

        with (
            (args.output / "centered.csv.gz").open("wb") as raw,
            gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as binary,
            io.TextIOWrapper(binary, newline="") as stream,
        ):
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(
                (
                    "er",
                    "se",
                    "rows",
                    "subset",
                    "cpw",
                    "theta",
                    "phi",
                    "pol",
                    "whitney",
                    "amplitude",
                    "gain_dB",
                )
            )
            for records in groups:
                writer.writerows(records)


if __name__ == "__main__":
    main()

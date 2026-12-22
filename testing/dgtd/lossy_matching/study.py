"""Compare electric ladders with and without the reciprocal angular correction."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from .fit import DX, EPS, cases, holdout, margins, write
from .ladder import Ladder, filter_ratio, fit
from .planar import WHITNEY, Planar, maps, medium


def design():
    return (
        list(cases())
        + list(holdout())
        + [
            ("short", cpw, theta, phi)
            for cpw, (theta, phi) in product(
                (6, 7), [(0, 0), (20, 0), (35, 45), (45, 0), (55, 45), (60, 0)]
            )
        ]
    )


def fresh():
    return [
        ("new", cpw, theta, phi)
        for cpw, (theta, phi) in product(
            (6.5, 7.5, 8.5, 11, 15, 24, 40),
            [
                (0, 0),
                (12, 31),
                (26, -4),
                (33, 28),
                (37, 0),
                (39, 0),
                (44, 22),
                (47, 43),
                (51, 36),
                (56, -12),
                (61, 15),
            ],
        )
    ]


def cached_maps(cache, er, ms, name, points):
    path = cache / f"{name}_{er}_{ms}.npz"
    if not path.exists():
        np.savez(path, **maps(er, ms / 1000, DX, points))
    with np.load(path) as data:
        return dict(data)


def describe(er, ms, trial, result, test, validation, **variant):
    """Report pointwise relative amplitudes on the separate evaluation rays."""
    p, n = trial.p, trial.n
    rows, s = trial.unpack(result.x)
    ratio = filter_ratio(p.t, rows, s)
    if ratio >= 1 or min(margins(rows, p.t)) <= 0 or rows.min() <= 0:
        raise ArithmeticError("Invalid mass, slow block or changed exchange ramp")
    fitted = Ladder(test, validation, n, trial.transverse)
    gain = 20 * np.log10(test.amplitudes(WHITNEY) / np.sqrt(fitted.power(result.x)[0]))
    train = 20 * np.log10(p.amplitudes(WHITNEY) / np.sqrt(trial.power(result.x)[0]))
    normal = np.array([theta == 0 for _, _, theta, _ in validation])
    short = np.array([cpw <= 10 for _, cpw, _, _ in validation])
    return dict(
        er=er,
        se=ms / 1000,
        rows=n,
        **variant,
        success=int(result.success),
        iterations=result.nit,
        filter_ratio=ratio,
        worst_fit_dB=train.min(),
        wins=int((gain > 1e-6).sum()),
        losses=int((gain < -1e-6).sum()),
        median_dB=np.median(gain),
        worst_dB=gain.min(),
        normal_dB=np.median(gain[normal]),
        TM_dB=np.median(gain[~normal, 0]),
        TE_dB=np.median(gain[~normal, 1]),
        short_dB=np.median(gain[short]),
        s_tm=s[0],
        s_te=s[1],
        s_an=s[2],
        **{f"{c}{j}": r[i] for j, r in enumerate(rows) for i, c in enumerate("CMRB")},
    )


def experiment(job):
    cache, er, ms = job
    sample = design()
    validation = fresh()
    units = medium(er, ms / 1000, DX)
    p = Planar(*units, cached_maps(cache, er, ms, "design", sample))
    test = Planar(*units, cached_maps(cache, er, ms, "fresh", validation))
    records = []
    for n, angular in product((3, 4), (False, True)):
        trial = Ladder(p, sample, n, angular)
        result = fit(trial, sample)
        records.append(describe(er, ms, trial, result, test, validation, angular=int(angular)))
    print(er, ms, "complete", flush=True)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).parent / "results" / "ladder.csv"
    )
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(args.workers) as pool:
        groups = pool.map(experiment, product([args.cache], EPS, (1, 10, 50, 100)))
        write(args.output, [row for group in groups for row in group])

"""Fit positive electric masses at each material point and evaluate unseen rays."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from .planar import WHITNEY, Planar, cases, maps, medium

EPS = (4, 9, 16, 20, 6, 12, 3, 2)
MS = (0, 1, 5, 10, 25, 50, 100, 200)
DX = 0.003


def holdout():
    for cpw, (angle, phi) in product(
        [9, 14, 22, 38], [(0, 0), (13, -22), (27, 36), (38, 0), (49, 40), (57, -10), (63, 24)]
    ):
        yield "holdout", cpw, angle, phi


def margins(rows, t):
    """Smallest slow-block Schur margins at the planar transverse band edge."""
    k = 4 / t**2
    d = k - 10
    tail = 2 / (d + np.sqrt(d * d - 4))
    c, m, r, b = np.vstack([rows, np.ones(4)]).T
    h = k * m - 8 * b - np.r_[1 / c[1:], 1] - np.r_[0, 1 / c[1:]]
    e = k * c[1:] - 8 * r[1:] - 1 / m[1:] - 1 / m[:-1]

    def minimum(diag, off):
        diag[-1] -= tail
        return np.linalg.eigvalsh(np.diag(diag) + np.diag(off, 1) + np.diag(off, -1))[0]

    return minimum(h, 1 / c[1:]), minimum(e, 1 / m[1:-1])


def fit(p, n, gram=None):
    """Keep geometric H storage and the total normal electric stiffness fixed."""
    w = np.ones((n, 4))
    w[0] = WHITNEY[0]
    base = p.amplitudes(WHITNEY)

    def unpack(x):
        rows = w.copy()
        delta = x[:-2].reshape(n - 1, 2)
        rows[:, [0, 3]] += np.vstack([delta, -delta.sum(axis=0)])
        rows[0, 0] += x[-2]
        return rows

    def finite(rows):
        if gram is None:
            return np.empty(0)
        x = np.r_[1, (rows - w)[:, [0, 3]].ravel()]
        return (x @ gram[..., : len(x), : len(x)] @ x).ravel()

    def objective(x):
        rows = unpack(x)
        power = p.amplitudes(rows) ** 2
        pulse = finite(rows)
        score = pulse.mean() + 20 * np.maximum(pulse - 0.9, 0).sum() ** 2 if pulse.size else 0
        return (
            score
            + (power / (base**2 + 1e-6)).mean()
            + np.sum((rows - w) ** 2)
            + 10 * x[-2] ** 2
            - x[-1]
        )

    def guard(x):
        # Maximise the worst fractional power reduction as well as the mean.
        rows = unpack(x)
        return np.r_[
            (1 - x[-1] - (p.amplitudes(rows) / base) ** 2).ravel(), 1 - x[-1] - finite(rows)
        ]

    result = minimize(
        objective,
        np.zeros(2 * n),
        method="SLSQP",
        bounds=[(-0.1, 0.1)] * (2 * n - 2) + [(-0.025, 0.025), (0, 1)],
        constraints={"type": "ineq", "fun": guard},
        options={"ftol": 1e-10, "maxiter": 100},
    )
    rows = unpack(result.x)
    if rows.min() <= 0 or min(margins(rows, p.t)) <= 0:
        raise ArithmeticError("Invalid mass or slow block")
    if gram is not None and not result.success:
        refined = minimize(
            lambda y: objective(y * 0.01),
            result.x * 100,
            method="SLSQP",
            bounds=[(-10.0, 10.0)] * (2 * n - 2) + [(-2.5, 2.5), (0, 100)],
            constraints={"type": "ineq", "fun": lambda y: guard(y * 0.01)},
            options={"ftol": 1e-9, "maxiter": 100},
        )
        if refined.success:
            rows = unpack(refined.x * 0.01)
            return rows, True, result.nit + refined.nit
    return rows, result.success, result.nit


def load_maps(cache, er, ms, extra):
    path = cache / f"{'extra' if extra else 'maps'}_{er}_{ms}.npz"
    if not path.exists():
        points = list(holdout() if extra else cases())
        np.savez(path, **maps(er, ms / 1000, DX, points))
    with np.load(path) as f:
        return Planar(*medium(er, ms / 1000, DX), f)


def run(job):
    cache, er, ms, gram = job
    p = load_maps(cache, er, ms, False)
    table = []
    for n in (3, 4):
        rows, success, nit = fit(p, n, gram)
        table.append(
            dict(
                er=er,
                se=ms / 1000,
                n=n,
                converged=int(success),
                iterations=nit,
                **dict(zip(("margin_h", "margin_e"), margins(rows, p.t))),
                **{f"{key}{i}": r[j] for i, r in enumerate(rows) for j, key in enumerate("CMRB")},
            )
        )
    print(er, ms, "fit complete", flush=True)
    return table


def write(path, records):
    fields = list(dict.fromkeys(k for r in records for k in r))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--joint", action="store_true", help="Also fit the two finite-box probe signals"
    )
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    args.output.mkdir(exist_ok=True, parents=True)
    if args.joint:
        from .sensitivity import residual_gram

        grams = {e: residual_gram(args.cache, e) for e in (2, 3, 4, 6)}
    else:
        grams = dict.fromkeys(EPS)
    jobs = [(args.cache, e, ms, gram) for e, gram in grams.items() for ms in MS]
    with ProcessPoolExecutor(args.workers) as pool:
        tables = list(pool.map(run, jobs))
        write(
            args.output / ("joint.csv" if args.joint else "weights.csv"),
            [r for table in tables for r in table],
        )


if __name__ == "__main__":
    main()

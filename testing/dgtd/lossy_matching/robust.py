"""Check a worst-case constrained fit on a third set of previously unused angles."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from .fit import DX, EPS, write
from .ladder import Ladder, robust
from .planar import Planar, medium
from .sensitivity import residual_gram
from .study import cached_maps, describe, design, fresh


def reserved():
    return [
        ("reserved", cpw, t, a)
        for cpw, (t, a) in product(
            (6.25, 7.25, 9.25, 10.75, 12.5, 17, 21, 30, 45),
            [
                (0, 0),
                (12, 28),
                (26, 13),
                (35, 36),
                (38, 0),
                (39.5, 0),
                (42.5, 12),
                (46, 35),
                (48, -44),
                (49.5, 38),
                (53, -18),
                (59, 42),
                (62, 0),
            ],
        )
    ]


def evaluate(cache, er, ms, gram):
    a, b = (
        cached_maps(cache, er, ms, name, points)
        for name, points in (("design", design()), ("fresh", fresh()))
    )
    units = medium(er, ms / 1000, DX)
    p = Planar(*units, {k: np.concatenate([a[k], b[k]]) for k in a})
    validation = reserved()
    test = Planar(*units, cached_maps(cache, er, ms, "reserved", validation))
    pts = design() + fresh()
    records = []
    for n in (3, 4):
        for joint in [True, False] if gram is not None else [False]:
            model = Ladder(p, pts, n)
            fit = robust(model, pts, gram if joint else None)
            records.append(describe(er, ms, model, fit, test, validation, joint=int(joint)))
    print(er, ms, "done", flush=True)
    return records


def material(job):
    """Reuse the same pulse linearization for all losses at one permittivity."""
    cache, er = job
    gram = residual_gram(cache, er, angular=True) if er in (2, 3, 4, 6) else None
    return [r for ms in (1, 10, 50, 100) for r in evaluate(cache, er, ms, gram)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).parent / "results" / "robust.csv"
    )
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(args.workers) as pool:
        result = pool.map(material, product([args.cache], EPS))
        write(args.output, [r for g in result for r in g])

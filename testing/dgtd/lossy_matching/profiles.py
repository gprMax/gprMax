"""Force one research candidate without changing automatic production selection."""

import csv
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np

from gprMax.dgtd import coupling, matching


@contextmanager
def use_profile(rows, transverse=None):
    """Compare the same medium and footprint with exactly one selected table."""

    def select(requested, integrator, cubic, courant, medium, **kwargs):
        if requested != "auto" or not cubic or not np.isclose(courant, 1, rtol=1e-12, atol=0):
            raise ValueError("The material sweep needs auto at full cubic Courant")
        profile = (
            matching.WHITNEY
            if rows is None
            else matching.MatchingProfile(f"material-{len(rows)}", rows, transverse=transverse)
        )
        return (profile,), "forced material sweep"

    with patch.object(coupling, "matching_candidates", select):
        yield


@lru_cache
def tables(joint=False):
    with (
        Path(__file__)
        .with_name("results")
        .joinpath("joint.csv" if joint else "weights.csv")
        .open() as f
    ):
        return {
            (int(r["n"]), float(r["er"]), float(r["se"])): np.array(
                [[float(r[f"{c}{i}"]) for c in "CMRB"] for i in range(int(r["n"]))]
            )
            for r in csv.DictReader(f)
        }


def weights(n, er, se, dx, joint=False):
    if not n:
        return None
    # At fixed permittivity material similarity is in sigma*dx.
    candidates = {s: r for (count, e, s), r in tables(joint).items() if count == n and e == er}
    scaled = se * dx / 0.003
    for conductivity, rows in candidates.items():
        if np.isclose(scaled, conductivity, rtol=1e-12, atol=0):
            return rows
    if not candidates or scaled < 0 or scaled > max(candidates):
        raise ValueError("Material outside the research grid")
    lo = max(s for s in candidates if s <= scaled)
    hi = min(s for s in candidates if s >= scaled)
    f = (scaled - lo) / (hi - lo)
    return (1 - f) * candidates[lo] + f * candidates[hi]

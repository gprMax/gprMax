"""Measure fixed-clock OpenMP LTS-AB3 costs and analytic vacuum cavity errors."""

import csv
import sys
from functools import partial

import numpy as np

from gprMax.dgtd.hp import configure
from gprMax.dgtd.lts import ab_step_limits
from gprMax.dgtd.user_objects import _DegreePolicy
from testing.dgtd.hp_refinement.lts.optimized_lts import _advance, _operator
from testing.dgtd.hp_refinement.volume.run import evaluate

LEVELS = 4
TICKS = 2 ** (LEVELS - 1)
REPEATS = 3
# Cells per edge of the graded grid, highest available field order.
SMALL = [(6, 2), (4, 3), (3, 3), (3, 4), (2, 3), (2, 4), (2, 5), (2, 6)]
MEDIUM = [(5, 2), (4, 3), (3, 3), (3, 4), (2, 4), (2, 5), (2, 6)]
LARGE = [(8, 2), (4, 4), (3, 3), (3, 4), (3, 5), (2, 5), (2, 6)]
SWEEPS = [(3, 4, SMALL), (1, 4, SMALL), (2, 2, MEDIUM), (1, 2, LARGE)]


def compare(m, grade, cases):
    """Measure TM(m,1,0) error and stepping time, with the first grid setting the clock."""
    quarter_period = 1 / (2 * np.sqrt(m * m + 1))
    for n, ceiling in cases:
        op = _operator(n, ceiling, LEVELS, grade=grade)
        op.spec.courant = 0.25
        op.spec.hp_refinement = None
        configure(op, [])
        op.dt_limits = op.element_step_limits()
        limits = ab_step_limits(op, [])
        if (n, ceiling) == cases[0]:
            windows = int(np.ceil(quarter_period / (TICKS * limits.min())))
            sync = quarter_period / windows
            fine = sync / TICKS
        ratio = limits.min() / fine
        # Only demote cells violating the reference fine clock. This is a
        # test of clock feasibility, with no pilot-driven error prediction.
        orders = np.full(op.k, ceiling, dtype=np.int32)
        while (limits < fine).any():
            failing = limits < fine
            if np.any(orders[failing] == 1):
                raise ValueError("No admissible degree on this candidate mesh")
            orders[failing] -= 1
            op.spec.hp_refinement = _DegreePolicy(orders=orders)
            configure(op, [])
            limits = ab_step_limits(op, [])
        # evaluate() uses dt_limit to count output intervals. _advance()
        # checks each actual stride against its own AB3 stability limit.
        op.dt_limit = sync
        advance = partial(
            _advance, limits=limits, m=m, cuda=False, repeats=REPEATS, factor=1
        )
        result = evaluate(op, n, "fixed", 1, advance=advance, m=m)
        assert result["steps"] == windows and result["fine_dt"] == fine
        yield dict(
            grade=grade,
            mode=f"TM{m}10",
            n=n,
            ceiling=ceiling,
            cells=op.k,
            **{f"P{p}": int((orders == p).sum()) for p in range(1, 7)},
            uniform_fine_limit_ratio=ratio,
            sync_dt=sync,
            **{
                k: result[k]
                for k in (
                    "steps",
                    "fine_dt",
                    "stride1",
                    "stride2",
                    "stride4",
                    "stride8",
                    "active_dofs",
                    "field_error",
                    "probe_error",
                    "loop_ms",
                    "loop_min_ms",
                    "loop_max_ms",
                    "repeats",
                )
            },
        )


if __name__ == "__main__":
    writer = None
    for mode, grading, cases in SWEEPS:
        for row in compare(mode, grading, cases):
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            sys.stdout.flush()

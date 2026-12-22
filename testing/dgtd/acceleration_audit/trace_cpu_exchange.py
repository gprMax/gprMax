"""Count OpenMP backend matrix products and Yee transfers in the 32-step coupled test.

The regression fixture uses a native network on a P2 LTS-Verlet subgrid.
Product output bytes estimate cumulative temporary array traffic.
"""

import sys
import tempfile
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from gprMax.dgtd.backends import OpenMP
from tests.dgtd.test_dgtd_api import _run_coupled


def main():
    operations = Counter()
    allocate = Counter()
    matvec = OpenMP.matrix
    transfer = OpenMP.fields

    def count_matvec(matrix, src, dst, bias=None):
        key = Path(sys._getframe(1).f_code.co_filename).name
        product = matvec(matrix, src, dst, bias=bias)

        def multiply():
            operations[key] += 1
            allocate[key] += dst.nbytes
            product()

        return multiply

    def count_transfer(*args, **kwargs):
        copy = transfer(*args, **kwargs)

        def exchange():
            operations["Yee transfers"] += 1
            copy()

        return exchange

    with (
        tempfile.TemporaryDirectory(prefix="dgtd_cpu_exchange_") as work,
        patch.object(OpenMP, "matrix", staticmethod(count_matvec)),
        patch.object(OpenMP, "fields", staticmethod(count_transfer)),
    ):
        work = Path(work)
        traces = _run_coupled(work, "network", method="lts-verlet")
        assert all(np.isfinite(trace).all() for trace in traces)
        with h5py.File(work / "cpu_double.h5") as h:
            info = h["dgtd"].attrs
            print(
                "Tetrahedra", info["tetrahedra"],
                "substeps per half step", info["substeps_per_half_step"],
            )
        print("Calls, grouped by the file that bound each product", operations)
        print("Cumulative bytes in product outputs", allocate)
        print("Total products", sum(operations.values()) - operations["Yee transfers"])
        print("Cumulative output bytes", sum(allocate.values()))


if __name__ == "__main__":
    main()

"""Compare the DGTD far-field evaluator's default and four-thread execution.

Run from this checkout with the gprMax Cython extensions installed.
Synthetic tangential currents isolate quadrature from setup, I/O and stepping.
"""

import inspect
import sys
import time
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from gprMax.dgtd.native_ntff import evaluate_love_currents, spherical_directions
from gprMax.ntff.equivalent_currents import (
    EquivalentCurrentPhasors,
    _evaluate_equivalent_current_cython as cy,
)


def main():
    print("cython kernel", cy, "signature", inspect.signature(evaluate_love_currents))
    if cy is None:
        raise RuntimeError("Build gprMax.cython.ntff before testing OpenMP")
    rng = np.random.default_rng(9667)
    n = 8192
    freq = np.linspace(8e9, 12e9, 5)
    p = rng.normal(size=(n, 3))
    p /= np.linalg.norm(p, axis=1)[:, None]

    def current():
        z = rng.standard_normal((len(freq), n, 3)) + 1j * rng.standard_normal((len(freq), n, 3))
        return np.cross(p, z)

    r = 0.05
    currents = EquivalentCurrentPhasors(
        r * p, p, np.full(n, 4 * np.pi * r**2 / n), current(), current()
    )
    dirs = spherical_directions(np.arange(181, dtype=float), np.zeros(181), degrees=True)

    def evaluate(threads=None):
        args = {} if threads is None else dict(nthreads=threads)
        return evaluate_love_currents(
            currents,
            freq,
            dirs,
            origin=np.zeros(3),
            wave_speed=299792458.0,
            impedance=376.73,
            **args,
        )

    ref = evaluate()
    assert np.isfinite(ref).all()
    np.testing.assert_array_equal(ref, evaluate(4))
    timings = {None: [], 4: []}
    for i in range(5):
        for nt in [None, 4] if i % 2 == 0 else [4, None]:
            t = time.perf_counter()
            a = evaluate(nt)
            timings[nt].append(time.perf_counter() - t)
            np.testing.assert_array_equal(a, ref)
            assert a.tobytes() == ref.tobytes()
    for nt, times in timings.items():
        print(
            f'{nt or "default"} median {np.median(times)*1000:.2f} ms, samples {np.round(np.multiply(times,1000),2)}'
        )
    print(
        "ratio",
        np.median(timings[None]) / np.median(timings[4]),
        "all timed outputs bitwise equal",
        "shape",
        ref.shape,
        "finite",
        np.isfinite(a).all(),
    )


if __name__ == "__main__":
    main()

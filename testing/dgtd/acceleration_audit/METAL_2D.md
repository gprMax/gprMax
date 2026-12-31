# Triangular DGTD on Apple Silicon

These measurements compare the Metal solver on `dgtd_2d` at `62925a7a` with the
optimized implementation on an Apple M1 Max, macOS 15.6.1, Python 3.12.7.
Both versions used single precision on the same GPU. The reference used
double precision on OpenMP with two threads. CUDA was unavailable on this host.

## Timing

Each entry is the median of three runs in seconds. The standalone timer is
the HDF5 `/dgtd` attribute `time_loop_seconds`. The subgrid timer is
`Solver.solvetime` for the whole Yee and DGTD loop. Wall time includes model
setup, meshing, refinement, shader setup and output. Speedup divides the
original loop time by the optimized loop time.

| Case | Original loop | Optimized loop | Speedup | Original wall | Optimized wall |
| --- | ---: | ---: | ---: | ---: | ---: |
| TM subgrid, internal line source and probe | 2.942 | 0.242 | 12.15× | 3.388 | 0.707 |

The internal line case is the
2.5 ns, 102-triangle `_run` fixture in `tests/dgtd/test_coupling2d.py`
with `mode="TM", axis="z", native=True, local=True, metal=True`. Its original
loop waited for host uploads at every active shear. That cost depends on
where the source is defined. A small Yee-driven subgrid can still be faster
on the CPU.

## Reproduction

From an installation with the DGTD, Metal and test dependencies, run

```sh
python -m pytest -q tests/dgtd/*2d*.py tests/dgtd/test_metal_observations.py
```

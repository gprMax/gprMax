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
| TM cylinder, standalone | 4.086 | 2.870 | 1.42× | 7.483 | 5.292 |
| TE cylinder, standalone | 4.177 | 2.799 | 1.49× | 7.531 | 5.225 |
| TM cylinder, Yee subgrid | 0.602 | 0.391 | 1.54× | 1.081 | 0.883 |
| TE cylinder, Yee subgrid | 0.653 | 0.436 | 1.50× | 1.132 | 0.927 |
| TM subgrid, internal line source and probe | 2.942 | 0.242 | 12.15× | 3.388 | 0.707 |

The cylinder example uses a 4.6 ns window. The standalone mesh had 2,366
P3 Q3 triangles with refinement and LTS-AB3. The 5 mm Yee model contained
220 P2 Q2 triangles with LTS-Verlet. The internal line case is the
2.5 ns, 102-triangle `_run` fixture in `tests/dgtd/test_coupling2d.py`
with `mode="TM", axis="z", native=True, local=True, metal=True`. Its original
loop waited for host uploads at every active shear. That cost depends on
where the source is defined. A small Yee-driven subgrid can still be faster
on the CPU.

## Accuracy

For each simulation, the mesh hash and receiver time axis matched between
Metal and OpenMP. The table divides the L2 norm of each difference by the
OpenMP reference norm, with no amplitude or phase fitting. The echo subtracts the
background interpolated onto the target's sample times. The final-field
comparison uses the complete interleaved array at the last sample, when the
pulse has largely left the domain.

| Cylinder | Receiver | Background-subtracted echo | Final fields |
| --- | ---: | ---: | ---: |
| TM, standalone | 1.28e-6 | 5.24e-6 | 6.32e-5 |
| TE, standalone | 7.48e-7 | 5.84e-6 | 1.95e-4 |
| TM, Yee subgrid | 9.65e-7 | 3.76e-6 | — |
| TE, Yee subgrid | 1.05e-6 | 6.26e-6 | — |

All four receiver and echo peaks occurred at the same sample on both
backends. The standalone final-field errors on the original Metal branch
were 5.46e-5 for TM and 1.88e-4 for TE. Sparse reductions change the
floating-point addition order. Use double precision for sensitive late-time
comparisons.

## Reproduction

From an installation with the DGTD, Metal and test dependencies, run

```sh
python -m pytest -q tests/dgtd/*2d*.py tests/dgtd/test_metal_observations.py
```

To reproduce the cylinder runs, request double precision explicitly for
the CPU Yee host. From the repository root, use

```python
from pathlib import Path

import gprMax as g
from examples.dgtd.buried_cylinder.dgtd_cylinder_2d import scene

for backend in ("cpu", "metal"):
    folder = Path("cylinder_" + backend)
    folder.mkdir(exist_ok=True)
    options = {"metal": True, "gpu_precision": "single"} if backend == "metal" else {}
    for solver in ("dgtd", "subgrid"):
        for mode in ("TM", "TE"):
            for target in (1, 0):
                g.run(
                    scenes=[scene(solver, mode, target=target)],
                    outputfile=folder / f"{solver}_{mode}_{target}",
                    cpu_precision="double",
                    hide_progress_bars=True,
                    **options,
                )
```

Compare the same solver, mode and target flag across the two output
directories. Use `rxs/rx1/Ez` for TM and
`rxs/rx1/Hz` for TE. Construct sample times from `SampleInterval` and
`TimeSampleOffset` on the receiver dataset.

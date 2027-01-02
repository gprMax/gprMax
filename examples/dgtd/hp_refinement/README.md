# Joint mesh and field order refinement

In the recorded three-target GPR run, the solve took **77.47 s with hp refinement** and
**138.80 s with mesh refinement alone** on a TITAN RTX. Both times
include the pilot, mesh generation, setup, time loop and output.
The full receiver traces differ by **0.00484%** in relative L².

![P2 and mixed-order meshes, receiver traces and elapsed times for the 54 ns run](results/silhouettes/extended_54.png)

## Run the comparison

From the repository root, use a build of gprMax with the DGTD extensions,
Gmsh, SciPy, h5py and Matplotlib. Omit `--gpu 0` for OpenMP or replace it
with `--metal` for Metal. Add `--output path` to choose a separate directory
for each backend. Run these examples in a single process.

Start with the smaller buried-pipe comparison on CPU.

```console
python -m examples.dgtd.hp_refinement.run --case pipe --calibration refresh
```

In `runs/dgtd_hp_refinement/`, compare `pipe_mesh.h5` with
`pipe_joint.h5`. The script checks the reference mesh hash, output interval,
fine step and sample count for each pair of runs. It repeats the comparison
without the pipe and writes the background-subtracted traces to `echo.csv`.
Check `comparison.echo_relative_l2` in `summary.json` for their relative
difference. The [HDF5 walkthrough](../../../docs/source/DGTD_refinement.rst#read-the-refinement-report)
shows how to find the selected orders or the reason for keeping the reference.

For the longer three-target timing comparison, run

```console
python -m examples.dgtd.hp_refinement.run --case runtime --extended --window-ns 54 --gpu 0 --calibration refresh
```

A 600 MHz Ricker pulse illuminates three idealised PEC silhouettes buried
in lossy soil in a 180 × 90 cm box. The antenna and burial depths stay fixed
when the box expands. The closed PEC boundaries reflect waves back into
the domain, so the long recording measures sustained stepping cost.
The [shorter echo comparison](#background-subtracted-echoes) isolates the
target response.

| [54 ns recording](results/silhouettes/extended_54.json) | Triangles | Time loop | Setup and I/O | Total |
|---|---:|---:|---:|---:|
| Mesh only | 19,914 | 117.95 s | 20.84 s | 138.80 s |
| Joint hp | 4,600 | 35.84 s | 41.64 s | 77.47 s |

The joint mesh has 2,608 P2, 1,128 P3 and 864 P4 triangles. Of the P4
triangles, 69 are in air and 795 are in soil. Both runs recorded 24,382
samples at 2.21484 ps intervals and used a 0.27685 ps fine step. The time
loop took 69.6% less time and the complete simulation took 44.2% less.
With the same setup and roughly constant cost per sample, the extra setup
would pay for itself at about 13.7 ns.

## Use the same planner in your scene

```python
import gprMax as g

solver = g.DGTDSolver(
    field_order=2,
    time_integrator="lts-ab3",
    mesh_refinement=g.DGTDMeshRefinement(
        pilot_preset="fine",
        hp_refinement=True,
    ),
)
```

Use `hp_refinement=False` or leave it out for mesh refinement alone.
`True` uses the same P4 ceiling in 2D TM, 2D TE and 3D. For a different
ceiling, pass a policy such as `hp_refinement=g.DGTDHPRefinement(max_order=3)`.

The mesh pilot measures field smoothness. The planner also checks
material boundaries, geometry and the source and receiver stencils.
It tries larger elements where both checks allow them, groups
promotions, and checks resolution and stability on the resulting mesh.
A P4 patch can meet P2 directly. The planner compares feasible schedules
on the current backend and keeps the reference when no candidate earns
a saving. The choice and timings can vary with hardware and load.
Use `--calibration off` for selection by estimated work alone. It preserves the mesh-only synchronization interval and fine
step while allowing individual elements to change local step tiers.

The [refinement guide](../../../docs/source/DGTD_refinement.rst#joint-mesh-and-field-order-refinement)
explains the cost model and the HDF5 diagnostics. The
[TE, TM and tetrahedral controls](../../../testing/dgtd/hp_refinement/joint/)
separate changes in connectivity from changes in field order.

## Comparing P3 through P6

```console
python -m examples.dgtd.hp_refinement.run --case orders --gpu 0
```

The 240 × 120 cm box gives higher degrees room to form patches. Each
search starts from the same P2 reference, uses an `extra_fine` pilot and
allows a size multiplier of 6.1. This experiment retries a failed local
wavelength check once. The panels show the **trial meshes** from the
widest search, coloured by field degree with the coolwarm palette. The
table and timing bars describe the **selected solves**.

![P3 through P6 trial meshes, elapsed times and selected orders](results/silhouettes/orders.png)

| [27 ns search](results/silhouettes/orders.json) | Highest order used | Triangles | Time loop | Total | Relative L² of Ez |
|---|---:|---:|---:|---:|---:|
| Mesh only | P2 | 35,987 | 86.51 s | 140.85 s | — |
| P3 cap | P3 | 12,257 | 51.55 s | 125.71 s | 0.00318% |
| P4 cap | P4 | 6,813 | 33.91 s | **116.67 s** | 0.00350% |
| P5 cap | P5 | 6,247 | 20.39 s | 126.62 s | 0.00393% |
| P6 cap | P5 | 6,247 | 19.42 s | 149.64 s | 0.00393% |

The P4 cap gave the shortest total time. All five runs kept 17,096
samples at 1.57941 ps intervals. In the P5 trial, the median triangle
area in soil rose from 884 mm² at P4 to 1,911 mm² at P5. The P6 trial
used 6,183 triangles, including 37 P6 cells in nine connected soil
patches. The planner timed the P5 mesh faster. Both wider searches
therefore solved on the same P5 mesh and their loop times differ by
run-to-run variation.

## Tetrahedral cavity

```console
python -m examples.dgtd.hp_refinement.run --case volume --calibration refresh
python -m examples.dgtd.hp_refinement.run --case volume --calibration refresh --gpu 0 --output runs/dgtd_hp_volume_cuda
```

The 100 mm air cavity has a point source and three receivers. The
diagonal plane x = y cuts the tetrahedra through the source and the
first receiver. The plot colours each intersected cell by its degree.
The counts cover the full volume.

![OpenMP tetrahedral meshes, first receiver and elapsed times](results/volume.png)

Both backends started from 44,054 P2 tetrahedra. They tested the same
two proposals and kept 825 samples at 0.764563 ps with a 0.095570 ps
fine step. Their measured step costs favoured different meshes.

| Backend | P2 / P3 / P4 cells | Loop, s | Total, s | Largest Ez difference | Rx1 vector E |
|---|---:|---:|---:|---:|---:|
| [Two OpenMP threads](results/volume.json) | 19,434 / 1,841 / 84 | 963.76 → 224.53 | 1,036.38 → 333.05 | 0.801% | 0.0503% |
| [CUDA](results/volume_cuda.json) | 20,182 / 2,336 / 0 | 6.01 → 3.90 | 45.24 → 65.72 | 0.793% | 0.0521% |

The table reports one complete run per backend on a shared workstation.
The OpenMP loop speedup varied with machine load. In
[six alternating timing checks](../../../testing/dgtd/hp_refinement/joint/#repeated-step-timings)
the median paired P4 stepping speedup was **1.92×**, compared with
4.29× in the complete run above. The CUDA checks favoured P3 by a
small margin. In the [CUDA run](results/volume_cuda.png) the short
recording ended before stepping savings could repay setup.
The [lossy dielectric check](../../../testing/dgtd/hp_refinement/joint/#lossy-dielectric-check)
repeats the 3D comparison in soil and across a soil–air interface.

## Background-subtracted echoes

```console
python -m examples.dgtd.hp_refinement.run --case silhouettes --gpu 0
python -m examples.dgtd.hp_refinement.run --case pipe --calibration refresh
```

Each comparison runs both the target and the background with each
method. The script interpolates the background onto the target clock
within their common time span and subtracts it. Times cover both shots.

| Model and backend | Mesh-only total | Joint total | Relative L² of echo |
|---|---:|---:|---:|
| [Three silhouettes, CUDA](results/silhouettes/echo.json) | 42.61 s | 57.51 s | 0.00906% |
| [Pipe, two OpenMP threads](results/openmp.json) | 189.50 s | 130.15 s | 0.01118% |
| [Pipe, CUDA](results/cuda.json) | 23.65 s | 35.23 s | 0.00203% |

The [three-target echo](results/silhouettes/echo.png) peaks at 3.558 ns
in both runs. The [pipe plot](results/comparison.png) shows the smaller
32 × 26 cm tutorial with a 1.5 GHz pulse.

## Reading the results

Each run writes HDF5 data, `summary.json` and `comparison.png` under
`runs/dgtd_hp_<case>`. The default pipe case uses `runs/dgtd_hp_refinement`.
Echo comparisons also write `echo.csv`. The driver checks the mesh-only
reference hash, backend, time steps and trace lengths before comparing
each pair. Errors are differences from the mesh-only solution, with no
claim of an exact reference. Timings exclude plotting and depend on
hardware, device load and calibration cache state. The solver times
stepping when choosing the mesh. The end-to-end bars include the
cost of exploring candidates that lost.

The linked JSON files accompany these figures. Earlier window, retry and
cache experiments in `results/` used previous planner versions.

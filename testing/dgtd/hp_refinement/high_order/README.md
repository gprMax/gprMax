# High polynomial orders in smooth DGTD regions

This historical study uses the [private study controls](../controls.py). For production see [joint mesh and field order refinement](../../../../docs/source/DGTD_refinement.rst#joint-mesh-and-field-order-refinement).

For a smooth wave on this graded mesh, place the highest order on the larger cells first. Small cells already sample the wave over a shorter distance. Raising their degree can set a much smaller time step for the whole mesh. Keep a lower-order uniform run as a control. At a modest error target it can be the fastest option.

```python
from gprMax.dgtd.user_objects import _DegreePolicy
from testing.dgtd.hp_refinement.controls import OrderSolver

solver = OrderSolver(
    field_order=6,
    hp_refinement=_DegreePolicy(
        min_order=5,
        refine_fraction=1/3,
        pilot=False,
    ),
)
```

This example ranks cells by optical size in an already smooth region. Leave the pilot enabled when the regularity is unknown. Use the h pilot for corners, thin features and strong local field variation. The choice of a P5 floor in this experiment targets small errors in a smooth mode. The automatic floor remains P2 for field orders three through six.

## Accuracy at a fixed time

[The tetrahedral benchmark](../volume/run.py) propagates a unit-speed TM110 mode of a graded PEC cube to one quarter period. Its initial electric field is the mass projection of the analytical mode. The error is the relative physical L2 norm over all six components at the same physical time. Volume quadrature uses at least degree 12, rising to 14 at P5 and 16 at P6. Mesh size, material, field degree and the chosen time integrator determine the stable step. The number of steps rounds up to hit the end time exactly.

![Order placement and full quarter-period CUDA times](results/high-order.png)

The following [TITAN RTX measurements](results/high-order-cuda.csv) use 1,296 tetrahedra and native double precision. Times are medians of five CUDA event measurements for the whole quarter period. They include all five RK stages per step and exclude setup, compilation, initialization and file output.

| Degree map | Field DOFs | Steps | Relative error | GPU seconds |
|---|---:|---:|---:|---:|
| Uniform P4 | 272,160 | 262 | 8.79e-6 | 0.437 |
| Uniform P5 | 435,456 | 377 | 5.72e-7 | 1.184 |
| P6 on smallest third, P5 elsewhere | 508,032 | 513 | 5.72e-7 | 2.475 |
| P6 on largest third, P5 elsewhere | 508,032 | 377 | 7.48e-8 | 1.851 |
| Uniform P6 | 653,184 | 513 | 2.02e-8 | 3.402 |

Promoting the largest third cost about 56% more GPU time than uniform P5 and improved accuracy by a factor of 7.65. It saved about 46% of uniform P6 time while giving 3.7 times the error. At equal DOFs the larger-cell placement beat the smaller-cell placement by factors of 6.26, 7.17, 6.26 and 7.64 in error on 48, 162, 384 and 1,296 tetrahedra. The more aggressive P3–P6 automatic policy on 1,296 elements was both slower and less accurate than uniform P5. A wider degree range can leave the error dominated by lower-order neighbours.

The [72 CPU runs](results/high-order-volume.csv) include a second integration at half the step size for every map on the first three meshes. Halving the step changed each relative field error by less than 8e-8 of its value. The CPU and CUDA error estimates for common cases agree to within 2e-11 of their value. The labels `small56` and `large56` identify the two explicit allocations. `auto36` and `auto46` use optical size with floors of P3 and P4 and a ceiling of P6.

The independent [120 planar runs](results/high-order-planar.csv) compare TM and TE, RK4 and LTS-AB3, and two step sizes on graded triangular meshes. The P4/P6 split has equal DOFs in both directions at n=2 and n=4. Assigning P6 to the larger half reduced quarter-period error by factors of 9.55 to 11.20 and required 36% to 46% fewer fine steps. The odd n=3 split has different DOF counts when reversed and is excluded from this comparison.

## Same discretization, different CUDA storage

[The CUDA control](compact.py) advances 10,368 affine tetrahedra for ten RK4 steps. The two implementations in each pair share the mesh, order map, initial field and step size. The control keeps expanded fields with packed histories. The compact implementation also reduces the field and derivative arrays, dispatches a Maxwell kernel for each active degree and projects only the neighbouring trace at a degree jump. Each column of speedups in the [raw data](results/compact.csv) divides the expanded median by the compact median over seven runs. The largest third of the cells carries the higher degree in the first placement. A seeded shuffle redistributes the same degrees in the second.

| Degrees | Larger cells | Shuffled | Device array bytes saved |
|---|---:|---:|---:|
| P1/P2 | 1.55× | 1.21× | 26.6% |
| P2/P4 | 2.65× | 2.41× | 37.4% |
| P4/P5 | 1.71× | 1.81× | 20.4% |
| P2/P6 | 2.99× | 2.87× | 48.8% |
| P4/P6 | 2.58× | 2.29× | 31.3% |
| P5/P6 | 1.95× | 1.58× | 18.4% |

On this mesh the largest relative difference in final nodal fields was below 1.4e-15. Device array counts include the fields, rates, RK residual, geometry, face and transfer tables. They exclude CUDA context, compiler and graph allocations. These timings apply to this source-free RK4 problem. A PML-heavy model, high interface density or many small LTS tiers can give a different balance.

Repeating the layout comparison on [just 48 tetrahedra](results/compact-small.csv) saved 6–33% of device array bytes, but the compact path took longer in 9 of 12 cases. Speed ratios ranged from 0.83× to 2.06×. Small groups give the GPU little work per degree-specific launch. Measure on the intended mesh before assuming a speedup.

## Inset antenna at 4 ns

The [application comparison](results/compact-antenna.json) uses the same TITAN RTX, 72,529 tetrahedra, 50 Ω feed, Cartesian PML and 28,092 output samples as the [hp antenna case](../antenna/README.md). The mesh hashes, P1/P2 maps, LTS-AB3 strides and time arrays matched exactly. Both runs found the S11 minimum at 4.84 GHz and −12.325 dB. The maximum absolute difference in complex S11 across 120 frequencies was 2.94e-15. The final field vectors differed by 2.44e-13 in relative L2 norm.

| Storage on the same hp discretization | Volume vectors | Time loop | Total elapsed |
|---|---:|---:|---:|
| Expanded fields, packed histories | 192.8 MB | 289.7 s | 353.8 s |
| Compact fields and histories | 176.7 MB | 245.3 s | 284.8 s |

The compact volume vectors used 8.3% fewer bytes than the history-only control. A fully expanded allocation would have been 208.9 MB. These numbers exclude absorber, face, geometry and time-tier tables. The time loop was 15.3% shorter for this pair. Earlier runs gave 242.7 s for the expanded layout and 254.3 s for the compact layout under different system loads. Treat absolute antenna timings as indicative. The numerical agreement and array counts are reproducible across those runs.

## Reproduction

Use the rebuilt Cython extensions and the CUDA extra for GPU runs. From the repository root run

```console
python -m testing.dgtd.hp_refinement.volume.run --high-order --output runs/high-order-volume.csv
python -m testing.dgtd.hp_refinement.planar.run --case high-order --output runs/planar
python -m testing.dgtd.hp_refinement.high_order.compact --cavity 2 3 4 6 --repeats 5 --gpu 0 --output runs/high-order-cuda.csv
python -m testing.dgtd.hp_refinement.high_order.compact --n 12 --steps 10 --repeats 7 --gpu 0 --output runs/compact.csv
python -m testing.dgtd.hp_refinement.high_order.compact --n 2 --steps 10 --repeats 7 --gpu 0 --output runs/compact-small.csv
python -m testing.dgtd.hp_refinement.high_order.plot_high_order --source runs/high-order-cuda.csv --output runs/high-order.png
python -m testing.dgtd.hp_refinement.antenna.run --cases hp --gpu 0 --expanded --output runs/expanded
python -m testing.dgtd.hp_refinement.antenna.run --cases hp --gpu 0 --output runs/compact
```

The [solver guide](https://github.com/SolverNotConverging/gprMin/blob/25d53bdfc41f1244337447f0028ad3b5edd1816c/docs/source/DGTD_refinement.rst#local-field-order-and-hp-refinement) lists fallback paths, HDF5 counters and limitations. P5 and P6 are available in standalone CPU and CUDA domains. Yee coupling, Metal and the separate port eigensolver retain a maximum degree of four.

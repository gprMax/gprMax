# Joint mesh and order selection at a fixed clock

These measurements compare spatial discretisations at a fixed LTS-AB3
step. The best degree depends on how many smaller elements a larger cell
can replace and how often the solver updates it. The pilot and the accepted
mesh must both support the proposed size. A homogeneous material alone is
insufficient.

The [area and cost study](merging.md) derives a break-even condition,
tests P4 to P5 replacement ratios in uniform air and soil, and times
all four candidate meshes in the 240 × 120 cm GPR example.

## Current planner

The [production example](../../../../examples/dgtd/hp_refinement/) starts at
P2 and searches up to P4 in 2D and 3D. The same P1 pilot drives the
size marks and the field smoothness test. The planner compares the
actual area or volume to the cost of advancing local degrees over one
synchronization interval. At equal stride, moving from P3 to P4 needs
1.5× the area in 2D or 1.75× the volume in 3D to keep the nodal update
density constant. Halving the stride doubles this requirement. The
wavelength budget can require a higher degree even in a transition
cell. Device timings include mixed faces and local time stepping.

The following runs check the reference mesh hash, sample count,
synchronization interval and integration step. Every relative L²
difference uses the corresponding mesh-only trace as its denominator
unless another reference is identified. Hardware, system load and
cached timings can affect the winning plan. Each timing is one run.

## Automatic remeshing in air

The [2D driver](air.py) uses a 160 mm square, a 1 GHz sinusoidal
dipole and 16 elements per wavelength at 4 GHz. TM uses an electric
dipole and records Ez. TE uses a magnetic dipole and records Hz. Each
run has 980 samples at 0.510725 ps with eight 0.063841 ps ticks.

| Backend and mode | Triangles, P2 → hp | P2 / P3 / P4 | Loop, s | Total, s | Trace difference |
|---|---:|---:|---:|---:|---:|
| [OpenMP TM](results/air_openmp_tm.json) | 2,860 → 866 | 559 / 229 / 78 | 30.43 → 10.36 | 37.64 → 17.67 | 0.232% |
| [OpenMP TE](results/air_openmp_te.json) | 2,860 → 870 | 560 / 229 / 81 | 24.88 → 10.50 | 29.97 → 19.16 | 0.279% |
| [CUDA TM](results/air_cuda_tm.json) | 2,860 → 866 | 559 / 229 / 78 | 0.693 → 0.656 | 8.07 → 8.91 | 0.232% |
| [CUDA TE](results/air_cuda_te.json) | 2,860 → 1,202 | 581 / 621 / 0 | 0.700 → 0.651 | 8.15 → 9.65 | 0.269% |

OpenMP used one thread and fresh measurements. The two TITAN RTX
runs reused cached calibration. For this short record, the GPU spent
more time on setup than it saved in the loop.

## Tetrahedral remeshing and order transitions

The [65 mm cavity](results/volume.json) has a point source and three
receivers. Its 749 samples have a spacing of 0.842246 ps. The CUDA
planner selected 7,070 P2 and 17 P3 tetrahedra from 8,782 P2 tetrahedra.
Stepping fell from 1.31 s to 1.03 s. Total time rose from 11.20 s to
13.38 s. The [100 mm cavity](../../../../examples/dgtd/hp_refinement/#tetrahedral-cavity)
gives the P4 trial more room.

The [diagnostic](transitions.py) holds the winning mesh fixed and
repeats the solve using only P2. It checks matching vertices,
tetrahedral connectivity, reference hash and clocks. In the
[recorded run](results/transitions.json), the largest Ez difference
**between mixed order and uniform P2 on the same tetrahedra** was
0.00314%. Changing the mesh had a larger effect in this case.

| Comparison with the original mesh | Tetrahedra | Rx1 Ez | Rx2 Ez | Rx3 Ez | Rx1 vector E |
|---|---:|---:|---:|---:|---:|
| Joint P2/P3 | 7,087 | 0.401% | 0.428% | 0.0804% | 0.0390% |
| Same tetrahedra, uniform P2 | 7,087 | 0.402% | 0.428% | 0.0806% | 0.0390% |
| Outer ring at 1.25× size | 7,267 | 0.361% | 0.351% | 0.0685% | 0.0362% |
| Outer ring at 1.50× size | 7,192 | 0.341% | 0.324% | 0.0747% | 0.0325% |

Holding one or two full rings at the original size removed all
unprotected promotions. The graded rings helped in this small cavity.
On the larger P4 trial the largest Ez differences were 0.801% for
direct placement, 0.805% with a 1.25× outer ring and 0.808% with a
1.50× ring. Both rings used more cells. On the 9 ns GPR target shot
the corresponding full-trace differences were 0.00541%, 0.00579% and
0.00564%. The production planner therefore checks smoothness and
resolution at patch edges and permits direct transfers between
degrees. The alternative rings are confined to this benchmark.

## Repeated step timings

The 100 mm air cavity ran on a shared machine. To separate stepping
cost from setup and changes in load, we kept all three assembled
plans alive and called `hp_timing.measure` on each under the same
backend. Each row of the linked data records one of the six permutations
of the reference, P3 and P4 schedules. Keys 2, 3 and 4 denote the
search ceiling. Each sample is the median seconds per synchronization
interval after warm-up on private fields. No cached timings enter this
comparison.

| Backend | P2 median | P3 median | P4 median | Paired P3 / P2 | Paired P4 / P2 |
|---|---:|---:|---:|---:|---:|
| [Two OpenMP threads](results/volume_steps_openmp.json) | 846.78 ms | 468.72 ms | 437.23 ms | 0.545 | 0.521 |
| [TITAN RTX](results/volume_steps_cuda.json) | 6.755 ms | 4.566 ms | 4.631 ms | 0.675 | 0.688 |

The last columns take the median of the six within-row time ratios.
The reciprocal of 0.521 gives about 1.92× for OpenMP stepping.
The difference between the CUDA candidates is small. Either order
can win on a new measurement.

## Lossy dielectric check

The [dielectric benchmark](dielectric.py) fills a 100 mm cube with
soil (relative permittivity 4, conductivity 0.01 S/m), then repeats
the test with 64 mm of soil under 36 mm of air. The 500 MHz source
and all three probes are in soil. Both [CUDA runs](results/dielectric.json)
use the same P4 ceiling and retain the mesh-only clocks for that scene.

| 3D model | Tetrahedra, P2 → hp | P3 in soil | P3 in air | Largest Ez difference | Rx1 vector E |
|---|---:|---:|---:|---:|---:|
| Uniform soil | 44,404 → 22,613 | 2,516 | — | 0.674% | 0.0462% |
| Soil under air | 34,603 → 20,444 | 1,307 | 15 | 1.550% | 0.0533% |

Ez at Rx1 is much weaker than Ex and Ey. A uniform-P2 control on
the same 20,444 tetrahedra differed from the original mesh by 2.114%
in Rx1 Ez. The promoted cells reduced that discrepancy. Check both the
individual component of interest and the full electric-field vector.

```console
python -m testing.dgtd.hp_refinement.joint.air runs/joint/tm --mode TM
python -m testing.dgtd.hp_refinement.joint.air runs/joint/te --mode TE
python -m testing.dgtd.hp_refinement.joint.volume runs/joint/volume --gpu 0
python -m testing.dgtd.hp_refinement.joint.transitions runs/joint/volume --gpu 0
python -m testing.dgtd.hp_refinement.joint.dielectric runs/joint/soil --gpu 0
```

## Earlier promotion experiments

The experiments below predate the current source and receiver
stencils, footprint checks and assembly changes. They explain how the
selection rules evolved. For current performance use the linked runs
above and the [GPR example](../../../../examples/dgtd/hp_refinement/).

We tested the following rules on the 120 × 64 cm
[three-target GPR example](../../../../examples/dgtd/hp_refinement/).
Each row is one 9 ns CUDA solve with targets present. All used the same
reference mesh, LTS clock and background trace. The last column compares
the background-subtracted echo with mesh only. The search allowed up to
P6 and a maximum size multiplier of five. Only the last rule is retained.

| Rule | Triangles | P5 cells | Loop (s) | Total (s) | Echo difference |
|---|---:|---:|---:|---:|---:|
| Independent proposals | 2,984 | 0 | 3.769 | 30.48 | 0.02458% |
| Require each previous promotion | 2,994 | 0 | 3.750 | 28.78 | 0.02463% |
| Reduce jumps above one degree | 2,984 | 0 | 3.751 | 30.70 | 0.02458% |
| Remove patches below four cells | 2,984 | 0 | 3.717 | 30.01 | 0.02479% |
| Reduce jumps and remove small patches | 2,984 | 0 | 3.722 | 29.55 | 0.02479% |
| Require previous promotion and apply both filters | 2,994 | 0 | 3.766 | 35.02 | 0.02481% |
| Lower degrees to the wavelength limit | 2,952 | 4 | 3.875 | 32.31 | 0.02586% |
| Require local area growth | 2,952 | 21 | 3.657 | 37.67 | 0.02545% |
| Require two neighbours once per degree | 2,952 | 42 | 3.599 | 29.97 | 0.02564% |
| Repeat the neighbour check until stable | 2,952 | 16 | 3.600 | 31.63 | 0.02579% |
| **Local area growth and two neighbours once per degree** | **2,952** | **14** | **3.582** | **31.14** | **0.02569%** |

The last rule had the shortest measured loop. Differences among the fastest
three were below 1%, too close to rank reliably from one run. Requiring
every intermediate promotion gave the shortest total time here but lost
the P5 option in air when P3 failed its clock check. Increasing the size
multiplier to six in the combined area and neighbour test exceeded the
wavelength budget at P5 and selected P4. We kept the default of five.

The selected approach uses the previous feasible mesh as a local size
comparison. For promotions above P3 it checks for two unprotected
same-material neighbours of at least that degree. If the nearest previous
cell in the same material was one degree lower, area must grow at least
as fast as the number of nodes. P4 to P5 requires a factor of 21/15.
In soil the median longest edge was 49.17 mm at P4 and 65.26 mm at P5.
All methods kept the required wavelength resolution and protected cells.

## Controlled tetrahedral comparisons

The [cavity driver](cavity.py) uses manually chosen graded grids to isolate
the effect of replacing many tetrahedra. It advances an analytic cavity mode
through a quarter period. It retains the clock of the first P2 grid of each
sweep and lowers degrees where needed to fit that clock. This experiment
does not use the CAD planner. The [measurements](results/cavity.csv) report
median loop time over three runs on one thread. For example, the last TM110
sweep with grade 2 gave the following results.

| Tetrahedra | Degrees | Relative field error | Loop (s) |
|---:|---|---:|---:|
| 3,072 | P2 | 0.0990% | 4.564 |
| 384 | P3, P4 | 0.0086% | 4.188 |
| 162 | P3 | 0.3773% | 0.472 |
| 162 | P4 | 0.0472% | 1.765 |
| 48 | P5, P6 | 0.0302% | 3.032 |

A P4 tetrahedron has 35 nodes per component, compared with 10 at P2.
The 162-cell P4 grid used about one element per 19 original tetrahedra on
average. The same 162-cell grid at P3 was faster but less accurate.

## Comparing work estimates

For each candidate divide its predicted work by that of its own mesh-only
reference. Compare that ratio against the measured loop-time ratio. The
numbers below are mean absolute relative errors on the study data used
to choose the estimate. They do not measure out-of-sample accuracy.

* For the 26 tetrahedral comparisons, let n be the number of volume nodes
  and f the number of nodes on one face at the expanded operator degree.
  Sum each cell cost divided by its local stride. Counting n alone gave
  47.5% error. Dense derivative and lift work n(3n + 4f + 1) gave 57.0%.
  Adding 64n for the update, histories and trace handling gave 5.5%.
  This empirical correction is specific to the OpenMP LTS-AB3 path.
* The [planar calibration](results/planar.csv) records 13 candidate
  comparisons on small air models during development, before the final
  production-mesh clearance check. The rows and nonzeros are weighted by
  inverse stride. Each timing is the median of four consecutive blocks of
  steps following ten warm-up steps. Counting active rows gave 22.4%
  error, the dense estimate 7.8%, and counting the projected sparse matrix
  entries due per tick 4.8%. The latter includes mixed-degree neighbours
  and auxiliary equations. The planner uses this count for standalone 2D.

Both estimates exclude mesh generation, pilot time, assembly and output.
The experiments do not establish GPU performance.

## Ground-penetrating radar

The [buried-pipe example](../../../../examples/dgtd/hp_refinement/) measures
the P4 search in a finite box on OpenMP and CUDA. The following
two cases exercise fallback with absorbing boundaries.

The [GPR driver](ground.py) runs the target and background separately with
and without hp. Each uses the production mesh pilot, nominal P2 and the
normal mesh preset. The driver verifies the mesh-only reference hash and
both step sizes for each shot. It subtracts the background on a common
2 ps sample grid and compares echoes over 1.60–2.50 ns. The soil counts
below cover pilot centroids below the surface in the target-present run.
They include unilluminated and PML cells in the denominator. Field scores
at or below 0.1 meet the first smoothness test.

| Model | Smooth soil cells | Trial outcome | Echo change |
|---|---:|---|---:|
| [Conducting pipe in homogeneous soil](results/pipe.json) | 411 / 974 | Mapped edges exceeded the local wavelength budget | 0% |
| [Lossy inclusion beneath seeded Peplinski soil](results/seeded.json) | 346 / 1,037 | Reference fine step exceeded a stability limit | 0% |

Both trials retained the original mesh-only plans. Zero change verifies
fallback and gives no evidence of acceleration in soil. The pipe echo
differed by 0.129% from the [archived P4 reference](../ground/results/echoes.csv).
The seeded comparison has no independent accuracy reference in this run.

## Reproducing the earlier controls

Run from the repository root with compiled DGTD extensions and Gmsh.
Use fresh output directories for new measurements.

```console
python -m testing.dgtd.hp_refinement.joint.cavity > runs/joint/cavity.csv
python -m testing.dgtd.hp_refinement.joint.ground runs/joint/ground pipe
python -m testing.dgtd.hp_refinement.joint.ground runs/joint/ground seeded
```

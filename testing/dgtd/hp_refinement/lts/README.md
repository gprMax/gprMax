# Calibrated local time stepping for LTS-AB3

This historical study uses the [private study controls](../controls.py). For production see [joint mesh and field order refinement](../../../../docs/source/DGTD_refinement.rst#joint-mesh-and-field-order-refinement).

**For an existing hp model, start with `work_reference="arithmetic"` and validate the receiver trace.** This retains the current hp solution as a candidate at the same predicted work. Across 16 graded cavities it preserved median field error and took about the same time as current hp. Repricing the older legacy budget saved 9.6% median stepping time against current hp, with a wider range of errors.

All options are opt-in. The [configuration guide](https://github.com/SolverNotConverging/gprMin/blob/25d53bdfc41f1244337447f0028ad3b5edd1816c/docs/source/DGTD_refinement.rst#local-field-order-and-hp-refinement) covers calibration, the optional time-tier limit and HDF5 diagnostics. The [earlier RK4 study](../optimization/README.md) uses a different profile.

![Paired CUDA timings and field errors for the guarded LTS-AB3 selector](results/calibrated-lts.png)

## 3D cavity measurements

The [80 main measurements](results/optimized-lts-cuda.csv) cover 16 combinations of 48, 162, 384 or 1,296 tetrahedra, TM110 and TM310, and a P2 or P3 floor. The ceiling is P6. The first nonzero coordinates on the graded x and y axes are divided by four. Each primary case uses multiple time tiers with a maximum stride of eight. The initial condition is mass-projected onto each space. The adaptive runs use the same separate P2 RK4 pilot with 33 samples. Each production run advances to a quarter period and rounds the clock to land at the same physical time.

“Current” means the arithmetic `selector="cost"` at `c1ddf05c`. “Calibrated” uses the LTS profile to price the legacy budget. “Guarded” uses the same profile, reprices the current map and includes that map among feasible solutions. The guard constrains the error estimate and predicted work. Actual error and runtime can increase. Both calibrated settings include directed mixed-face costs.

Each entry below is the median of 16 paired ratios, with the named comparison policy in the numerator. Values below one are better. Field error is relative L² over the volume by quadrature. Probe error is relative vector error at (0.37, 0.74, 0.55) at the final instant. Both references are analytical.

| Policy | Baseline | CUDA time | Field error | Probe error | Active DOFs |
|---|---|---:|---:|---:|---:|
| Guarded | Current hp | 0.995 | 1.000 | 1.000 | 1.002 |
| Guarded | Uniform P5 | 0.678 | 0.757 | 1.000 | 0.955 |
| Guarded | Uniform P6 | 0.269 | 5.520 | 7.350 | 0.637 |
| Calibrated | Current hp | 0.904 | 1.004 | 1.037 | 0.979 |
| Calibrated | Uniform P5 | 0.678 | 0.988 | 0.992 | 0.948 |
| Calibrated | Uniform P6 | 0.260 | 8.741 | 6.913 | 0.632 |

Guarded hp reduced field error versus current hp in seven cases, tied five and increased it in four. Its largest increase was 0.016%. The largest point-probe increase was 13.4%. The repriced legacy budget allowed nearly twice the current field error in one case. P6 gave the smallest integrated error in all 16 primary cases. Guarded hp beat P5 on that metric in 14 cases and was faster than P5 in 12.

### An absolute comparison

TM310, 1,296 tetrahedra, P2 floor and four permitted levels gave these results.

| Policy | Loop (ms) | Relative field error | Relative probe error | Field DOFs |
|---|---:|---:|---:|---:|
| Current hp | 318.88 | 3.6294e-5 | 1.3253e-5 | 407,574 |
| Calibrated | 289.13 | 4.0001e-5 | 1.4058e-5 | 397,188 |
| Guarded | 325.84 | 3.6299e-5 | 1.3104e-5 | 407,808 |
| Uniform P5 | 476.02 | 4.8935e-5 | 1.5837e-5 | 435,456 |
| Uniform P6 | 1,216.86 | 4.1693e-6 | 3.6832e-7 | 653,184 |

FP64 CUDA timings on NVIDIA TITAN RTX are the medians of three restarts including RK startup. The repeated final fields were checked for exact equality. The uniform controls use the ordinary uniform implementation. The cost estimates for those controls use equivalent single-degree compact schedules. The CSV records device events, host elapsed time and setup separately. Median selector times were 53.9 ms for current hp, 94.0 ms for calibrated hp and 146.8 ms for guarded hp. The common CPU pilot took a median 563.5 ms. Setup and pilot cost can dominate short trajectories. Uniform orders skip both pilot and selection.

The [20 CPU checks](results/optimized-lts-cpu.csv) repeat both modes at 48 cells and a P2 floor at the original step and half step. For the ten matched trajectories, CPU and CUDA field errors differed by at most 2.61e-14 relative. Halving the step changed the CPU field error by at most 5.26e-6 relative.

The [40 additional grade and level measurements](results/optimized-lts-levels.csv) vary the grading factor between two and eight and test every maximum from one to four levels on 48 cells. Guarded hp saved 15.0% median stepping time compared with current hp. It took 2.21 times the P5 loop time and 1.03 times the P6 loop time on these tiny meshes.

### Extension to 3,072 tetrahedra

The [20 larger-mesh measurements](results/optimized-lts-large.csv) use the same two modes and two floors on another TITAN RTX. These four cases are separate from the 16 primary comparisons. The ratios below are paired within each case.

| Baseline | Guarded loop time | Guarded field error | Guarded probe error |
|---|---:|---:|---:|
| Current hp | 0.987 | 1.003 | 0.949 |
| Uniform P5 | 0.717 | 2.954 | 0.921 |
| Uniform P6 | 0.273 | 81.669 | 24.681 |

Uniform P5 was more accurate across the full volume in all four larger cases. P6 resolved the smooth mode particularly well. For TM110 and a P2 floor the absolute field errors were 4.65e-7 for guarded hp, 1.06e-7 for P5 and 3.31e-9 for P6. Those loops took 1.78, 2.48 and 6.45 seconds respectively.

The guard controls predicted error. On TM310 with a P3 floor the actual field error rose by 35.1% compared with current hp, from 1.007e-5 to 1.361e-5, while the loop fell from 934 to 919 ms. Repricing the legacy budget saved 5.5% median time against current hp across the four cases, with 46.4% higher median paired field error. Use a uniform reference to check the field or probe of interest before accepting a change of policy.

## Time-tier decisions

The [calibration](calibrate_lts.py) uses 6,000 tetrahedra, [360 timing batches](results/calibration-lts-titan-rtx.csv) and nine CUDA event samples per batch. Each timed graph repeats 12 units. The [TITAN RTX profile](results/calibration-lts-titan-rtx.json) contains per-cell prices for P1–P6, all 30 directed mixed-degree increments, costs per scalar history or exchanged value and fixed launch costs. The measured AB3 schedule uses a Maxwell launch for each active degree on a tier and two history kernels for that tier. Trace prediction and accumulation run at the fast rate. Publication runs at the slow rate. The profile includes ratios two, four and eight.

The selector counts a donor node once per receiving tier. In a tetrahedron of degree p, the number of nodes on the union of m faces is the total number of nodes minus the number of degree p − m nodes, taking the latter to be zero when p < m. Repricing a sequence of cell promotions tracks the appearance and retirement of launches, including changes to neighbouring donors. A clock sweep prices independent promotions that change the global time step. The tests compare incremental prices to full recomputation.

The [first 100 validation runs](results/calibration-lts-titan-rtx-validation.csv) use independent graded and shuffled degree maps with one or four permitted levels. Median absolute relative prediction error was 10.73% across both, 10.90% with the four-level limit and 11.09% on the 33 truly multirate schedules. The worst error across both settings was 39.73%. The model covers steady time stepping. It omits startup, mesh generation, extra physics, host overhead and output.

A [second TITAN RTX ran 200 schedules](results/calibration-lts-titan-rtx-levels.csv), comparing all four limits per map. The median absolute relative timing error was 12.23%. For 17 of 50 maps the cap could not change the schedule. Among the other 33, the model chose the fastest measured schedule in 28. The chosen schedule was faster than the largest cap in 26 cases, unchanged in five and slower in two. Median time fell by 5.1%, with a worst slowdown of 15.9%. Identical schedules keep the largest matching cap.

In the [32 full cavity runs for automatic level selection](results/optimized-lts-auto.csv), 14 of 16 comparisons retained the same schedule. Only the two TM310 cases on 48 cells changed, both to a shared fine step. They saved 15.9% and 16.4% of loop time. Their integrated errors changed by less than 3e-6 relative. The median time ratio across all 16 was 1.001. The automatic setting preserves the fine clock, field orders and sampling times.

## Full dielectric transmission test

The [11 standalone solves](results/lts-application.json) use a 120 × 80 × 80 mm PEC box with an interface at x = 65 mm, relative permittivity 3 and conductivity 1 mS/m on the far side. A z-directed 2.2 GHz Ricker dipole at (28, 42, 41) mm excites the mesh. Two Ez receivers at (54, 37, 41) and (85, 43, 38) mm sample the near side and the transmitted signal. The common Gmsh 4.15.2 mesh has 1,207 affine tetrahedra.

Every error is the relative L² difference from uniform P6 at half Courant on the same mesh, using [1,401 aligned samples](results/lts-traces.csv) over 1.4 ns. There is no fitted time shift or amplitude correction. This comparison checks sensitivity to the time step. Spatial convergence would require a finer mesh. The near receiver shares a mesh edge with the source element.

| Policy | Loop (s) | Total wall (s) | Near error | Transmitted error |
|---|---:|---:|---:|---:|
| Current hp, P2 floor | 7.15 | 12.62 | 30.33% | 0.02729% |
| Calibrated, P2 floor | 5.70 | 11.19 | 29.47% | 0.03117% |
| Guarded, P2 floor | 6.68 | 12.88 | 29.58% | 0.02218% |
| Guarded with automatic cap, P2 floor | 6.89 | 16.33 | 29.58% | 0.02218% |
| Current hp, P3 floor | 7.31 | 14.18 | 30.35% | 0.02693% |
| Calibrated, P3 floor | 5.73 | 12.41 | 29.56% | 0.03157% |
| Guarded, P3 floor | 7.07 | 12.99 | 30.38% | 0.02493% |
| Guarded with automatic cap, P3 floor | 7.14 | 18.03 | 30.38% | 0.02493% |
| Uniform P5 | 8.27 | 10.21 | 23.44% | 0.02643% |
| Uniform P6 | 21.28 | 23.06 | 0.0000064% | 0.0000175% |
| Uniform P6, half Courant | 40.69 | 42.19 | Reference | Reference |

The P2-floor guarded run used 6.6% less loop time than current hp and reduced through-layer trace error by 18.7%. Total wall time rose slightly. Uniform P5 finished first by wall time. These are individual runs on a shared machine, including independent pilots, setup and output. The auto-cap runs experienced higher CPU load during setup. Avoid interpreting small timing differences as reproducible speedups.

### Resolving the source neighbourhood

All unprotected adaptive policies selected P5 at the source and near receiver and P6 at the far receiver. The [protection experiment](results/lts-protected.json) repeats the P2-floor comparison with spherical masks around the source and first receiver. The existing `protect` callback enforces P6 for cells whose centroids fall in either sphere. Each budget is recomputed using the same mask for its reference.

| Selector | Radius | Protected cells | Loop (s) | Near error | Transmitted error |
|---|---:|---:|---:|---:|---:|
| Current hp | 12 mm | 5 | 7.07 | 6.26% | 0.02488% |
| Guarded | 12 mm | 5 | 7.35 | 6.23% | 0.01886% |
| Current hp | 25 mm | 47 | 7.68 | 1.23% | 0.00690% |
| Guarded | 25 mm | 47 | 7.78 | 1.23% | 0.00690% |

![Unprotected and locally protected receiver traces compared with the half-Courant P6 reference](results/lts-receiver.png)

Both selectors recovered most of the near-source discrepancy with protection. The larger radius protected 3.9% of the mesh. The guarded loop took 7.78 s with protection and 6.68 s without it, measured on different TITAN RTX cards. Choose the radius using local resolution and a reference trace. The 25 mm value is specific to this geometry.

## Reproduction

Run from the repository root with the DGTD extensions, Gmsh, CUDA and PyCUDA available. Use new output folders for the two application drivers. The benchmark defaults to the supplied TITAN RTX profile. Supply `--profile runs/hp/lts.json` to use a new device calibration. The plot reads the repository CSVs.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m testing.dgtd.hp_refinement.lts.calibrate_lts --gpu 0 --output runs/hp/lts.json
python -m testing.dgtd.hp_refinement.lts.calibrate_lts --gpu 0 --levels-profile testing/dgtd/hp_refinement/lts/results/calibration-lts-titan-rtx.json --output runs/hp/levels.csv
python -m testing.dgtd.hp_refinement.lts.optimized_lts --gpu 0 --output runs/hp/optimized-lts-cuda.csv
python -m testing.dgtd.hp_refinement.lts.optimized_lts --gpu 0 --sizes 8 --output runs/hp/optimized-lts-large.csv
python -m testing.dgtd.hp_refinement.lts.optimized_lts --gpu 0 --auto --output runs/hp/optimized-lts-auto.csv
python -m testing.dgtd.hp_refinement.lts.optimized_lts --gpu 0 --sizes 2 --floors 2 --modes 3 --grades 2 8 --levels 1 2 3 4 --output runs/hp/optimized-lts-levels.csv
python -m testing.dgtd.hp_refinement.lts.optimized_lts --sizes 2 --floors 2 --substeps 1 2 --repeats 1 --output runs/hp/optimized-lts-cpu.csv
python -m testing.dgtd.hp_refinement.lts.lts_application --gpu 0 --output runs/hp/lts-app --summary runs/hp/lts-application.json
python -m testing.dgtd.hp_refinement.lts.lts_protected --gpu 0 --baseline runs/hp/lts-app --output runs/hp/lts-protected --summary runs/hp/lts-protected.json --traces runs/hp/lts-traces.csv
python -m testing.dgtd.hp_refinement.lts.plot_calibrated_lts
```

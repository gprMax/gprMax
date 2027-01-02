# Measured costs, neighbouring degrees and observation goals

This historical study uses the [private study controls](../controls.py). For production see [joint mesh and field order refinement](../../../../docs/source/DGTD_refinement.rst#joint-mesh-and-field-order-refinement).

**Use exact pilot reuse for repeated solves.** On the three-shot test it saved 7.3% of wall time with identical degree maps and sampled traces. The calibrated selector with a fallback made fewer mixed faces. Median time stepping and field error stayed close to the [current hp selector](../selection/README.md). Accuracy at a specific receiver or port depends on the problem.

All four features are optional. The [configuration guide](https://github.com/SolverNotConverging/gprMin/blob/25d53bdfc41f1244337447f0028ad3b5edd1816c/docs/source/DGTD_refinement.rst#local-field-order-and-hp-refinement) covers supported physics, limits and HDF5 diagnostics. Here “current hp” means the arithmetic `selector="cost"` at `db69a71a`. “Legacy” means the earlier ranking policy.

![Paired field error and stepping time ratios in 3D and 2D](results/optimized.png)

## Matched comparisons

Each entry is the median of the new policy divided by the baseline **within each case**. Lower is better. The probe metric is relative vector error at the final instant. The field metric is relative L² error integrated over the domain by quadrature. Both use analytic solutions. The production step follows the actual CFL limit of each degree map at a common physical end time. Uniform controls use their own native operators.

| Domain and baseline | Field error | Probe error | Stepping time | Active DOFs |
|---|---:|---:|---:|---:|
| 3D vs current hp | 1.000 | 1.000 | 0.998 | 1.000 |
| 3D vs uniform P5 | 0.519 | 0.894 | 0.993 | 1.011 |
| 3D vs uniform P6 | 5.661 | 5.866 | 0.402 | 0.674 |
| 2D vs current hp | 1.005 | 0.996 | 1.002 | 1.000 |
| 2D vs uniform P5 | 0.800 | 0.509 | 0.803 | 0.976 |
| 2D vs uniform P6 | 4.928 | 6.636 | 0.367 | 0.732 |

The 3D setting uses measured costs, directed face costs and `work_reference="arithmetic"`. The 2D setting uses `goal="receivers", neighbor_weight=1` and arithmetic costs. Each loop time is the median of three independent restarts. Timings on this shared host vary with load. Treat differences of a few percent as inconclusive.

### 3D graded PEC cavity on NVIDIA TITAN RTX

The [64 primary measurements](results/optimized-guard.csv) cover 48, 162, 384 and 1,296 tetrahedra, TM110 and TM310 modes, and P2 or P3 floors with a P6 ceiling. At most a third of the cells receive optional P6 promotions. Each comparison uses a common P2 pilot sampled at 33 times. The probe is at (0.37, 0.74, 0.55). FP64 RK4 advances a quarter period. CUDA events measure the five stages per step including field updates. The CSV separately records assembly, pilot, selection, packing and device setup. Analytic initialization, error integration and I/O are outside the time loop.

The guarded selector accepts the previous map as a candidate, prices that map with the new model and enforces its predicted budget. Compared to current hp, measured field error decreased in seven cases, stayed equal in eight and rose by 1.66% in one. Mixed faces fell from 1,814 to 1,640 in total. The guard constrains the **estimates**. It cannot guarantee a speedup or a smaller measured error. Uniform P6 gave the smallest integrated error in every 3D case. The guarded run improved on P5 in 14 cases.

For example, TM310 with 1,296 tetrahedra and a P2 floor gave the following absolute measurements.

| Policy | Active DOFs | CUDA loop (ms) | Relative field error | Relative probe error |
|---|---:|---:|---:|---:|
| Current hp | 438,228 | 471.22 | 2.2840e-5 | 7.6881e-6 |
| Calibrated with fallback | 438,354 | 466.37 | 2.2740e-5 | 7.7248e-6 |
| Uniform P5 | 435,456 | 481.25 | 4.4754e-5 | 1.2601e-5 |
| Uniform P6 | 653,184 | 1,472.78 | 3.6262e-6 | 3.9200e-7 |

The short cavity runs make setup significant. Median degree selection took 16.4 ms with the fallback and 6.6 ms with current hp. The shared CPU pilot alone took a median 204.7 ms. Uniform P5 and P6 need neither. The cache and application measurements below include wall time.

### Larger mesh and repeatability

The [32 additional measurements](results/optimized-large.csv) repeat the four 1,296-cell cases on another card and extend the comparison to 3,072 cells. All 16 repeated field errors matched the original values. The four larger cases use a single card per floor with all policies run consecutively on that card. They are separate from the primary medians above.

| Baseline for 3,072 cells | Field error ratio | Probe error ratio | Stepping time ratio |
|---|---:|---:|---:|
| Current hp | 0.760 | 0.937 | 1.027 |
| Uniform P5 | 0.618 | 1.158 | 0.978 |
| Uniform P6 | 15.351 | 50.898 | 0.343 |

All four large cases reduced integrated error compared with current hp, by 2.9% to 45.7%. The new maps cost slightly less in the model but took 0.2% to 4.5% longer in the loop. Uniform P5 had smaller probe error in all four. For example, TM310 with a P3 floor took 1.524 s with the fallback, 1.522 s with current hp, 1.599 s with P5 and 4.569 s with P6. The corresponding field errors were 5.248e-6, 7.223e-6, 8.249e-6 and 5.106e-7.

### Separating the effects

The [144 CUDA measurements](results/optimized-cuda.csv) compare nine policies per case, including both uniform controls, legacy and current hp. These ratios use current hp as the denominator.

| Policy | Field error | Loop time | Mixed faces |
|---|---:|---:|---:|
| Arithmetic with neighbour costs | 0.969 | 1.000 | 0.828 |
| Calibration without face costs | 1.000 | 1.002 | 1.000 |
| Calibration with face costs | 0.992 | 1.050 | 0.849 |
| Calibration, face costs and receiver strength 32 | 0.996 | 1.039 | 0.787 |
| Explicit work cap at current hp price | 0.997 | 0.973 | 0.807 |

Repricing the legacy budget with the GPU profile allowed more work. The combined setting used a median 5.86% more predicted work than current hp. An explicit cap improved median runtime but increased the TM110 field error by 33.4% on 384 cells with a P2 floor. Keeping the arithmetic solution in the candidate set recovered the original accuracy in that case. Use the fallback when comparing at the same estimated work.

The [72 CPU checks](results/optimized-cpu.csv) repeat all nine policies on 48 and 162 cells with a P2 floor, at the original and half time steps. All 36 nominal degree histograms agreed with CUDA. The largest relative difference in field error was 2.50e-12. Halving the CPU step changed that error by at most 8.24e-8 relative. These expanded single-threaded solves include backend creation in `loop_ms`.

### Calibration accuracy

The [calibration driver](calibrate.py) times compact FP64 Maxwell and RK updates over a range of group sizes on 6,000 tetrahedra. The [240 batches](results/calibration-titan-rtx.csv) cover P1 through P6 and all 30 directed unequal-degree pairs. Each uses nine samples of 12 stages in a CUDA graph. The [profile](results/calibration-titan-rtx.json) fits a fixed cost per active degree, a per-cell cost and the additional cost per directed mixed face.

On [50 held-out batches](results/calibration-titan-rtx-validation.csv), the median absolute relative timing error was 13.58%, with a worst case of 53.74%. At 1,296 cells the median was 5.32%. Shuffling degrees while preserving every degree count increased measured time in 22 of 25 pairs, by a median 4.04% across the pairs. The model predicted 2.96%. Calibrate on the target device and validate on its expected batch sizes. Other time integrators, curved, coupled and planar runs can use the arithmetic face costs.

## Planar fields and receiver response

The [154 planar measurements](results/neighbors-planar.csv) cover 22 combinations of mesh, field and integrator. The seven policies ran three trajectories each on one CPU thread, for 462 trajectories. Smooth TM11, TE11, TM32, TE23 and a localized TE pulse use both RK4 and LTS-AB3. Adaptive orders range from P3 to P6.

Receiver weighting with neighbour costs improved the endpoint probe in 13 cases, tied in four and worsened five. Mixed edges fell from 302 to 264 in total. The pulse shows the dependence on time stepping. The relative probe error fell from 0.007461 to 0.001042 under LTS-AB3 and rose from 0.000695 to 0.001030 under RK4. The median whole-field error rose by 0.48% compared with current hp.

## Pilot reuse across shots

The [15 independent simulations](results/pilot-reuse.csv) use 98 triangles, LTS-AB3, a 1.5 GHz Ricker source at x = 55, 57 and 65 mm, and one receiver. Each shot runs for 1.4 ns. The comparison samples the Ez traces at 701 common times. Wall times sum three complete solves per policy, including setup and file output. These are individual timings on a shared host.

| Policy | Total pilot (s) | Total wall (s) | Largest relative trace error vs P6 |
|---|---:|---:|---:|
| Fresh P3–P5 hp | 2.337 | 12.391 | 5.59e-6 |
| Exact replay | 1.438 | 11.490 | 5.59e-6 |
| One 55 mm representative | 1.773 | 11.803 | 6.16e-6 |
| Uniform P5 | 0 | 22.554 | 1.52e-6 |
| Uniform P6 | 0 | 47.510 | Reference |

Exact reuse removed the pilot time integration, saving 38.5% of pilot time. The pilot mesh and operator are rebuilt for compatibility checks. Reusing one representative after a source move is approximate. The 2 mm shift changed 15 degrees and increased trace error from 4.48e-6 to 6.16e-6. The 10 mm shift changed 15 degrees with much less change in error. Check each representative group against fresh pilots.

## Buried pipe and antenna

The [14 buried-pipe simulations](results/goal-ground.json) include a cold validation pair, then six pairs with exact pilot hits. Each pair subtracts a background run without the pipe. The gated echo is compared against the [stored P4 reference](../ground/results/echoes.csv) over 1.60–2.50 ns. P2–P3 policies use a 35% promotion fraction and a receiver strength of 8 when enabled. Within each block the policy variants used identical mesh hashes for the same geometry.

| Mesh and policy | Echo error | Paired loop (s) | Paired wall (s) |
|---|---:|---:|---:|
| Fixed, current hp | 0.33394% | 15.32 | 20.82 |
| Fixed, receiver | 0.30499% | 15.01 | 24.83 |
| Fixed, receiver and neighbours | 0.30635% | 15.10 | 23.98 |
| Remeshed, current hp | 0.68931% | 15.14 | 30.59 |
| Remeshed, receiver | 0.67202% | 13.90 | 28.57 |
| Remeshed, receiver and neighbours | 0.63650% | 13.90 | 23.93 |

The fixed mesh was more accurate in this test. Receiver and neighbour weighting reduced the echo error by 8.26% relative on that mesh and by 7.66% after remeshing. Current hp and the combined policy used the same number of active field DOFs on the target, 12,000 and 12,336 respectively for the two meshes.

The [antenna comparison](results/goal-antenna.json) uses 69,649 tetrahedra, P1–P2, LTS-AB3 and a 4 ns window. S-parameter weighting with strength 32 changed 586 local orders. Against the [0.4 and 0.6 mm references](../antenna/README.md), complex S11 RMS error rose from 0.21386 to 0.21505 and from 0.17741 to 0.17863. Both policies beat legacy hp (0.21880 and 0.18252). The two runs took 228.0 and 175.0 s in the loop, 254.0 and 204.5 s total, on different concurrently active TITAN RTX cards. These times do not establish a speedup.

The observation model uses a scalar screened diffusion adjoint with transmission and damping. It omits the phase and frequency cancellation of a full Maxwell adjoint. Keep receiver and S-parameter weighting optional and compare against a converged reference for the intended measurement.

## Reproduction

Run from the repository root with compiled DGTD extensions, Gmsh and the CUDA dependencies. Use an empty antenna output directory. The 3D driver uses the checked-in TITAN RTX profile by default. Add `--profile runs/hp/device.json` to use your local calibration. The plot reads the checked-in primary and planar CSV files.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m testing.dgtd.hp_refinement.optimization.calibrate --gpu 0 --output runs/hp/device.json
python -m testing.dgtd.hp_refinement.optimization.run --gpu 0 --floors 2 3 --output runs/hp/optimized-cuda.csv
python -m testing.dgtd.hp_refinement.optimization.run --guard --gpu 0 --floors 2 3 --output runs/hp/optimized-guard.csv
python -m testing.dgtd.hp_refinement.optimization.run --guard --gpu 0 --sizes 6 8 --floors 2 3 --output runs/hp/optimized-large.csv
python -m testing.dgtd.hp_refinement.optimization.run --sizes 2 3 --substeps 1 2 --repeats 1 --output runs/hp/optimized-cpu.csv
python -m testing.dgtd.hp_refinement.optimization.neighbors_planar --output runs/hp/neighbors-planar.csv
python -m testing.dgtd.hp_refinement.optimization.pilot_reuse --output runs/hp/pilot-reuse.csv
python -m testing.dgtd.hp_refinement.optimization.goal_ground --output runs/hp/goal-ground.json
python -m testing.dgtd.hp_refinement.optimization.goal_antenna --gpu 0 --output runs/hp/goal-antenna --summary runs/hp/goal-antenna.json
python -m testing.dgtd.hp_refinement.optimization.plot_optimized
```

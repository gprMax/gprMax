# PEC sphere in a DGTD subgrid

For one calculation, follow the [runnable sphere model](../../../examples/dgtd_subgrid/pec_sphere/README.md). The comparisons below use the same scene builder.

**P2/Q2 gave the lowest band RMS RCS error, 0.879%, in this LTS-Verlet order sweep.** A z-polarized Ricker plane wave centered at 3.5 GHz travels along +x and illuminates a 16 mm radius PEC sphere in vacuum. A 2.5 mm Yee grid surrounds a 40 mm DGTD cube in a 120 mm box. The host advances at the full Courant step for 334 samples over 1.6 ns. The scattered field crosses the interface before it reaches the exterior Yee near-to-far-field surface. Automatic matching selected the four-row broadband network in each order run.

![Frequency-dependent angular RCS error and actual local time steps](figures/orders.png)

| Field / geometry | Tetrahedra | Curved | Counts at h / 2h / 4h / 8h | RMS error | Refinement (s) | Solve (s) | Total (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| P1/Q1 | 1,315 | 0 | 114 / 1,201 / 0 / 0 | 4.550% | 42.43 | 4.99 | 69.62 |
| P2/Q2 | 1,372 | 489 | 404 / 968 / 0 / 0 | **0.879%** | 41.55 | 9.72 | 70.09 |
| P3/Q3 | 1,386 | 516 | 208 / 1,178 / 0 / 0 | 1.001% | 77.99 | 32.55 | 147.91 |
| P4/Q3 | 1,386 | 516 | 248 / 1,138 / 0 / 0 | 1.026% | 95.95 | 150.17 | 298.00 |

P3 and P4 used the same cubic mesh. Both took longer to solve and gave slightly higher band errors than P2/Q2. These errors include propagation in the Yee host and transmission across the interface. For the isolated DGTD calculation, see the [standalone sphere](../pec_sphere/README.md).

## What changed between runs

The starting mesh uses `DGTDMesh("coarse", max_frequency=6e9)` with 1,261 tetrahedra. The default `geometry_order="auto"` sets the polynomial map degree Q to the field degree P up to cubic. Higher-order nodes can lie on a straight element. Only elements whose geometry departs from the affine map count as curved.

With `mesh_refinement=True`, one short P1 pilot locates regions for local refinement. The solver checks the proposed work against the default budget, then starts the production fields from zero. All four proposals were accepted. The pilot retains the requested map degree, so different Q values can lead to different final meshes. The four-level limit allows steps h, 2h, 4h and 8h. Each tetrahedron uses a step permitted by the stability and source constraints.

For each of seven frequencies from 2 to 5 GHz, the error is the relative L2 norm of the difference in linear RCS against PEC Mie theory over 61 angles in each of the two principal planes. The table gives the RMS of those seven errors. The extractor checks incident power, finite scattering samples, mesh identity across repeats and the complete time record.

Each row is one double-precision CUDA run on an NVIDIA GeForce RTX 4070 Laptop GPU with Gmsh 4.15.2. Refinement includes the pilot and candidate mesh evaluation. Solve measures the production time loop. Total includes setup, refinement, stepping and output. Other checks shared the machine, so the timings are indicative and should be repeated on an idle device for performance measurements.

[Run data, tier counts and mesh hashes](results/orders.csv) · [Linear RCS cuts and Mie reference](results/orders_rcs.csv)

## Straight and curved geometry

At P2, automatic geometry reduced the band RMS error by 83.1% compared with Q1. The CPU solve time rose by 23.4%. Each run started from the same coarse sizing prescription. The Q1 pilots selected 1,315 tetrahedra at every field order, while Q2 and Q3 led to different meshes. The comparison therefore includes the effect of refinement. P1 uses the same Q1 run in both columns.

![RCS accuracy and production solve times for straight and automatically selected geometry](figures/geometry.png)

| Field | Auto | Q1 error | Auto error | CPU Q1 (s) | CPU auto (s) | CUDA auto (s) |
|---|---|---:|---:|---:|---:|---:|
| P1 | Q1 | 4.550% | 4.550% | 9.60 | 9.60 | 4.99 |
| P2 | Q2 | 5.216% | 0.879% | 65.32 | 80.62 | 9.72 |
| P3 | Q3 | 5.187% | 1.001% | 249.60 | 323.84 | 32.55 |
| P4 | Q3 | 5.127% | 1.026% | 638.09 | 717.56 | 150.17 |

The CPU runs used four OpenMP threads on an Intel Core i9-13900H. For each automatic geometry order, the CPU and CUDA runs had identical mesh hashes. The largest relative L2 difference in their complex far fields across all four orders was 5.56 × 10⁻¹⁶. The CPU-only straight-sided controls at P2–P4 have no paired CUDA run in this study.

## Reproduce the order study

Run from the repository root in fresh directories. Omit `--gpu 0` for OpenMP. Add `--no-refinement` to the runner for a separate fixed-mesh control. The order plotter expects adaptive runs.

```console
python -m testing.dgtd.pec_sphere.run_orders --modes subgrid --gpu 0 --output runs/subgrid_pec_sphere/orders
python -m testing.dgtd.pec_sphere.run_orders --modes subgrid --linear-controls --output runs/subgrid_pec_sphere/cpu
python -m testing.dgtd.pec_sphere.plot_orders --mode subgrid --runs runs/subgrid_pec_sphere/orders runs/subgrid_pec_sphere/cpu
```

The order plotter writes the tables and figures in `subgrid/` under the first run directory. Pass `--output DIRECTORY` to write directly to a different directory. With no `--runs`, it reads the checked-in tables in `results/` and redraws `figures/orders.png` and `figures/geometry.png`.

For a single case, run `python -m examples.dgtd_subgrid.pec_sphere.run_dgtd --order 2 --gpu 0`. Use `--geometry-order 1` for straight tetrahedra, `--no-mesh-refinement` to disable the pilot or `--empty` for a vacuum control. Use a separate output directory for each case.

## Interface matching at P2/Q2

The five pilots independently selected the same mesh and the same time levels. The 404 electric elements at h and 968 at 2h advanced on identical schedules. The shared Yee edges and adjacent magnetic samples stayed on the fine clock, with 16 fine steps per host step. A separate 3:1 refined Yee subgrid voxelized the sphere. All six runs used the same host time step, excitation and exterior observation surface.

![Angular RCS errors, band RMS and H-plane cuts against Mie theory](figures/comparison.png)

| Requested setting or reference | Resolved interface | Exterior Yee rows | Band RMS error |
|---|---|---:|---:|
| `none` | Whitney | 1 | 2.162% |
| `compact` | Compact | 3 | 1.170% |
| `broadband` | Broadband | 4 | 0.879% |
| `broadband-phase` | Broadband with phase correction | 4 | **0.843%** |
| `auto` | Broadband | 4 | 0.879% |
| Refined Yee grid (3:1) | HSG | — | 9.121% |

Broadband matching reduced the band RMS error by 59.3% relative to the Whitney interface. The optional phase correction reduced it by a further 4.1% for this axial illumination. The `auto` and `broadband` samples were identical at all angles and frequencies. To compare oblique plane waves in an empty box, see [interface matching](../subgrid_interface_matching/README.md).

[Angular samples](results/comparison.csv) · [Run metadata](results/run_summary.csv)

```console
python -m testing.dgtd.subgrid_pec_sphere.run_matching --gpu 0 --output runs/subgrid_pec_sphere/matching
python -m testing.dgtd.subgrid_pec_sphere.plot --runs runs/subgrid_pec_sphere/matching
```

The matching plotter writes the CSV files and figure to the run directory unless you pass `--output DIRECTORY`. Without `--runs`, it reads the checked-in comparison from `results/` and redraws `figures/comparison.png`.

The runner checks the mesh hash after each solve. If pilot decisions differ on another system, run again in a new directory with `--no-refinement` to hold the starting mesh fixed.

## Conductive and dispersive dielectric spheres

The dielectric cases default to a host Courant factor of 0.5. Use `--dielectric` for the high-frequency relative permittivity and `--conductivity` for electric conductivity in S/m. Conductivity defaults to zero. For one Debye pole, pass the permittivity increment and the relaxation time in picoseconds to `--debye`. The two options can be combined. Dielectric cases use a 3.2 ns record. The following commands keep each comparison in its own directory.

```console
python examples/dgtd_subgrid/pec_sphere/run_dgtd.py --gpu 0 --dielectric 4 --conductivity 0.1 --output runs/subgrid_pec_sphere/conductive
python testing/dgtd/subgrid_pec_sphere/plot.py --runs runs/subgrid_pec_sphere/conductive --output runs/subgrid_pec_sphere/conductive
python examples/dgtd_subgrid/pec_sphere/run_dgtd.py --gpu 0 --dielectric 2 --debye 2 40 --output runs/subgrid_pec_sphere/debye
python testing/dgtd/subgrid_pec_sphere/plot.py --runs runs/subgrid_pec_sphere/debye --output runs/subgrid_pec_sphere/debye
```

The plotter reads the sphere's constitutive law from the DGTD HDF5 metadata. With the $e^{j\omega t}$ convention, it evaluates the analytical Mie series at each frequency using

$$\epsilon_r^*(f)=\epsilon_\infty+\frac{\sigma}{j\omega\epsilon_0}+\frac{\Delta\epsilon_r}{1+j\omega\tau},\quad\omega=2\pi f.$$

The final term vanishes for the conductivity-only example. Both comparisons use the DGTD result and the corresponding analytical reference.

The [closed-cavity benchmark](../subgrid_stability/README.md) measures long-term energy stability in lossless media.

## Local time stepping

The [gap benchmark](run_gap.py) adds a 1.2 mm PEC cube 0.25 mm above the north pole of the sphere. Only a small part of the mesh needs the step imposed by the gap. The cube changes the scattering problem, so this comparison uses the complex exterior fields of the same geometry with uniform Verlet as its reference.

```console
python testing/dgtd/subgrid_pec_sphere/run_gap.py --gpu 0 --lts-levels 2 --output runs/subgrid_gap2
python testing/dgtd/subgrid_pec_sphere/run_gap.py --gpu 0 --lts-levels 3 --output runs/subgrid_gap3
python testing/dgtd/subgrid_pec_sphere/run_gap.py --gpu 0 --output runs/subgrid_gap
```

The runner checks the mesh hashes, host clocks and backends, then writes `comparison.json`. The relative difference is the L2 norm of the complex field difference divided by the uniform-step norm, using both polarizations, all angles and all seven frequencies. The timing ratio uses the solver loop. Choose a fresh directory for each timing repeat.

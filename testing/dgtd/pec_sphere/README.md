# PEC sphere in standalone DGTD

For one calculation, follow the [runnable sphere model](../../../examples/dgtd/pec_sphere/README.md). The comparisons below use the same scene builder.

**P4/Q3 gave the lowest band RMS RCS error, 0.056%, in this LTS-AB3 order sweep.** A z-polarized Ricker plane wave centered at 3.5 GHz travels along +x and illuminates a 16 mm radius PEC sphere in vacuum. The standalone domain is a 90 mm cube with a 15 mm PML. A 40 mm total-field/scattered-field box injects the pulse. A 42 mm near-to-far-field box samples the upwind flux from both sides of each interior face over 2.4 ns. A 50 mm vacuum partition keeps injection elements clear of the absorber.

![Frequency-dependent angular RCS error and actual local time steps](figures/orders.png)

| Field / geometry | Tetrahedra | Curved | Counts at h / 2h / 4h / 8h | RMS error | Refinement (s) | Solve (s) | Total (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| P1/Q1 | 7,790 | 0 | 1,395 / 4,374 / 1,763 / 258 | 5.323% | 10.80 | 6.16 | 22.36 |
| P2/Q2 | 8,083 | 935 | 1,462 / 2,438 / 3,717 / 466 | 0.264% | 10.88 | 15.57 | 30.50 |
| P3/Q3 | 8,096 | 959 | 1,448 / 1,644 / 4,418 / 586 | 0.143% | 23.69 | 62.14 | 94.06 |
| P4/Q3 | 8,096 | 959 | 1,448 / 1,642 / 4,292 / 714 | **0.056%** | 42.98 | 208.56 | 268.68 |

P3 and P4 used the same cubic mesh. P4 reduced the band RMS error by 61.1% relative to P3. Its solve took 3.36 times as long in these runs. The step size and tier assignments changed with field order. For the sphere embedded in a Yee host, see the [subgrid study](../subgrid_pec_sphere/README.md).

## What changed between runs

The starting mesh uses `DGTDMesh("coarse", max_frequency=6e9)` with 6,460 tetrahedra. The default `geometry_order="auto"` sets the polynomial map degree Q to the field degree P up to cubic. Higher-order nodes can lie on a straight element. Only elements whose geometry departs from the affine map count as curved.

With `mesh_refinement=True`, one short P1 pilot locates regions for local refinement. The solver checks the proposed work against the default budget, then starts the production fields from zero. All four proposals were accepted. The pilot retains the requested map degree, so different Q values can lead to different final meshes. The four-level limit allows steps h, 2h, 4h and 8h. Each tetrahedron uses a step permitted by the stability and source constraints.

For each of seven frequencies from 2 to 5 GHz, the error is the relative L2 norm of the difference in linear RCS against PEC Mie theory over 61 angles in each of the two principal planes. The table gives the RMS of those seven errors. The extractor checks incident power, finite scattering samples, mesh identity across repeats and the complete time record.

Each row is one double-precision CUDA run on an NVIDIA TITAN RTX with Gmsh 4.15.2. Refinement includes the pilot and candidate mesh evaluation. Solve measures the production time loop. Total includes setup, refinement, stepping and output. Other checks shared the machine, so the timings are indicative and should be repeated on an idle device for performance measurements.

[Run data, tier counts and mesh hashes](results/orders.csv) · [Linear RCS cuts and Mie reference](results/orders_rcs.csv)

## Reproduce the order study

Run from the repository root in fresh directories. Omit `--gpu 0` for OpenMP. Add `--no-refinement` to the runner for a separate fixed-mesh control. The order plotter expects adaptive runs.

```console
python -m testing.dgtd.pec_sphere.run_orders --modes standalone --gpu 0 --output runs/pec_sphere/orders
python -m testing.dgtd.pec_sphere.plot_orders --mode standalone --runs runs/pec_sphere/orders
```

The plotter puts the tables and figure in `standalone/` under the first run directory. Use `--output DIRECTORY` to write them directly to another directory. With no `--runs`, it reads the checked-in tables in `results/` and redraws `figures/orders.png`.

For a single case, run `python -m examples.dgtd.pec_sphere.run_dgtd --order 2 --gpu 0`. Use `--geometry-order 1` for straight tetrahedra, `--no-mesh-refinement` to disable the pilot or `--empty` for a vacuum control. Use a separate output directory for each case.

## Fixed-spacing control

P1 and P2 used the same straight-sided mesh at each bulk size cap of 8, 6 and 4 mm. The surface target was half the cap. These runs used Q1 geometry, RK4 and no refinement pilot. Three uniform Yee grids provide independent spacing controls. The injection box is 40 mm wide in DGTD and 36 mm in FDTD. The observation box, incident pulse, physical domain and record length are the same.

| Bulk cap | Tetrahedra | P1 RMS error | P2 RMS error |
|---|---:|---:|---:|
| 8 mm | 24,850 | 4.89% | 2.71% |
| 6 mm | 45,877 | 2.62% | 1.44% |
| 4 mm | 119,407 | 1.27% | 0.66% |

At Yee spacings of 1.5, 1 and 0.75 mm, the corresponding FDTD errors were 19.81%, 14.03% and 10.37%. All nine runs used double precision on an NVIDIA TITAN RTX. Repeating the three Yee runs on four OpenMP threads changed the linear RCS by less than 4 × 10⁻¹⁵ of the peak on each grid.

[Surface meshes](figures/meshes.png) · [RCS samples](results/absolute_rcs.csv) · [Errors and timings](results/comparison.csv) · [DGTD mesh hashes and run settings](results/dgtd_runs.json)

Run `python -m testing.dgtd.pec_sphere.plot` to redraw the spacing and angular comparisons from the CSV files in `results/`. The figures go to `figures/pec_sphere/` at the repository root. The mesh panels require HDF5 geometry from the original runs or a fresh sweep. To repeat all nine runs in PowerShell, use the following commands.

```powershell
foreach ($p in 1, 2) {
    foreach ($h in 8, 6, 4) {
        python -m examples.dgtd.pec_sphere.run_dgtd --order $p --size-mm $h --integrator rk4 --geometry-order 1 --no-mesh-refinement --gpu 0 --output runs/sphere_sweep
    }
}
foreach ($h in 1.5, 1, 0.75) {
    python -m testing.dgtd.pec_sphere.run_fdtd --size-mm $h --gpu 0 --output runs/sphere_sweep
}
python -m testing.dgtd.pec_sphere.plot --runs runs/sphere_sweep
```

The [spacing extractor](extract.py) reads filenames with explicit millimeter spacings and writes its CSV files and figures to the run directory. Use `--output DIRECTORY` to select another destination.

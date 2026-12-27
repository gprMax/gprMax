# PEC sphere in standalone DGTD

For one calculation, follow the [runnable sphere model](../../../examples/dgtd/pec_sphere/README.md). The comparisons below use the same scene builder.

**P4/Q3 gave the lowest band RMS RCS error, 0.054%, in this LTS-AB3 order sweep.** A z-polarized Ricker plane wave centered at 3.5 GHz travels along +x and illuminates a 16 mm radius PEC sphere in vacuum. The standalone domain is a 90 mm cube with a 15 mm PML. A 40 mm total-field/scattered-field box injects the pulse. A 42 mm near-to-far-field box records the scattered field over 2.4 ns. A 50 mm vacuum partition keeps injection elements clear of the absorber.

![Frequency-dependent angular RCS error and actual local time steps](figures/orders.png)

| Field / geometry | Tetrahedra | Curved | Counts at h / 2h / 4h / 8h | RMS error | Refinement (s) | Solve (s) | Total (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| P1/Q1 | 6,887 | 0 | 3,439 / 2,910 / 538 / 0 | 5.479% | 29.23 | 7.61 | 46.83 |
| P2/Q2 | 6,949 | 928 | 1,245 / 4,517 / 1,187 / 0 | 0.296% | 23.86 | 61.17 | 98.12 |
| P3/Q3 | 7,094 | 981 | 1,751 / 4,207 / 1,136 / 0 | 0.152% | 65.54 | 229.40 | 314.11 |
| P4/Q3 | 7,094 | 981 | 1,749 / 3,979 / 1,366 / 0 | **0.054%** | 113.30 | 1,004.18 | 1,148.34 |

P3 and P4 used the same cubic mesh. P4 reduced the band RMS error by 64.8% relative to P3. Its solve took 4.38 times as long in these runs. The step size and tier assignments changed with field order. For the sphere embedded in a Yee host, see the [subgrid study](../subgrid_pec_sphere/README.md).

## What changed between runs

The starting mesh uses `DGTDMesh("coarse", max_frequency=6e9)` with 5,735 tetrahedra. The default `geometry_order="auto"` sets the polynomial map degree Q to the field degree P up to cubic. Higher-order nodes can lie on a straight element. Only elements whose geometry departs from the affine map count as curved.

With `mesh_refinement=True`, one short P1 pilot locates regions for local refinement. The solver checks the proposed work against the default budget, then starts the production fields from zero. All four proposals were accepted. The pilot retains the requested map degree, so different Q values can lead to different final meshes. The four-level limit allows steps h, 2h, 4h and 8h. Each tetrahedron uses a step permitted by the stability and source constraints.

For each of seven frequencies from 2 to 5 GHz, the error is the relative L2 norm of the difference in linear RCS against PEC Mie theory over 61 angles in each of the two principal planes. The table gives the RMS of those seven errors. The extractor checks incident power, finite scattering samples, mesh identity across repeats and the complete time record.

Each row is one double-precision CUDA run on an NVIDIA GeForce RTX 4070 Laptop GPU with Gmsh 4.15.2. Refinement includes the pilot and candidate mesh evaluation. Solve measures the production time loop. Total includes setup, refinement, stepping and output. Other checks shared the machine, so the timings are indicative and should be repeated on an idle device for performance measurements.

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

In this earlier study, P1 and P2 used the same straight-sided mesh at each bulk size cap of 8, 6 and 4 mm. The surface target was half the cap. These runs used Q1 geometry, RK4 and no refinement pilot. Three uniform Yee grids provide independent spacing controls.

[Surface meshes](figures/meshes.png) · [RCS samples](results/absolute_rcs.csv) · [Errors and timings](results/comparison.csv) · [DGTD mesh hashes and run settings](results/dgtd_runs.json)

Run `python -m testing.dgtd.pec_sphere.plot` to redraw the spacing and angular comparisons from the archived CSV files in `results/`. The figures go to `figures/pec_sphere/` at the repository root. The mesh panels require the original HDF5 geometry or a fresh sweep. The following PowerShell commands set the historical controls explicitly.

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

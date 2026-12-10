# PEC sphere mesh refinement

A 16 mm radius PEC sphere in vacuum is illuminated along +x with the electric field along z. The benchmark compares staircase Yee FDTD and standalone P2 DGTD against analytical PEC Mie scattering. The matched runs use a 90 mm cube, 15 mm PML, a 42 mm near-to-far box and a 2.4 ns record. The six matched cases use double-precision CUDA on an RTX 4070 Laptop GPU.

[Comparison](comparison.csv) gives single-run solve and wall times, angular RCS errors, and backscatter errors. The angular metric is the relative L2 error in linear RCS over 61 angles in each of two principal planes, computed separately at seven frequencies and combined by an equal-frequency RMS. [Absolute RCS](absolute_rcs.csv) contains the Mie and simulated samples in square metres.

![RCS and solve time](accuracy_and_time.png)

[Principal-plane patterns](../../../images_shared/dgtd_pec_mie_rcs.png) · [Surface meshes](meshes.png)

The DGTD script defines the PEC sphere as a solid, illuminates it through a 40 mm TF/SF box and reads absolute RCS on the 42 mm NTFF box. A 50 mm vacuum box partitions the mesh between the injection surface and the PML.

| P2 bulk mesh cap | Tetrahedra | Band RMS angular RCS error | CUDA time stepping |
| --- | ---: | ---: | ---: |
| 8 mm | 22,552 | 2.57% | 65.52 s |
| 6 mm | 45,550 | 1.43% | 232.01 s |
| 4 mm | 115,854 | 0.67% | 779.24 s |

The finest Yee reference used 0.75 mm cells and gave 10.37% error in 5.58 s of stepping. The [DGTD run records](dgtd_runs.json) give the mesh hashes, time steps, sample counts and wall times for the fixed 2.4 ns runs.

### Checking early stopping

For a separate check on the 8 mm mesh, the solver declaration was

```python
region.add(g.DGTDSolver(field_order=2, convergence=g.DGTDConvergence(interval=0.1e-9)))
```

The seven NTFF frequencies supplied the DFT monitor. With the default DFT tolerance of 0.001 and field-energy tolerance of one part per million, the solver stopped at 2.304 ns after three passing checks. It recorded 9,201 of 9,584 samples. Compared with the full record on the same mesh, the largest relative L2 change in the angular RCS cuts at any frequency was 0.00135%. The CUDA loop took 68.53 s with monitoring and 65.52 s for the fixed window in these single runs.

## Run the solvers

From the repository root, run either solver independently. Both commands write to `runs/pec_sphere` by default. Use `--output DIRECTORY` to change it, omit `--gpu 0` for Cython/OpenMP, or add `--geometry-only` to build the model without time stepping.

```console
python testing/dgtd/pec_sphere/run_dgtd.py --gpu 0
python testing/dgtd/pec_sphere/run_fdtd.py --gpu 0
```

The defaults use a 6 mm bulk DGTD mesh cap and 1 mm Yee spacing. The plot command compares the completed runs in the selected directory with Mie theory. To reproduce the six-mesh refinement study, run the following sweep in PowerShell. Each solve writes its own size-labelled HDF5 file, model log and timing record.

```powershell
foreach ($h in 8,6,4) { python testing/dgtd/pec_sphere/run_dgtd.py --size-mm $h --gpu 0 --output runs/sphere_sweep }
foreach ($h in 1.5,1,0.75) { python testing/dgtd/pec_sphere/run_fdtd.py --size-mm $h --gpu 0 --output runs/sphere_sweep }
```

## Plot the comparison

Redraw the published data, or use `--runs` to read your simulation outputs. Figures are written to `figures/pec_sphere` by default. Use `--output DIRECTORY` to select another destination.

```console
python testing/dgtd/pec_sphere/plot.py
python testing/dgtd/pec_sphere/plot.py --runs runs/pec_sphere
```

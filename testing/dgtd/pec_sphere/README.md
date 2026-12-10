# PEC sphere mesh refinement

A 16 mm radius PEC sphere in vacuum is illuminated along +x with the electric field along z. The benchmark compares staircase Yee FDTD and standalone P2 DGTD against analytical PEC Mie scattering. The matched runs use a 90 mm cube, 15 mm PML, a 42 mm near-to-far box and a 2.4 ns record. The six matched cases use double-precision CUDA on an RTX 4070 Laptop GPU.

[Comparison](comparison.csv) gives single-run solve and wall times, angular RCS errors, and backscatter errors. The angular metric is the relative L2 error in linear RCS over 61 angles in each of two principal planes, computed separately at seven frequencies and combined by an equal-frequency RMS. [Absolute RCS](absolute_rcs.csv) contains the Mie and simulated samples in square metres.

![RCS and solve time](accuracy_and_time.png)

[Principal-plane patterns](../../../images_shared/dgtd_pec_mie_rcs.png) · [Surface meshes](meshes.png)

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

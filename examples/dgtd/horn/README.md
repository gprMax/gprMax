# WR-90 pyramidal horn

Find the input reflection minimum and compare the shape of the main beam from 8 to 12 GHz. The same guide feeds three representations of the flare. The DGTD model uses triangular faces, the FDTD model uses a staircase and the supplied COMSOL reference uses a finite-element mesh.

## Start with the saved results

Run from the directory containing `examples/` with gprMax, Matplotlib and pandas installed. The archived data include the COMSOL samples, so you can plot the comparison immediately.

```console
python -m examples.dgtd.horn.plot
```

Look in `figures/horn/`. In `reflection.png`, a deeper S11 minimum means less energy returns to the feed. In `patterns.png`, zero degrees points along the horn axis. Compare the main beam before the much weaker sidelobes.

## Inspect the mesh and run the model

[run_dgtd.py](run_dgtd.py) builds the guide and flare in Python. It splits each wall into two PEC triangles and places the feed at z = −20 mm. First check the aperture and measurement box in the mesh preview.

```console
python -m examples.dgtd.horn.run_dgtd --geometry-only
```

Open `runs/horn/dgtd.dgtd.vtkhdf` in ParaView or `runs/horn/dgtd.dgtd.msh` in Gmsh. The next two commands solve the model and compare it with the archived FDTD and COMSOL curves. The solver defaults to OpenMP. Add `--gpu 0` to a solver command for CUDA.

```console
python -m examples.dgtd.horn.run_dgtd
python -m examples.dgtd.horn.plot --dgtd runs/horn/dgtd.h5
```

To repeat the [FDTD calculation](run_fdtd.py) too, run both commands below. The plotter reads `dgtd.h5` and `fdtd.h5`, then writes updated tables, figures and a summary to `runs/horn/comparison/`. Pass `--output` to choose a different plot directory.

```console
python -m examples.dgtd.horn.run_fdtd
python -m examples.dgtd.horn.plot --runs runs/horn
```

To inspect the Yee grid before time stepping, add `--geometry-only` to the FDTD command and open `runs/horn/fdtd_geometry.vtkhdf` in ParaView.

## Read the plots

The 22.86 × 10.16 mm waveguide launches the TE10 mode into a 30 mm flare. At its 42 × 32 mm aperture the wave radiates along +z. The [reflection samples](results/s11.csv) have a minimum at 8.4 GHz in all three sweeps. The values are −40.61 dB for FDTD, −40.20 dB for DGTD and −39.34 dB for COMSOL. The circles show the frequencies where a COMSOL solution is available. The lowest sampled value can depend on frequency spacing.

The Yee reference uses automatic mode tracking and midpoint refinement. It added 16 modal solves and used 24 propagating anchors. The 41 measured frequencies stay fixed. The [run summary](results/summary.json) records the active anchor count and policy.

![Reflection at the TE10 feed plane](figures/reflection.png)

The DGTD near-to-far-field transform uses the upwind flux from both sides of 980 interior mesh faces. Across the ten [main-beam comparisons](results/metrics.csv), the largest RMS difference from COMSOL is 0.091 dB.

The [principal-plane cuts](results/far_field_cuts.csv) show directivity every 5°. The E-plane is yz and the H-plane is xz. Compare the peak at boresight and the angle where directivity falls by 3 dB on either side of the peak.

![Directivity in the E- and H-planes from 8 to 12 GHz](figures/patterns.png)

## Try a coupled horn

The [DGTD subgrid model](../../dgtd_subgrid/horn/README.md) reads Gmsh geometry, embeds the horn in a Yee host and lets you move the observation surface onto that host. It also includes a copper-wall variant. Its discretization differs from this standalone comparison.

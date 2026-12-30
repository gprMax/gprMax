# Coax-fed microstrip patch antenna

How close are the solvers at resonance, and do they predict the same radiation pattern? Start with the supplied results, then vary the mesh or recording window and compare your run against the same reference samples.

## Start with the saved results

From the directory containing `examples/`, use the installed gprMax environment with Matplotlib and pandas. The command reads the supplied tables and mesh data, including the COMSOL reference. It runs no simulation.

```console
python -m examples.dgtd.microstrip_patch.plot
```

Open `figures/microstrip_patch/`. Start with `mesh.png` to compare how each solver represents the circular feed. Then inspect the reflection minimum in `reflection.png` and the two principal cuts in `patterns.png`.

## Inspect the geometry and run it

[run_dgtd.py](run_dgtd.py) and [run_fdtd.py](run_fdtd.py) both read [geometry.json](geometry.json) beside the scripts. Keep this file with the example. Check the mesh before starting a full 5 ns calculation. The small elements near the feed limit the time step.

```console
python -m examples.dgtd.microstrip_patch.run_dgtd --geometry-only
```

Open `runs/microstrip_patch/dgtd.dgtd.vtkhdf` in ParaView or `dgtd.dgtd.msh` in Gmsh. Check that the pin contacts the patch and the feed aperture spans the coax bore. Run the full model with the default OpenMP backend or append `--gpu 0` to a solver command for CUDA.

```console
python -m examples.dgtd.microstrip_patch.run_dgtd
python -m examples.dgtd.microstrip_patch.plot --dgtd runs/microstrip_patch/dgtd.h5
```

This combines your DGTD file with the archived FDTD and COMSOL data. To regenerate the Yee results too, run the FDTD model and use the output directory. The plotter expects both solver files plus `patch_feed.modes.h5` and `patch_voxels.h5` from FDTD.

```console
python -m examples.dgtd.microstrip_patch.run_fdtd
python -m examples.dgtd.microstrip_patch.plot --runs runs/microstrip_patch
```

The new tables, mesh and plots go to `runs/microstrip_patch/comparison/`. Use `--output` to redirect them. For a fresh COMSOL comparison, pass `--fem` with the raw Numeric port exports before renormalization. Keep `port_mesh.csv` beside the first export. The input must include the real and imaginary parts of S11 and of Ex, Ey and Ez for each frequency and angle.

## Model dimensions

A coaxial probe feeds a rectangular PEC patch on a finite FR-4 board. The comparison uses one [geometry specification](geometry.json) for COMSOL, gprMax FDTD and gprMax DGTD. All three measure reflection at the same cross-section of the coax, 5 mm below the substrate. The common reference impedance is 50 Ω.

| Quantity | Model value |
| --- | --- |
| Substrate | 43.4 × 37.4 × 2 mm, relative permittivity 4.4, conductivity 0.005 S/m |
| Patch | 17.4 × 24.4 × 1 mm PEC, centred at (−4.7, 0) mm |
| Ground | Same footprint as the substrate, 1 mm PEC |
| Coax | Air dielectric, 2 mm pin radius, 4.6 mm bore radius, probe at (0, 0) mm |
| Frequency range | 3–5.5 GHz, 23 reflection samples and 11 radiation frequencies |

To inspect the Yee grid before time stepping, add `--geometry-only` to the FDTD command and open `runs/microstrip_patch/fdtd_geometry.vtkhdf` in ParaView.

## Read the plots

The circles in the feed cross-sections mark the nominal pin and bore. Inspect how the Yee grid approximates the circular edges and how the DGTD mesh follows them.

![Patch outline and coaxial port discretizations](figures/mesh.png)

Zoom in on the [reflection samples](results/s11.csv) near 3.7 GHz. The lowest sampled DGTD reflection was −28.39 dB at 3.725 GHz, one 25 MHz sample above the COMSOL and FDTD minima. The fixed 5 ns recording window can affect the depth of a narrow dip.

![Input reflection across the sweep and near resonance](figures/reflection.png)

DGTD samples the upwind flux across the 1,368 paired faces of the Huygens box. The [radiation patterns](figures/patterns.png) use one normalization for each pair of xz and yz cuts. This preserves the relative levels between the two planes. See the [angular samples](results/patterns.csv) for the complete set of frequencies.

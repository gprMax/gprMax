# WR-90 pyramidal horn

A 22.86 × 10.16 mm vacuum guide feeds a 30 mm long PEC flare with a 42 × 32 mm aperture. The common TE10 reference plane lies 12 mm behind the throat. Standalone P2 DGTD used 24,004 tetrahedra, including 3,168 in the virtual feed. The Yee model used 0.635 × 0.635 × 1 mm cells and staircased walls. COMSOL used a frequency-domain quadratic Nédélec discretization and spherical PML. The E-plane is yz, the H-plane is xz and boresight is +z.

![Directivity in the principal planes from 8 to 12 GHz](patterns.png)

![Complex port reflection plotted in dB](reflection.png)

[Complex reflection](s11.csv) contains 41 gprMax bins and ten solved COMSOL frequencies, including five near the reflection minimum. [Angular samples](far_field_cuts.csv) give directivity every 5°. [Beam and power metrics](metrics.csv) include the main-beam error and the ratio of radiated to accepted power. [Timings](solve_times.csv) distinguish the broadband CUDA loops from the five-frequency COMSOL CPU sweep and its separate pattern export. The comparison uses the retained FEM samples in these tables.

The DGTD script defines the horn walls as PEC sheets, solves for the feed mode on the aperture mesh and terminates its virtual guide with PML. All 41 modal reflection bins passed the power and coefficient validity checks. Across the two principal planes and five far-field frequencies, the main-beam RMS difference from COMSOL was 0.020–0.118 dB. The ratio of radiated to accepted power ranged from 0.9952 to 1.0027. The CUDA time loop took 101.15 s for 15,623 samples. [DGTD run metadata](dgtd_run.json)

## Run the solvers

From the repository root, run either solver independently. Both commands write to `runs/horn` by default. Use `--output DIRECTORY` to change it, omit `--gpu 0` for Cython/OpenMP, or add `--geometry-only` to build the model without time stepping.

```console
python testing/dgtd/horn/run_dgtd.py --gpu 0
python testing/dgtd/horn/run_fdtd.py --gpu 0
```

## Plot the comparison

Redraw the published data, or use `--runs` to read your simulation outputs. Figures are written to `figures/horn` by default. Use `--output DIRECTORY` to select another destination.

```console
python testing/dgtd/horn/plot.py
python testing/dgtd/horn/plot.py --runs runs/horn
```

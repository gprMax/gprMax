# WR-90 pyramidal horn

A 22.86 × 10.16 mm vacuum guide feeds a 30 mm long PEC flare with a 42 × 32 mm aperture. The common TE10 reference plane lies 12 mm behind the throat. Standalone P2 DGTD used 21,845 tetrahedra. The Yee model used 0.635 × 0.635 × 1 mm cells and staircased walls. COMSOL used a frequency-domain quadratic Nédélec discretization and spherical PML. The E-plane is yz, the H-plane is xz and boresight is +z.

![Directivity in the principal planes from 8 to 12 GHz](patterns.png)

![Complex port reflection plotted in dB](reflection.png)

[Complex reflection](s11.csv) contains 41 gprMax bins and ten solved COMSOL frequencies, including five near the reflection minimum. [Angular samples](far_field_cuts.csv) give directivity every 5°. [Beam and power metrics](metrics.csv) include the main-beam error and the ratio of radiated to accepted power. [Timings](solve_times.csv) distinguish the broadband CUDA loops from the five-frequency COMSOL CPU sweep and its separate pattern export. The comparison uses the retained FEM samples in these tables.

## Reproduce

Redraw the published curves.

~~~console
python -m testing.dgtd.horn.plot --output figures/horn
~~~

Recalculate the two gprMax curves from the repository root. Use a fresh output directory. The comparison checks the power-validity masks and writes fresh complex S11 and angular samples beside the figures.

~~~console
python -c "from pathlib import Path; Path('runs/horn').mkdir(parents=True, exist_ok=True)"
python -m examples.features.subgrids.dgtd_horn --gpu 0 --preset coarse --output runs/horn/dgtd
python -m testing.dgtd.horn.run_fdtd --gpu 0 --output runs/horn/fdtd
python -m testing.dgtd.horn.plot --dgtd runs/horn/dgtd.h5 --fdtd runs/horn/fdtd.h5 --output runs/horn/comparison
~~~

Omit `--gpu 0` for the Cython/OpenMP solver.

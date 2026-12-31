# Scatter a plane wave from a PEC sphere in standalone DGTD

Illuminate a perfectly conducting sphere of radius 16 mm with a 3.5 GHz
Ricker pulse travelling along +x. A 90 mm tetrahedral domain surrounds the sphere. The injection box is 40 mm wide. The 42 mm observation box uses the upwind flux from the two tetrahedra sharing each face. It samples the scattered field before it enters the 15 mm absorber.

## Run a single case

Use gprMax, Gmsh, NumPy, h5py, SciPy and Matplotlib. From the directory
containing `examples/`, run

```console
python -m examples.dgtd.pec_sphere.run_dgtd --output runs/sphere
python -m examples.dgtd.pec_sphere.plot_rcs runs/sphere/dg_p2_coarse.h5
```

The CPU run can take several minutes. Add `--gpu 0` for CUDA. Both use
P2 fields, quadratic geometry and LTS-AB3 with up to four step sizes.
The `coarse` preset uses a 6 GHz mesh design frequency. A short P1 pilot
selects regions for one refinement pass before the 2.4 ns solve.

Use `--geometry-only` to preview the starting mesh. This skips the pilot
and the solve. After a full run, check `runs/sphere/dg_p2_coarse.json`
for the final element count and mesh hash. The shared
[plotter](plot_rcs.py) reads the completed HDF5 file.

## Read the angular cuts

![Calculated and analytical scattering cuts at 3.5 GHz](figures/rcs.png)

Open `runs/sphere/rcs.png`. The two cuts start in the forward direction
and end at 180° in backscatter. The stored radar cross section is in m².
The plot converts it to mm². In the illustrated double-precision CUDA run
with Gmsh 4.15.2, the pilot refined the starting mesh from 6,460 to
8,083 tetrahedra. The final mesh can vary with the mesher and pilot.
At 3.5 GHz the [saved cuts](results/rcs.csv) give relative L2 errors
against the Mie series of 0.182% in the H plane and 0.186% in the E plane.

The plotter checks that the incident power supports a valid RCS at
3.5 GHz. For a broadband comparison, read `ntff/box/frequency/band/rcs_valid`
first. Bins with insufficient incident power contain `NaN` in the RCS cuts.

To compare CPU and CUDA, repeat the run with `--gpu 0` in a fresh
output directory and check that both mesh hashes match. Read
`ntff/box/frequency/band/far_field/cuts/fields/rcs` from each HDF5 file.
Across all seven frequencies and both planes on the 8,083-element mesh,
`abs(cpu - cuda).max() / cpu.max()` was 8.55 × 10⁻¹⁵ in double precision.

Inspect [build_scene](run_dgtd.py). Change the mesh or field order and
repeat in a fresh directory. For a comparison with the same pulse, radius
and sampling angles, run the [other solver configuration](../../dgtd_subgrid/pec_sphere/).

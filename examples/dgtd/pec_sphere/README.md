# Scatter a plane wave from a PEC sphere in standalone DGTD

Illuminate a perfectly conducting sphere of radius 16 mm with a 3.5 GHz
Ricker pulse travelling along +x. A 90 mm tetrahedral domain surrounds the sphere. The injection box is 40 mm wide. The 42 mm observation box samples the scattered field before it enters the 15 mm absorber.

## Run a single case

Use gprMax, Gmsh, NumPy, h5py, SciPy and Matplotlib. From the directory
containing `examples/`, run

```console
python -m examples.dgtd.pec_sphere.run_dgtd --output runs/sphere
python -m examples.dgtd.pec_sphere.plot_rcs runs/sphere/dg_p2_coarse.h5
```

The CPU run uses second-order fields and can take several minutes. Add
`--geometry-only` to the first command to inspect the mesh without solving,
or `--gpu 0` for a CUDA solve. Only a completed solve supplies the HDF5
file for the shared [plotter](../../dgtd/pec_sphere/plot_rcs.py).

## Read the angular cuts

![Calculated and analytical scattering cuts at 3.5 GHz](figures/rcs.png)

Open `runs/sphere/rcs.png`. The two cuts start in the forward direction
and end at 180° in backscatter. The stored radar cross section is in m².
The plot converts it to mm². In the illustrated CPU run the relative L2
errors against the Mie series were 0.112% and 0.188% in the H and E planes,
respectively. These are single-frequency measurements on one mesh.

The plotter checks that the incident power supports a valid RCS at
3.5 GHz. For a broadband comparison, read `ntff/box/frequency/band/rcs_valid`
first. Bins with insufficient incident power contain `NaN` in the RCS cuts.

Inspect [build_scene](run_dgtd.py). Change the mesh or field order and
repeat in a fresh directory. For a comparison with the same pulse, radius
and sampling angles, run the [other solver configuration](../../dgtd_subgrid/pec_sphere/).

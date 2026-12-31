# Scatter a plane wave from a PEC sphere in a DGTD subgrid

Illuminate a perfectly conducting sphere of radius 16 mm with a 3.5 GHz
Ricker pulse travelling along +x. A 40 mm tetrahedral box fits the curved wall. The Cartesian host launches the plane wave and measures the outgoing field. The return crosses the coupling surface on the way to the monitor.

## Run a single case

Use gprMax, Gmsh, NumPy, h5py, SciPy and Matplotlib. From the directory
containing `examples/`, run

```console
python -m examples.dgtd_subgrid.pec_sphere.run_dgtd --output runs/coupled_sphere
python -m examples.dgtd.pec_sphere.plot_rcs runs/coupled_sphere/dgtd_subgrid_p2.h5
```

The CPU run uses second-order fields and can take several minutes. Add
`--geometry-only` to the first command to inspect the mesh without solving,
or `--gpu 0` for a CUDA solve. Only a completed solve supplies the HDF5
file for the shared [plotter](../../dgtd/pec_sphere/plot_rcs.py).

## Read the angular cuts

![Calculated and analytical scattering cuts at 3.5 GHz](figures/rcs.png)

Open `runs/coupled_sphere/rcs.png`. The two cuts start in the forward direction
and end at 180° in backscatter. The stored radar cross section is in m².
The plot converts it to mm². The illustrated CPU run used 1,379 tetrahedra
with P2 fields and quadratic geometry. At 3.5 GHz the relative L2 errors
against the Mie series were 0.346% in the H plane and 0.610% in the E plane.
The [angular samples](results/rcs.csv) give both cuts and the Mie reference.

The Yee host checks for nonzero incident power by default. The plotter
checks that the 3.5 GHz RCS samples are finite. For a broadband comparison
with the standalone DGTD power threshold, add `rcs_incident_floor_db=-40`
to `KSIRFrequencyTransform` in [host.py](host.py). The host then writes
`ntff/box/frequency/band/rcs_valid`. Use only frequencies with a true flag.

Inspect [build_scene](run_dgtd.py). Change the mesh or field order and
repeat in a fresh directory. For a comparison with the same pulse, radius
and sampling angles, run the [other solver configuration](../../dgtd/pec_sphere/).

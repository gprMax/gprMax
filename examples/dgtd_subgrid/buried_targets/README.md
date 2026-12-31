# One DGTD subgrid around two buried targets

Start with [targets.py](targets.py) to see which objects belong on the
Yee grid and which go inside the subgrid. The commands below use
[run.py](run.py), which also builds the comparison models.

Run from the directory containing `examples/` with gprMax, Gmsh, h5py,
NumPy and Matplotlib installed.

```console
python -m examples.dgtd_subgrid.buried_targets.run
python -m examples.dgtd._shared.plot_ascan targets.h5
```

The model places a 1.5 GHz transmitter and receiver in air
above conductive soil. A 5 mm Yee grid carries the pulse to a DGTD
subgrid containing a metal cylinder and an air-filled void. Soil on both
sides of the subgrid boundary allows automatic broadband matching. The outer
PML belongs to the Yee grid.

![Host grid, buried objects and refined triangles](figures/targets_mesh.png)

The `coarse` preset sets the initial mesh size. With
`mesh_refinement=True` a short pilot chooses where to refine and
how small to make the triangles. Set it to `False` to skip the pilot.
The Yee spacing stays at 5 mm in both cases. With Gmsh 4.15.2,
the subgrid grew from 266 to 275 triangles. The production run uses
P2 fields, curved Q2 elements and local Verlet steps. The plotter reads
the accepted mesh from `targets.h5`. Crosses mark refinement targets.

![Total electric field at the air receiver](figures/targets_ascan.png)

Read `rxs/rx1/Ez` on the host clock. The recorded field includes the
direct pulse, ground reflection and both target responses. Repeat with
`scene(target=False)` to leave just soil in the subgrid.

## Compare accuracy and CPU time

```console
python -m examples.dgtd_subgrid.buried_targets.compare --output comparison
```

Allow time for two high-order reference models and their controls.
The optional `--reference-gpu 0` runs only these four solves on CUDA.
The [comparison](compare.py) measures three double-precision target
runs per method on two CPU threads, including setup and output. It
writes `summary.csv`, `echoes.csv` and `comparison.png`. Compare the
[recorded echoes](results/echoes.csv) and [timings](results/summary.csv)
with the results from your own machine.

![Background-subtracted echo, residuals, error and CPU time](figures/comparison.png)

Each method uses its own soil-only control. All ten recordings are
linearly interpolated onto the same 2 ps grid before subtraction. The
full-record error includes any residuals from changing the mesh or
interpolating traces with different time steps. The CPU results here
use the two archived CUDA echoes as references. Both use full P4 DGTD
with Q3 geometry and a 3 GHz design frequency. The reference uses the
`extra_fine` preset and automatic refinement. The relative L2 difference
between that echo and a second P4 calculation with the `finer` preset
was 0.00033%. The 5 mm FDTD, coupled and standalone P2 results differed
from the reference by 18.32%, 2.74% and 1.02%, respectively. These
numbers describe this shot and resolution.

For one buried cylinder on a full triangular mesh, see the
[standalone example](../../dgtd/buried_cylinder/).

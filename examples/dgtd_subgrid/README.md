# FDTD with DGTD subgrids

Keep the regular grid around the antennas and use a fitted triangular
mesh around a metal cylinder and an air void. From the directory containing `examples/`,
run a single shot with gprMax, Gmsh, h5py, NumPy and Matplotlib installed.

```console
python -m examples.dgtd_subgrid.buried_targets.run
python -m examples.dgtd._shared.plot_ascan targets.h5
```

Open `targets_mesh.png` and `targets_ascan.png`. The
[two-target comparison](buried_targets/) measures accuracy and runtime
against full DGTD and FDTD. The [pipe guide](buried_pipe/) shows
how to repeat the shot along a line and measure the earliest return.
Compare with the [standalone calculation](../dgtd/buried_pipe/).

| Case | What to look for |
|---|---|
| [Two buried targets](buried_targets/) | Compare the echo error and CPU cost of three grids. |
| [Buried pipe](buried_pipe/) | Follow the reflected pulse across the interface. |
| [PEC sphere](pec_sphere/) | Read radar cross section on the host grid. |

Keep the neighbouring [standalone cases](../dgtd/) and `rcs/` directory
with this folder. They supply shared helpers and the analytical reference.
For the long-time stability study see `testing/dgtd/subgrid_stability`
in the source checkout.

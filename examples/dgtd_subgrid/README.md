# FDTD with DGTD subgrids

Keep the regular grid around the antennas and use a fitted triangular
mesh around a buried pipe. From the directory containing `examples/`,
run a single shot with gprMax, Gmsh, h5py, NumPy and Matplotlib installed.

```console
python -m examples.dgtd_subgrid.buried_pipe.run --single --output runs/coupled_centre
```

Open `runs/coupled_centre/trace.png`. The [pipe guide](buried_pipe/) shows
how to repeat the shot along a line and measure the earliest return.
Compare with the [standalone calculation](../dgtd/buried_pipe/).

| Case | What to look for |
|---|---|
| [Buried pipe](buried_pipe/) | Follow the reflected pulse across the interface. |
| [Dielectric sphere](dielectric_sphere/) | Measure the fields inside and beyond the target. |
| [PEC sphere](pec_sphere/) | Read radar cross section on the host grid. |
| [Pyramidal horn](horn/) | Check a CAD mesh and excite its guide. |
| [Air and soil](layers/) | Send a pulse across a material boundary. |
| [Moving transmitter](scan/) | Select an interface profile for a scan. |
| [Two inserts](multiple_patches/) | Follow a pulse through separate DGTD regions. |

Keep the neighbouring [standalone cases](../dgtd/) and `rcs/` directory
with this folder. They supply shared helpers and the analytical reference.
For the long-time stability study see `testing/dgtd/subgrid_stability`
in the source checkout.

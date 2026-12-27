# Distribute one 3D DGTD simulation across CPU ranks

A pulsed electric dipole illuminates a lossy slab. Each MPI rank advances
part of the same tetrahedral mesh and exchanges face data with its
neighbors. Rank zero writes the combined result.

Use gprMax with Gmsh, an MPI runtime and a matching `mpi4py`. The
[script](dgtd_mpi.py) reads the MPI communicator size even for the
single-process run. From the directory containing `examples/`, run

```bash
python -m examples.dgtd.mpi.dgtd_mpi --output serial
mpiexec -n 2 python -m examples.dgtd.mpi.dgtd_mpi --output parallel
```

The second command partitions along x. Each rank uses one OpenMP thread
by default. Set `--threads` to change the number per rank. This case
uses fixed-duration RK4 stepping.

Inspect `serial.h5` and `parallel.h5`. The `backend` attribute on `dgtd`
should read `OpenMP` and `MPI+OpenMP` respectively. Compare the same
physical quantities from the two files.

```python
import h5py
import numpy as np

with h5py.File("serial.h5") as a, h5py.File("parallel.h5") as b:
    for path in ("rxs/rx1/Ez", "rxs/rx1/Hy", "rxs/rx1/Iz", "sar/sample/tags/slab/mass_average_sar"):
        print(path, np.max(np.abs(a[path][:] - b[path][:])))
```

The first three differences compare electric field, magnetic field and
loop current behind the slab. The last compares mass-averaged specific
absorption rate in W/kg at 0.5 and 1 GHz. Differences should be small
relative to each signal. This short run is a partitioning check, and
communication overhead can dominate its runtime.

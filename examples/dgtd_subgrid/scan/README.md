# Choose an interface profile for a moving transmitter

The [scan](dgtd_scan.py) moves the source 5 mm closer to a fixed DGTD
subgrid at each shot. The receiver stays at x = 90 mm. First check how
many clear Yee cell rows remain around the subgrid.

From the directory containing `examples/`, run with gprMax and Gmsh
available.

```bash
python -m examples.dgtd_subgrid.scan.dgtd_scan --preview
```

Open `scan_TM_auto.dgtd.scan.json`. Each entry in `shots` records
`clear_rows`, the available profile and the selection reason. The three
shots leave four, three and two rows. In this model, automatic matching
therefore selects `broadband`, `compact` and `none` in turn. The preview
also writes numbered `.dgtd.msh` and `.dgtd.vtkhdf` geometry files.

To keep one interface treatment across the entire survey, run

```bash
python -m examples.dgtd_subgrid.scan.dgtd_scan --common
```

The limiting third shot sets the common profile to `none`. The DGTD
subgrid still exchanges fields with the host through its geometric
coupling. Only the optional matching correction is disabled. Compare
`rxs/rx1/Ez` in `scan_TM_auto-scan1.h5` through `scan_TM_auto-scan3.h5`.
Check `dgtd` attribute `interface_matching` in each file to confirm the
profile stayed fixed.

## Follow the pulse

The scan records 1.5 ns per shot so the pulse can pass the receiver
even with the shorter 3D time step. The largest absolute field arrives
earlier as the transmitter approaches. Use the receiver clock in each
file to find the peak time, including the half-step offset for `Hz`.

```python
import h5py
import numpy as np

mode = "TM"
field = "Hz" if mode == "TE" else "Ez"
for shot in (1, 2, 3):
    with h5py.File(f"scan_{mode}_auto-scan{shot}.h5") as result:
        trace = result[f"rxs/rx1/{field}"]
        peak = np.argmax(np.abs(trace[:]))
        time = trace.attrs["TimeSampleOffset"] + peak * trace.attrs["SampleInterval"]
        print(f"Shot {shot} peak at {time * 1e9:.3f} ns")
```

Append `--mode TE` or `--mode 3D` to the `--common` command and change
`mode` in the snippet to read those runs.

| Mode | Shot 1 | Shot 2 | Shot 3 |
| --- | ---: | ---: | ---: |
| TM | 0.672 ns | 0.660 ns | 0.637 ns |
| TE | 0.678 ns | 0.655 ns | 0.643 ns |
| 3D | 0.655 ns | 0.636 ns | 0.626 ns |

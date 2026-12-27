# Choose an interface profile for a moving transmitter

The [scan](dgtd_scan.py) moves the source 5 mm closer to a fixed DGTD
insert at each shot. The receiver stays at x = 90 mm. First check how
many clear Yee cell rows remain around the insert.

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
insert still exchanges fields with the host through its geometric
coupling. Only the optional matching correction is disabled. Compare
`rxs/rx1/Ez` in `scan_TM_auto-scan1.h5` through `scan_TM_auto-scan3.h5`.
The peak moves earlier as the transmitter approaches the receiver.
Check `dgtd` attribute `interface_matching` in each file to confirm the
profile stayed fixed.

# Compare cylinder scattering with an analytical solution

A plane wave strikes a cylinder of radius 24 mm. A 188 Ω surface
resistance represents the wall. The solver measures scattering at five
angles at 1.1 GHz. Run from the directory containing `examples/` with
gprMax, Gmsh and SciPy available.

```bash
python -m examples.dgtd.impedance_cylinder.dgtd_impedance_2d --mode TM --output wall
```

Read the table printed after the run. Each row compares the simulated
**scattering width in metres** with the cylindrical harmonic series in
[`analytic_width`](dgtd_impedance_2d.py). At 0° the example gave
0.14977 m versus 0.14982 m analytically. The last column is the signed
relative error. The width is a two-dimensional quantity because the
cylinder extends indefinitely along z.

The five widths in `wall.h5` are stored at
`ntff/box/frequency/s/far_field/ff1/fields/scattering_width`.
The applied surface law is recorded in `dgtd/impedance_models`.

For a TE wave and a DGTD subgrid inside an FDTD host, run

```bash
python -m examples.dgtd.impedance_cylinder.dgtd_impedance_2d --coupled --mode TE --output wall_yee
```

The coupled file stores the same transform under `dgtd/ntff/`. Keep
polarization fixed when comparing solvers. Add `--copper` to use a
frequency-dependent wall. The analytical calculation evaluates the
fitted impedance recorded in the file at 1.1 GHz.

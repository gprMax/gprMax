# Dipole impedance with line and cylindrical feeds

Two 23 mm PEC rods with 4 mm × 4 mm square cross sections face each other
across a 4 mm vacuum gap. In DGTD, a 2.5 GHz Ricker pulse drives a 50 Ω
port through either a regularized line or a fitted cylinder. The physical
feed radius is 0.5 mm. Both DGTD runs use P2 fields and four
levels of local time stepping over 3.5 ns. Yee FDTD uses the same pulse
and represents the cylinder on a Cartesian grid. COMSOL RF solves the
cylindrical feed in the frequency domain.

## Compare the four runs

From the repository root, run the following command with NumPy and
Matplotlib installed. It reads the saved spectra without running a solver.

```console
python -m examples.dgtd.dipole.plot --output comparison.png
```

![Impedance and reflection for the DGTD line and cylinder, FDTD cylinder and COMSOL cylinder](dipole.png)

| Solver and feed | Input impedance at 2.5 GHz | Max. relative difference in Z | Max. absolute difference in complex S11 |
| --- | ---: | ---: | ---: |
| DGTD [regularized line](results/line.csv) | 61.827 + j3.539 Ω | 4.57% | 0.02289 |
| DGTD [fitted cylinder](results/volume.csv) | 61.673 + j3.539 Ω | 4.73% | 0.02396 |
| Yee FDTD [voxelized cylinder](results/fdtd.csv) | 61.417 + j1.806 Ω | 5.60% | 0.03152 |
| COMSOL [fitted cylinder](results/comsol_1.csv) | 63.693 + j1.303 Ω | Reference | Reference |

The table compares both level 2 DGTD runs and the finest Yee grid with
the refined COMSOL solution at nine frequencies from 2 to 3 GHz,
spaced 125 MHz apart. The last panel shows the magnitude of the
difference in complex S11 at those frequencies. No interpolation is
needed.

The two DGTD curves nearly coincide. Across all 41 DGTD samples in the
band, the largest relative impedance difference is **0.34%** with the
cylinder as the reference. The largest absolute difference in complex
S11 is **0.00193**.

## Run the two DGTD models

Install gprMax with DGTD and Gmsh support, h5py, NumPy and Matplotlib.
Start with level 0. Use a distinct output name for each case. To run on
CUDA append `--gpu 0` to each solver command. The default is CPU.

```console
python -m examples.dgtd.dipole.run line0 --feed line --level 0
python -m examples.dgtd.dipole.run volume0 --feed volume --level 0
python -m examples.dgtd.dipole.plot --line line0.csv --volume volume0.csv --output coarse.png
```

The plot uses the saved FDTD and COMSOL spectra by default. Repeat the DGTD runs
at levels 1 and 2 to check mesh sensitivity. [run.py](run.py) builds the same
antenna for both runs. The feed changes in two places.

* `--feed line` supplies `p1`, `p2` and `radius=0.0005`. DGTD reports the
  physical radius in a warning. The 1.8 mm numerical support is wider
  than the physical feed. The solver adds no solid at the line.
* `--feed volume` partitions a cylindrical vacuum region in Gmsh and
  selects it with `gap="feed", polarisation="z"`. The quadratic geometry
  resolves the circular boundary. Use a fitted gap when its shape is known.

The model has a PEC image plane halfway along the gap. Only the positive
half is meshed. It contains half the gap, has a 25 Ω port and uses a
0.25 V incident wave. To recover the full dipole, double `Vtotal` and
keep `Itotal`. The script checks the full 1 V generator waveform against
the sum of terminal voltage and the voltage drop across 50 Ω.

## Run the Yee FDTD model

[run_fdtd.py](run_fdtd.py) places the same 0.5 mm radius cylinder in
the gap and selects it by its `feed` tag. The saved run uses six cells
per millimetre (288 × 288 × 282 cells). The DFT uses the first 3.5 ns
of a 4 ns record. Averaging adjacent voltage samples aligns them with
the current samples before the transform.

```console
python -m examples.dgtd.dipole.run_fdtd fdtd --cells-per-mm 6 --gpu 0
python -m examples.dgtd.dipole.plot --fdtd fdtd.csv
```

Omit `--gpu 0` for a CPU run. For a smaller first run, try
`--cells-per-mm 2`. The grid changes which edges carry current in the
feed. At 2.5 GHz the reactance changed from 3.551 Ω to 1.806 Ω between
five and six cells per millimetre. The finest FDTD result still depends
on grid spacing.

## Run the COMSOL frequency sweep

[run_comsol.py](run_comsol.py) requires COMSOL 6.4, an RF Module license
and the Python package MPh. On Windows, add COMSOL's `lib/win64` and
`bin/win64` directories to `PATH` if Java cannot load the libraries.
Run the frequency sweep and plot it with the saved DGTD and FDTD
spectra.

```console
python -m examples.dgtd.dipole.run_comsol refined.csv --level 1
python -m examples.dgtd.dipole.plot --comsol refined.csv
```

To compare four new spectra, use `fdtd.csv` and `refined.csv` from the
preceding commands and rerun both DGTD models at level 2.

```console
python -m examples.dgtd.dipole.run line2 --feed line --level 2
python -m examples.dgtd.dipole.run volume2 --feed volume --level 2
python -m examples.dgtd.dipole.plot --line line2.csv --volume volume2.csv --fdtd fdtd.csv --comsol refined.csv
```

COMSOL uses quadratic Nédélec edge elements. A uniform axial current
density of 1 A divided by the full disk area fills the 4 mm long
vacuum cylinder. Two magnetic symmetry planes and one electric symmetry
plane reduce the domain to an octant. The full voltage is −4 mm times
the volume average of Ez. The current accounts for the meshed cross
section.

For the mesh check, run `python -m examples.dgtd.dipole.run_comsol base.csv --level 0`.

| FEM mesh | Air / arm / feed targets (mm) | Tetrahedra in octant | In feed |
| --- | --- | ---: | ---: |
| [Base](results/comsol_0.csv) | 11 / 1 / 0.24 | 9,848 | 387 |
| [Refined](results/comsol_1.csv) | 7 / 0.5 / 0.12 | 36,308 | 3,380 |

Refining the COMSOL mesh changed complex impedance by at most 0.92%
relative to the refined result and complex S11 by at most 0.00551.
This measures sensitivity to mesh size. The absolute error remains
unknown. COMSOL uses a second-order scattering boundary on a sphere
of radius 90 mm. DGTD uses a rectangular PML and a finite record.

## Terminal conventions

The CSV columns give frequency in Hz, resistance and reactance in ohms,
and real and imaginary parts of S11 at 50 Ω. These values already refer
to the **full** antenna. The Fourier transform uses a negative exponential.
Use the same feed area and direction, the same gap and the same terminal
reference plane. A different reference impedance changes S11. Compare
the complex values at common frequencies before converting to decibels.
The mesh frequency check can shorten a coarse spectrum at the high end.

## Check mesh sensitivity with DGTD and Yee

The [mesh study](results/refinement.csv) contains 41 frequencies between
2 and 3 GHz for each DGTD mesh and four native Yee grids. The last
column is the absolute change in complex S11 when the record grows
from 3 to 3.5 ns. To repeat the study from a source checkout run one
command for each case, then combine the HDF5 files. The finest Yee case
has 23,390,208 cells. The script runs the cases sequentially.

```bash
for name in line0 line1 line2 volume0 volume1 volume2 yee2 yee4 yee5 yee6
do
    python -m testing.validation.dipole_feeds study --case "$name" --gpu 0
done
python -m testing.validation.dipole_feeds study
```

The digit after `yee` counts cells per millimetre. FDTD voxelizes the
cylindrical gap. Its reactive impedance can vary non-monotonically as
different sets of edges represent the same nominal circle.

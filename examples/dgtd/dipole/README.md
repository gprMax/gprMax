# Dipole impedance with line and cylindrical feeds

Two 23 mm PEC rods with 4 mm × 4 mm square cross sections face each other
across a 4 mm vacuum gap. In DGTD, a 2.5 GHz Ricker pulse drives a 50 Ω
port through either a regularized line or a fitted cylinder. The physical
feed radius is 0.5 mm. Both DGTD runs use P2 fields and four
levels of local time stepping over 3.5 ns. Yee FDTD uses the same pulse
and represents the cylinder on a Cartesian grid. COMSOL RF solves the
cylindrical feed in the frequency domain. CST uses a line port defined
by two points at the centres of the opposing rod faces.

## Compare the five runs

From the repository root, run the following command with NumPy and
Matplotlib installed. It reads the saved spectra without running a solver.

```console
python -m examples.dgtd.dipole.plot --output comparison.png
```

![Input resistance, reactance and reflection from 2 to 3 GHz for the five dipole models](dipole.png)

Markers on the DGTD and FDTD curves show the nine frequencies sampled
by COMSOL. Markers on the CST sweep show the six frequencies that CST
solved directly.

| Solver and feed | Input impedance at 2.5 GHz | Reflection at 2.5 GHz |
| --- | ---: | ---: |
| DGTD [regularized line](results/line.csv) | 61.827 + j3.539 Ω | −19.15 dB |
| DGTD [fitted cylinder](results/volume.csv) | 61.673 + j3.539 Ω | −19.24 dB |
| Yee FDTD [voxelized cylinder](results/fdtd.csv) | 61.417 + j1.806 Ω | −19.68 dB |
| COMSOL [fitted cylinder](results/comsol_1.csv) | 63.693 + j1.303 Ω | −18.35 dB |
| CST [two-point line port](results/cst.csv) | 55.019 + j51.998 Ω | −7.02 dB |

### Why the line port matters

The magnetic field around an ideal line current grows as 1/r near
the axis. If the mesh sets the effective radius, refining it can change
the inductance and hence the input reactance.

DGTD uses singularity subtraction for the line feed. It projects a
smooth current onto the mesh and adds a local circuit correction for
the difference in self-impedance between the 0.5 mm feed and the smooth
distribution. Across 41 frequencies, the DGTD line and fitted cylinder
differ by at most **0.34%** in impedance relative to the cylinder and
**0.00193** in complex S11.

At 2.5 GHz, both DGTD feeds give 3.54 Ω of reactance, compared with
1.81 Ω for FDTD, 1.30 Ω for COMSOL and 52.00 Ω for CST. The CST
tetrahedral solver reports that the specified radius has no effect
on this two-point line port. The results alone cannot tell us whether
CST applies a similar singularity correction.

## Run the two DGTD models

Install gprMax with DGTD and Gmsh support, h5py, NumPy and Matplotlib.
Start with level 0. Use a distinct output name for each case. To run on
CUDA append `--gpu 0` to each solver command. The default is CPU.

```console
python -m examples.dgtd.dipole.run line0 --feed line --level 0
python -m examples.dgtd.dipole.run volume0 --feed volume --level 0
python -m examples.dgtd.dipole.plot --line line0.csv --volume volume0.csv --output coarse.png
```

The plot uses the saved FDTD, COMSOL and CST spectra by default. Repeat the DGTD runs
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

## Run the CST frequency sweep

[run_cst.py](run_cst.py) uses CST Studio Suite 2025 and its Python
libraries. A CST solver license is required. Choose a new directory
for the project and its results. Run the first command in the CST
Python environment and the second in the plotting environment.

```console
python -m examples.dgtd.dipole.run_cst cst_run
python -m examples.dgtd.dipole.plot --cst cst_run/cst.csv
```

The 50 Ω discrete port runs from (0, 0, −2) to (0, 0, 2) mm. CST
uses its tetrahedral frequency-domain solver with automatic mesh
refinement and frequency sampling from 2 to 3 GHz. The `solved` column
marks the six direct samples among the 1,001 points on the exported curve.

CST adapted the mesh at **3 GHz**. Over [seven passes](results/cst_mesh.csv)
the mesh grew from 527 to 4,206 tetrahedra and the reactance rose from
63.75 to 114.80 Ω. The last pass met CST's S-parameter stopping criterion
with a change of 0.0194 in complex S11. Reactance still rose by 7.49 Ω,
from 107.31 to 114.80 Ω. The sweep gives only one mesh result at 2.5 GHz,
so it cannot establish convergence there.

## Run the COMSOL frequency sweep

[run_comsol.py](run_comsol.py) requires COMSOL 6.4, an RF Module license
and the Python package MPh. On Windows, add COMSOL's `lib/win64` and
`bin/win64` directories to `PATH` if Java cannot load the libraries.
Run the frequency sweep and plot it with the other saved spectra.

```console
python -m examples.dgtd.dipole.run_comsol refined.csv --level 1
python -m examples.dgtd.dipole.plot --comsol refined.csv
```

To compare five new spectra, keep the FDTD, CST and COMSOL results from
the preceding commands and rerun both DGTD models at level 2.

```console
python -m examples.dgtd.dipole.run line2 --feed line --level 2
python -m examples.dgtd.dipole.run volume2 --feed volume --level 2
python -m examples.dgtd.dipole.plot --line line2.csv --volume volume2.csv --fdtd fdtd.csv --comsol refined.csv --cst cst_run/cst.csv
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
A different reference impedance changes S11. Compare complex values
at common frequencies before converting to decibels. The script reports
differences from COMSOL at the nine frequencies shared with the
time-domain runs.
A coarse mesh triggers a warning. The CSV still includes the full sweep.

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

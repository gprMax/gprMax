# A radiating dipole with two discrete feeds

The two 23 mm PEC rods have a square cross section of 4 mm × 4 mm and a
4 mm vacuum gap. Choose either a regularized line or a fitted cylinder
of radius 0.5 mm. A 2.5 GHz Ricker pulse drives a 50 Ω port. Both models
use P2 fields and four levels of local time stepping for a 3.5 ns record.

## Compare the saved results

Run from the directory containing `examples/`. The two level 2 CSV files
can be plotted without running either solver.

```console
python -m examples.dgtd.dipole.plot examples/dgtd/dipole/results/line.csv examples/dgtd/dipole/results/volume.csv --output comparison.png
```

![Resistance, reactance, reflection and complex difference](dipole.png)

## Run both feeds

Install gprMax with DGTD and Gmsh support, h5py, NumPy and Matplotlib.
Start with level 0. Use a distinct output name for each case. To run on
CUDA append `--gpu 0` to each solver command. The default is CPU.

```console
python -m examples.dgtd.dipole.run line0 --feed line --level 0
python -m examples.dgtd.dipole.run volume0 --feed volume --level 0
python -m examples.dgtd.dipole.plot line0.csv volume0.csv --output coarse.png
```

Repeat at levels 1 and 2 to check the mesh sensitivity. The plot and
the two saved spectra use level 2. [run.py](run.py) builds the same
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

## Compare with another solver

The CSV columns give frequency in Hz, resistance and reactance in ohms,
and real and imaginary parts of S11 at 50 Ω. These values already refer
to the **full** antenna. The Fourier transform uses a negative exponential.
Use the same feed area and direction, the same gap and the same terminal
reference plane. A different reference impedance changes S11. Compare
the complex values at common frequencies before converting to decibels.
The mesh frequency check can shorten a coarse spectrum at the high end.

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

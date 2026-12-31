# Locate a buried pipe with standalone 2D DGTD

Move a transmitter and receiver together over a metal pipe. The first run
records one electric-field trace, or **A-scan**, directly above the pipe.
The full survey stacks nine traces into a **B-scan**. Look for the point
where the return arrives earliest.

![Center shot, raw A-scan and nine-trace B-scan from the standalone DGTD run](results/scan.png)

## Run the center shot

Use a Python environment with this version of gprMax, Gmsh, NumPy, h5py
and Matplotlib. From the directory containing `examples/`, run

```bash
python -m examples.dgtd.buried_pipe.run --single --output runs/dgtd_center
```

Open `runs/dgtd_center/trace.png`. The large early wave near 1 ns includes
the direct arrival and ground response. The orange dot marks the strongest
positive crest between 1.65 and 2.40 ns. This run gave **1.850 ns and
393 V/m**. The receiver records the signed field without background
subtraction or gain.

![Single shot above the pipe and the picked crest](results/trace.png)

## Run the survey

```bash
python -m examples.dgtd.buried_pipe.run --output runs/dgtd_buried_pipe
```

The [complete script](run.py) also runs on its own with `python run.py`
when gprMax is installed. It uses two CPU threads and builds the mesh once.
The transmitter and receiver move 20 mm together after each shot. Their
midpoint moves from 100 to 260 mm while their separation stays at 40 mm.

| File in the output directory | What to inspect |
| --- | --- |
| `pipe1.h5` to `pipe9.h5` | Raw `rxs/rx1/Ez` traces. Shot 5 is the center shot. A single run writes `pipe.h5`. |
| [center_trace.csv](results/center_trace.csv) | Time in ns and electric field in V/m for the full 3.2 ns record. |
| [picks.csv](results/picks.csv) | Midpoint, crest time and signed field for each shot. |
| [scan.png](results/scan.png) | Each vertical strip is one shot. Time increases downward. White dots mark the picked crests. |

The first and last crests are near 2.14 ns. The earliest lies at **x =
180 mm**, above the pipe axis. The curved band forms because the round
trip to the target gets longer away from the center.

## How the model works

In `make_scene`, `DGTDDomain` covers a 360 × 300 mm cross-section. The
infinite z extent and TM polarization give a 2D model with an electric
line source along z. The pipe is an infinite perfectly conducting cylinder
of radius 20 mm. Its center is 80 mm below the surface, so its crown is
60 mm deep. The antennas are 20 mm above the surface.

The soil has relative permittivity 4 and conductivity 0.01 S/m. Ignoring
the transmitter offset and refraction, the round trip takes about
0.13 ns in air and 0.80 ns in soil. Add the 0.94 ns peak delay of the
1.5 GHz Ricker pulse to get a rough check of **1.87 ns**. Using the
entire picked time as travel time would overestimate depth.

First-order triangular elements keep this example small. `lts-ab3`
advances groups of triangles at different time steps. The script reads
`SampleInterval` and `TimeSampleOffset` from the receiver to build the
time axis. The smallest internal step is shorter than the output interval.

## Check the interpretation

* Comment out the `domain.add(g.Cylinder(...))` line in a copy and repeat
  the center shot in a new output directory. With soil alone the largest
  absolute field in the echo window fell from 393 to 40 V/m. The schematic
  and pick window are fixed for the original survey.
* A 40 mm perfectly matched layer (UPML) surrounds the model on all four
  sides. Moving the outer boundaries 40 mm farther away while keeping
  that layer thickness changed the center pick by less than 0.003 ns.
  Remeshing also changed the crest from 393 to 408 V/m.

The gate and positive polarity suit this pulse and depth. Inspect the
whole trace before applying them to a different target. For quantitative
amplitudes, refine the mesh and compare the full waveform. This 2D model
omits antenna hardware, finite pipe ends and out-of-plane spreading.

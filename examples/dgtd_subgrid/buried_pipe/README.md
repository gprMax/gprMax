# Scan a buried pipe with FDTD and a local DGTD mesh

Use a regular grid for the survey and curved triangles around the pipe.
The dashed square below shows where the two solvers exchange fields.
Both antennas stay on the regular grid. The return crosses the interface
on its way back from the pipe.

![FDTD survey with a DGTD subgrid, signed center trace and nine-position B-scan](results/scan.png)

## Start with one transmission

Use a Python environment with this version of gprMax, Gmsh, NumPy, h5py
and Matplotlib. From the directory containing `examples/`, run

```bash
python -m examples.dgtd_subgrid.buried_pipe.run --single --output runs/coupled_center
```

Open `runs/coupled_center/trace.png`. The center **A-scan** is the signed
electric field at one receiver. Direct coupling and the ground response
dominate the first part of the trace. The strongest positive crest in the
shaded 1.65–2.40 ns window occurred at **1.852 ns and 434 V/m**.

## Move the antennas

```bash
python -m examples.dgtd_subgrid.buried_pipe.run --output runs/dgtd_subgrid_buried_pipe
```

The [complete script](run.py) can also run independently with
`python run.py` when gprMax is installed. It uses two CPU threads. With
the geometry fixed, `SrcSteps` and `RxSteps` advance the antennas together
by 20 mm, or four grid cells, after each shot. Their midpoint moves from
100 to 260 mm. Their separation stays at 40 mm.

| File in the output directory | What to inspect |
| --- | --- |
| `pipe1.h5` to `pipe9.h5` | Host receiver `rxs/rx1/Ez` and subgrid metadata in `dgtd`. A single run writes `pipe.h5`. |
| [center_trace.csv](results/center_trace.csv) | Time in ns and raw field in V/m for shot 5. |
| [picks.csv](results/picks.csv) | Midpoint, time and signed field at each positive crest. |
| [scan.png](results/scan.png) | The **B-scan** stacks the nine traces with time increasing downward. White dots mark the crests. |

The crest moves from 2.146 ns at the left edge to 1.852 ns at the
center and back to 2.146 ns on the right. The apex locates the pipe at
**x = 180 mm**. All columns share one color scale. No background
subtraction or gain is applied.

## Follow the wave through the model

1. The 360 × 300 mm host uses 5 mm Yee cells and TM polarization with
   invariant z. A z-directed electric line source emits a 1.5 GHz Ricker
   pulse 20 mm above the soil. The receiver measures `Ez` at the same height.
2. The ground surface is at y = 180 mm. Soil has relative permittivity 4
   and conductivity 0.01 S/m. The subgrid spans x = 140–220 mm and y =
   60–140 mm. The second `Box` fills the subgrid with matching soil.
   A perfectly conducting cylinder of radius 20 mm sits at its center.
3. `SubGridDGTD` uses quadratic fields and curved geometry. The
   `lts-verlet` update takes local steps inside the host time step. The
   receiver remains on the host clock, about 11.79 ps between samples.
   Read `SampleInterval` and `TimeSampleOffset` on `rxs/rx1/Ez` for timing.

The cylinder crown is 60 mm below the ground. For a quick timing check,
add the Ricker peak delay of 0.94 ns, about 0.13 ns in air and 0.80 ns
for the soil round trip. The estimate of **1.87 ns** ignores antenna
offset and refraction.

## Check the boundaries and the echo

The host has an eight-cell (40 mm) absorbing layer on each outer edge.
The subgrid has four clear Yee cells between its lower edge and that layer.
Automatic interface matching chose `broadband` for this geometry. Check
the `interface_matching` attribute on `dgtd` after moving the subgrid.
Keep the surrounding host and the edge of the subgrid in the same material.

* To measure the background, comment out `subgrid.add(g.Cylinder(...))` in
  a copy and rerun the center shot in a new directory. Keep the soil box
  and the subgrid. The largest absolute field in the echo window fell from
  434 to 38 V/m. The schematic and pick window describe the original survey.
* Moving the outer boundaries 40 mm farther away while preserving the
  absorbing layer thickness left the center pick at the same sample.

For a deeper pipe, inspect the whole trace and adjust the pick window.
Check both host spacing and subgrid resolution before using amplitudes.
The infinite-cylinder approximation omits pipe ends, antenna hardware
and out-of-plane spreading.

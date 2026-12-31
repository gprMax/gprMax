# Cubical SAR in a 13.824 g phantom

This example compares FDTD, standalone DGTD and a DGTD subgrid at
500 MHz. It reports absorbed power, the peak specific absorption rate
(SAR) averaged over 1 g and 10 g of tissue, and the averages in two
cubes at the centre of the phantom.

## Run the 12 ns example

Run each case from the repository root. The reference runs used
double precision on CUDA. Replace `0` with the device index or omit
`--gpu 0` to use the CPU in double precision.

```console
python -m testing.dgtd.sar_phantom.run yee --output runs/sar_phantom --gpu 0
python -m testing.dgtd.sar_phantom.run dg --output runs/sar_phantom --gpu 0
python -m testing.dgtd.sar_phantom.run coupled --output runs/sar_phantom --gpu 0
```

## Results at 12 ns

Power is in nW and all SAR values are in µW/kg. Each solver reports the
largest average among the cubes it searched. The two centre columns use
identical cubes across solvers.

| Solver | Power | 1 g peak | 1 g centre | 10 g peak | 10 g centre |
|---|---:|---:|---:|---:|---:|
| FDTD | 23.14156 | 7.54489 | 0.69030 | 2.28382 | 1.39595 |
| Standalone DGTD | 23.16409 | 7.66570 | 0.69643 | 2.28479 | 1.39875 |
| DGTD subgrid | 23.25878 | 7.76237 | 0.69018 | 2.29551 | 1.40202 |

The `phantom-*.h5` files store the results under `/sar/sar1` for FDTD
and standalone DGTD and `/dgtd/sar/sar1` for the subgrid. Read the power
from `tags/body/absorbed_power` and the peaks from
`spatial_average/{1g,10g}/peak_sar`. The stored units are W and W/kg.

## Comparing the same tissue volumes

Each cube's SAR is the absorbed power in the enclosed tissue divided
by its mass. Air contributes neither power nor mass. FDTD uses the
fraction of each Yee cell inside the cube. DGTD integrates electric
loss directly over the part of each tetrahedron inside the cube.
A cube may extend beyond the DGTD subgrid into untagged host air.

- **Centre.** Both cubes are centred at (45, 45, 45) mm. Their sides
  measure 10 mm for 1 g and 21.54435 mm for 10 g.
- **1 g peak.** Both DGTD searches found a cube extending downwards from
  a face centred at (33, 45, 57) mm. Half lies in air, so its side is
  12.59921 mm. FDTD does not search this exact position. The script
  integrates the saved Yee losses over that cube separately and gets
  **7.68843 µW/kg**. Standalone DGTD is 0.30% lower and the subgrid is
  0.96% higher. Comparing the two solvers' own peaks instead gives a
  2.88% difference between the subgrid and FDTD.
- **10 g peak.** All three peak cubes enclose the same tissue from
  x = 33 to 50.36111 mm across the full width and height of the phantom.
  A 24 mm cube centred at (38.36111, 45, 45) mm encloses this same slice.
  Standalone DGTD is 0.04% above FDTD and the subgrid is 0.51% above.

## Mesh and recording duration

All three cases met the **2% refinement criterion**. For each step we
computed `100 × |new / previous − 1|` for each of the four SAR columns
above. The table shows the largest change among the four. We refined
the mesh at 12 ns and extended the recording on each final mesh in
steps of half a 500 MHz cycle.

| Solver | Mesh refinement | Mesh change | 10 to 11 ns | 11 to 12 ns |
|---|---|---:|---:|---:|
| FDTD | 0.75 to 0.6 mm | 0.912% | 0.059% | 0.027% |
| Standalone DGTD | 5 to 4 mm target | 1.863% | 1.091% | 1.042% |
| DGTD subgrid | 1.5 to 1 mm host | 0.771% | 0.195% | 0.181% |

The [measurements](convergence.csv) give the values before rounding
for these comparisons. The criterion measures sensitivity to mesh
resolution and recording duration within each solver. It gives no bound
on absolute error or differences between solvers.

## Model and excitation

The 90 mm cubic domain has a 12 mm PML on every face. Tissue extends
from 33 to 57 mm on each axis. Its relative permittivity is 1.5, relative
permeability is 1, conductivity is 0.04 S/m and density is 1,000 kg/m³.

| Case | Discretisation | Tissue cells or tetrahedra |
|---|---|---:|
| `yee` | 0.6 mm Yee grid | 64,000 |
| `dg` | P2 RK4, 4 mm maximum target edge length | 1,483 |
| `coupled` | 1 mm Yee host, P2 Verlet subgrid | 743 |

Both DGTD meshes use straight-sided tetrahedra. The subgrid spans
30–60 mm along each axis, matches the Yee interface and uses automatic
interior sizing. It records on the host clock. Both Yee grids use a
time step stability factor of 0.5.

The z-directed Hertzian dipole is centred at (21, 45, 46.5) mm.
Standalone DGTD places the point source there. The Yee edge starts
at z = 46.2 mm for FDTD and 46 mm for the subgrid host. The 0.75 mm
and 1.5 mm grids in the refinement study used two adjacent in-phase
edges at half strength to preserve the midpoint and total moment.

The pulse decays as `exp(−t / 30 ps)`. The 500 MHz transform uses a
rectangular window and normalises the field to a peak current moment
of 1 µA·m. The Yee source reference uses half-step current samples
multiplied by the edge length. The standalone source specifies current
moment directly.

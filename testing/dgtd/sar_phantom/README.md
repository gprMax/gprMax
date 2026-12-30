# Cubical SAR in a 13.824 g phantom

This numerical test compares whole-body absorbed power and the peak
specific absorption rate (SAR) averaged over 1 g and 10 g of tissue.
Run the three double-precision CPU cases from the repository root.

```console
python -m testing.dgtd.sar_phantom.run yee --output runs/sar_phantom
python -m testing.dgtd.sar_phantom.run coupled --output runs/sar_phantom
python -m testing.dgtd.sar_phantom.run dg --output runs/sar_phantom
```

## Model and excitation

A 90 mm cubic domain has a 12 mm PML on every face. The tissue extends
from 33 to 57 mm on each axis. Its relative permittivity is 1.5, relative
permeability is 1, conductivity is 0.04 S/m and density is 1,000 kg/m³.

The z-directed Hertzian dipole is centred at (21, 45, 46.5) mm. In the
Yee and coupled cases, the 3 mm electric edge starts at (21, 45, 45) mm.
Standalone DGTD places its point source at the edge midpoint.

The pulse decays as `exp(−t / 30 ps)`. The 500 MHz transform uses a
rectangular window and normalises the field to a peak current moment of
1 µA·m. The Yee source reference uses half-step current samples multiplied
by the edge length. The standalone source already specifies current moment.

The requested 175 ps window gives 62 field samples spaced 2.88875 ps
apart on the Yee grid, including the coupled case. The P2 Verlet subgrid
spans 30–60 mm along each axis and records on the host clock.
Standalone P2 DGTD with RK4 recorded 589 samples spaced 0.297619 ps
apart. Both DGTD models use straight-sided tetrahedra.

## Peak averages

For each cube the solver divides the absorbed power inside it by the
enclosed tissue mass. Only tissue contributes to either quantity.
The peak is the largest average among the cubes the solver checked.
FDTD uses fractional Yee cell volumes. DGTD integrates the electric
loss directly over each tetrahedron or the portion cut by the cube.
A cube may extend beyond the DGTD subgrid into untagged host air.

| Solver | Total absorbed power (nW) | Peak 1 g (µW/kg) | Peak 10 g (µW/kg) |
|---|---:|---:|---:|
| FDTD | 5.09507 | 1.49561 | 0.49680 |
| FDTD with DGTD subgrid | 5.28261 | 1.78646 | 0.51437 |
| Standalone DGTD | 4.86973 | 1.55708 | 0.47335 |

## Comparing identical cubes

The Yee grid and the tetrahedral meshes offer different positions for
the cube search. To remove this difference, the script also measures
cubes centred at (45, 45, 45) mm. Their sides measure 10 mm for 1 g and
21.54435 mm for 10 g. Both cubes lie entirely in the tissue.

| Solver | Centre 1 g (µW/kg) | Centre 10 g (µW/kg) |
|---|---:|---:|
| FDTD | 0.16700 | 0.33780 |
| FDTD with DGTD subgrid | 0.14966 | 0.31898 |
| Standalone DGTD | 0.14039 | 0.29419 |

Both DGTD runs found the 1 g peak at the upper edge of the tissue.
The cube extends downwards from a face centred at (33, 45, 57) mm.
Half of it lies in air, so it needs a side of 12.59921 mm to enclose
1 g. The FDTD search has no candidate at this exact location. Integrating
the saved Yee losses over this same cube gives **1.71850 µW/kg**.
Relative to that value, the coupled result is 3.95% higher and standalone
DGTD is 9.39% lower. This extra measurement leaves the original FDTD
peak unchanged.

At 10 g, all three peak cubes include the same tissue from x = 33 mm
to x = 50.36111 mm across the full width and height of the phantom.
For this common tissue volume, the subgrid result is 3.54% above FDTD
and standalone DGTD is 4.72% below.

The record spans less than one tenth of a 500 MHz cycle. Use these values
to check short-transient processing. A steady-state comparison requires
a longer record and a separate check of mesh resolution.

The `phantom-*.h5` files store the results under `/sar/sar1` for Yee and
standalone DGTD and `/dgtd/sar/sar1` for the coupled case. Read the power
from `tags/body/absorbed_power` and the peaks from
`spatial_average/{1g,10g}/peak_sar`. The stored units are W and W/kg.

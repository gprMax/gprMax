# Cubical SAR in a 13.824 g phantom

This numerical test compares whole-body absorbed power and the peak
specific absorption rate (SAR) averaged over 1 g and 10 g of tissue.
Run the three double-precision CPU cases from the repository root.

```console
python -m testing.dgtd.sar_phantom.run yee --output runs/sar_phantom
python -m testing.dgtd.sar_phantom.run coupled --output runs/sar_phantom
python -m testing.dgtd.sar_phantom.run dg --output runs/sar_phantom
```

## Model and sampling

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
records on that host clock. Standalone P2 DGTD with RK4 recorded 589
samples spaced 0.297619 ps apart.

## Recorded values

| Solver | SAR sampling | Absorbed power (nW) | Peak 1 g (µW/kg) | Peak 10 g (µW/kg) |
|---|---|---:|---:|---:|
| FDTD | Fixed Yee grid | 5.09507 | 1.49561 | 0.49680 |
| FDTD with DGTD subgrid | Resampled estimate | 5.28261 | 1.46731 | 0.48394 |
| Standalone DGTD | Resampled estimate | 4.86973 | 1.55345 | 0.47193 |

DGTD integrates whole-body loss over the tetrahedra. For each averaging
mass it samples the complex electric field on a Cartesian grid and applies
the same cubical averaging calculation as FDTD. The subgrid spans 30–60 mm
on each axis, leaving only 3 mm of air around the tissue. This limits the
cubes available near a surface and can change the peak, especially for 10 g.

The record spans less than one tenth of a 500 MHz cycle. Use these values
to check short-transient processing. A steady-state comparison would
require a longer record and equivalent space for the averaging cubes.

The `phantom-*.h5` files store the results under `/sar/sar1` for Yee and
standalone DGTD and `/dgtd/sar/sar1` for the coupled case. Read the power
from `tags/body/absorbed_power` and the peaks from
`spatial_average/{1g,10g}/peak_sar`. The stored units are W and W/kg.

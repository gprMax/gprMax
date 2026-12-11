# Long-time stability of DGTD subgrids

A short electric-dipole pulse excites a 60 mm PEC cavity. After the source switches off, the field repeatedly crosses the subgrid boundary. The runs measure growth and numerical damping over 100,000 host steps. A Yee-only cavity provides a reference for the energy variation arising from staggered field samples.

![Post-pulse field-energy change in the vacuum and dielectric-loaded cavities](stability.png)

All five runs reached 100,000 host steps. The table compares the median field energy in the final 4 ns with the median from 2 to 6 ns. A ratio of 1 means the two windows have the same median energy.

| Case | End time (ns) | Vacuum energy ratio | Dielectric-loaded energy ratio |
|---|---:|---:|---:|
| gprMax FDTD reference | 577.75 | 1.002 | — |
| gprMax DGTD direct | 288.87 | 0.672 | 0.569 |
| gprMax DGTD Huygens | 577.75 | 1.120 | 1.117 |

In the lossless cavity, the measured energy fell by 33% with the direct interface in vacuum and by 43% with the dielectric. The Huygens energy rose gradually in both cases, ending about 0.5 dB above its early level. The Yee reference stayed close to 0 dB throughout. The four coupled runs used double-precision CUDA. The reference used double-precision OpenMP.

At 289 ns, the end of the direct runs, the Huygens energy had risen by 5.1% in vacuum and 3.2% with the dielectric. The final ratios in the table use the full duration of each run.

## Model

The host contains 20 × 20 × 20 Yee cells at 3 mm spacing. The DG working box spans two host cells in each direction. In vacuum, an off-centre 8 GHz Ricker dipole switches off at 0.4 ns. The loaded case adds a 3 mm lossless dielectric cube with relative permittivity 4 and uses a 4 GHz pulse ending at 0.8 ns. The different pulses give the two cases different initial stored energies.

The direct interface uses alternating flux, symmetric time exchange and a host Courant factor of 0.5. Experimental Huygens coupling uses its default two-cell IS–OS gap, filtered transfer and `absorber="auto"` at a host factor of 1. This compact cavity sets the clearance to 3 mm and the graded layer thickness to 9 mm. Both DG runs use P2 fields and RK4. The physical duration is 288.9 ns at half Courant and 577.7 ns at full Courant.

## Reproduce the runs

Run the following commands from the repository root. Omit `--gpu 0` to time-step DGTD with Cython/OpenMP. Each output directory contains a CSV trace and a JSON run record.

```console
python testing/dgtd/subgrid_stability/run_fdtd.py
python testing/dgtd/subgrid_stability/run_dgtd.py --coupling direct --gpu 0
python testing/dgtd/subgrid_stability/run_dgtd.py --coupling direct --loaded --gpu 0
python testing/dgtd/subgrid_stability/run_dgtd.py --coupling huygens --gpu 0
python testing/dgtd/subgrid_stability/run_dgtd.py --coupling huygens --loaded --gpu 0
python testing/dgtd/subgrid_stability/plot.py --runs runs/subgrid_stability --output runs/subgrid_stability
```

For a matched diagnostic, append `--diagnostic-no-absorber` to either Huygens command. The benchmark disables the damping after computing the same mesh and DG time step. With damping disabled, the energy first exceeded a million times its early peak at step 21,150 in vacuum and 20,750 with the dielectric. The driver records that stopping step in separate `_no_absorber` files and returns exit code 1. The comparison figure uses the automatic absorber runs.

## Read the energy record

The driver samples the Yee and DG field energies every 50 host steps. It integrates the DG polynomial with the element mass matrix. The Yee norm uses the full stored electric and magnetic arrays at their staggered times. In a direct subgrid, the interior Yee samples come from DG interpolation. In a Huygens subgrid, both grids carry fields in the overlap. Their sum serves as a growth diagnostic for each run. The driver records the stopping step if a sample is nonfinite or the diagnostic exceeds a million times its early peak.

The plot shows a trailing 4 ns median relative to the median from 2 to 6 ns, in dB. Positive values indicate growth and negative values indicate decay. The [run summary](stability_summary.csv) gives the final-to-early energy ratio on a linear scale and the physical duration of each record. The [samples](stability.csv) retain the separate host and DG energies in joules. Running `plot.py` without arguments redraws the plot from these files.

The [sphere benchmark](../subgrid_pec_sphere/README.md) measures angular scattering accuracy against Mie theory.

# PEC sphere in a subgrid

A 16 mm radius PEC sphere scatters a plane wave inside a 120 mm Yee box. The reference is the analytical Mie solution. The three runs use a refined FDTD Huygens subgrid, a direct-flux DGTD subgrid or a Huygens DGTD subgrid. An exterior Yee near-to-far-field surface records both principal-plane cuts in every case.

![Angular RCS error from 2 to 5 GHz and the 3.5 GHz H-plane cut](comparison.png)

| Local solver | Host Courant factor | Local discretization | Band RMS error vs Mie | CUDA solve time |
|---|---:|---|---:|---:|
| gprMax DGTD direct | 0.5 | P2, 2,058 tetrahedra | 3.80% | 3.29 s |
| gprMax DGTD Huygens | 1.0 | P2, 23,361 tetrahedra | 5.74% | 37.97 s |
| gprMax FDTD Huygens | 1.0 | 0.833 mm, 102³ Yee cells | 9.12% | 2.72 s |

The three cases ran one at a time in double precision on an NVIDIA GeForce RTX 4070 Laptop GPU. The times cover the solver loop and exclude geometry and mesh generation. The [run summary](run_summary.csv) records the time steps, DG mesh hashes and weakest incident spectral power relative to the band peak.

## Reproduce the comparison

Run these commands from the repository root. Omit `--gpu 0` for Cython/OpenMP.

```console
python testing/dgtd/subgrid_pec_sphere/run_fdtd.py --gpu 0
python testing/dgtd/subgrid_pec_sphere/run_dgtd.py --coupling direct --gpu 0
python testing/dgtd/subgrid_pec_sphere/run_dgtd.py --coupling huygens --gpu 0
python testing/dgtd/subgrid_pec_sphere/plot.py --runs runs/subgrid_pec_sphere --output runs/subgrid_pec_sphere
```

Running `plot.py` without arguments redraws the figure from the [angular data](comparison.csv). Both solvers accept `--empty` for a vacuum control and `--geometry-only` to export their meshes. To compare another DG field order, pass `--order` to both DG runs and to the plotting script.

## Geometry and sampling

The host spacing is 2.5 mm. A 3.5 GHz Ricker plane wave travels along +x with a z-polarized electric field. All cases use a 1.6 ns record and six exterior Yee PML cells per side. The working box extends from 40 to 80 mm in each direction.

- **FDTD Huygens.** A 3:1 refined Yee grid voxelizes the sphere at 0.833 mm spacing. It contains 48³ working cells and 102³ cells including the surrounding layers.
- **DGTD direct.** The default `SubGridDGTD` couples P2 fields on the six faces of the working box using alternating flux and symmetric time exchange. Gmsh fits the sphere. The host Courant factor is set explicitly to 0.5.
- **DGTD Huygens.** Setting `coupling="huygens"` fits both the inner box and the outer box, which spans 35 to 85 mm. The inner-surface transfer filters the Yee fields. The automatic graded absorber starts 5 mm beyond the outer surface and extends another 15 mm to the PEC cap. These dimensions follow from the host spacing. This case uses the standard Yee step.

At each of seven frequencies, the error is the relative L2 difference in linear RCS over 61 angles in each of two principal planes. The band error is the RMS of those seven values. Each run uses its own discrete incident spectrum for normalization. The plotting script checks the time step, record length, coupling settings and finite scattering data before comparing results.

The [closed-cavity benchmark](../subgrid_stability/README.md) tests what happens after a pulse has crossed the interface many times.

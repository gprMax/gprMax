# Mie scattering by a sphere in a DGTD subgrid

A plane wave illuminates a 16 mm radius PEC sphere inside a 120 mm Yee box. The magnetic-collar subgrid fits the sphere with P2 DG fields on tetrahedra. A separate FDTD reference voxelizes the same sphere on a 3:1 refined Yee grid. Both runs measure the scattered field on the same exterior Yee near-to-far-field surface and compare it with the analytical Mie solution.

![Angular RCS error from 2 to 5 GHz and the 3.5 GHz H-plane cut](comparison.png)

| Local solver | Host Courant factor | Local discretization | Band RMS error vs Mie |
|---|---:|---|---:|
| DGTD magnetic collar | 0.5 | P2, 2,095 tetrahedra | 2.746% |
| Refined Yee grid | 1.0 | 0.833 mm spacing | 9.121% |

The checked-in data use double-precision CUDA runs on NVIDIA TITAN RTX hardware. For the DGTD sphere the relative norm of the complex far-field difference between CUDA and OpenMP was 5.9 × 10⁻¹⁶.

## Reproduce the comparison

Run the commands from the repository root. Omit `--gpu 0` to use Cython/OpenMP.

```console
python testing/dgtd/subgrid_pec_sphere/run_fdtd.py --gpu 0
python testing/dgtd/subgrid_pec_sphere/run_dgtd.py --gpu 0
python testing/dgtd/subgrid_pec_sphere/plot.py --runs runs/subgrid_pec_sphere --output runs/subgrid_pec_sphere
```

Running `plot.py` without arguments redraws the figure from the [angular data](comparison.csv). The [run summary](run_summary.csv) records the clocks, DG mesh hash, time in the solver loop and weakest incident spectral power relative to the band peak. Both solvers accept `--empty` for a vacuum control and `--geometry-only` to export their meshes. To compare another DG field order, pass `--order` to the DG run and the plotting script.

## Geometry and sampling

The host spacing is 2.5 mm. A 3.5 GHz Ricker plane wave travels along +x with a z-polarized electric field. Both cases use a 1.6 ns record and six exterior Yee PML cells per side. The working box extends from 40 to 80 mm in each direction.

- The DGTD subgrid advances its interface electric edges and adjacent Yee magnetic samples together using Störmer–Verlet integration. The host uses a Courant factor of 0.5.
- The FDTD reference uses the Yee-only `SubGridHSG` at full host Courant. Its 0.833 mm fine grid contains 48³ working cells and 102³ cells including the surrounding layers.

At seven frequencies from 2 to 5 GHz, the angular error is the relative L2 difference in linear RCS over 61 angles in each of two principal planes. The band error is the RMS of those seven values. Each run uses its own discrete incident spectrum for normalization. The plotting script checks the time step, record length, coupling settings and finite scattering data before comparing results.

## Conductive and dispersive dielectric spheres

Use `--dielectric` for the high-frequency relative permittivity and `--conductivity` for electric conductivity in S/m. Conductivity defaults to zero. For one Debye pole, pass the permittivity increment and the relaxation time in picoseconds to `--debye`. The two options can be combined. Dielectric cases use a 3.2 ns record. The following commands keep each comparison in its own directory.

```console
python testing/dgtd/subgrid_pec_sphere/run_dgtd.py --gpu 0 --dielectric 4 --conductivity 0.1 --output runs/subgrid_pec_sphere/conductive
python testing/dgtd/subgrid_pec_sphere/plot.py --runs runs/subgrid_pec_sphere/conductive --output runs/subgrid_pec_sphere/conductive
python testing/dgtd/subgrid_pec_sphere/run_dgtd.py --gpu 0 --dielectric 2 --debye 2 40 --output runs/subgrid_pec_sphere/debye
python testing/dgtd/subgrid_pec_sphere/plot.py --runs runs/subgrid_pec_sphere/debye --output runs/subgrid_pec_sphere/debye
```

The plotter reads the sphere's constitutive law from the DGTD HDF5 metadata. With the $e^{j\omega t}$ convention, it evaluates the analytical Mie series at each frequency using

$$\epsilon_r^*(f)=\epsilon_\infty+\frac{\sigma}{j\omega\epsilon_0}+\frac{\Delta\epsilon_r}{1+j\omega\tau},\quad\omega=2\pi f.$$

The final term vanishes for the conductivity-only example. Both comparisons use the DGTD result and the corresponding analytical reference. On identical meshes the CUDA and OpenMP complex far fields agreed to within 7.3 × 10⁻¹⁶ in relative norm across these two cases.

| Dielectric sphere | P2 tetrahedra | Band RMS error vs Mie |
|---|---:|---:|
| Relative permittivity 4 and conductivity 0.1 S/m | 2,960 | 5.584% |
| Debye pole with $\epsilon_\infty=2$, $\Delta\epsilon_r=2$ and $\tau=40$ ps | 2,960 | 6.069% |

The [closed-cavity benchmark](../subgrid_stability/README.md) measures long-term energy stability in lossless media.

# Mie scattering by a sphere in a DGTD subgrid

A plane wave illuminates a 16 mm radius PEC sphere inside a 120 mm Yee box. The DGTD subgrid fits the sphere with P2 DG fields on tetrahedra. A separate FDTD reference voxelizes the same sphere on a 3:1 refined Yee grid. Both runs use the full host Courant factor (1.0) and measure the scattered field on the same exterior Yee near-to-far-field surface and compare it with the analytical Mie solution.

![Angular RCS error from 2 to 5 GHz and the 3.5 GHz H-plane cut](comparison.png)

| Local solver | Host Courant factor | Local discretization | Band RMS error vs Mie |
|---|---:|---|---:|
| DGTD subgrid | 1.0 | P2, 2,095 tetrahedra | 3.593% |
| Refined Yee grid | 1.0 | 0.833 mm spacing | 9.121% |

The DGTD subgrid gave lower angular error at all seven frequencies. Both runs recorded 334 host samples at 4.815 ps intervals. Three double-precision CUDA runs per configuration on the same NVIDIA TITAN RTX produced identical RCS samples within each configuration. Median solver times were 1.41 s for DGTD and 2.51 s for the refined Yee grid. These timings exclude setup and apply to this mesh and hardware.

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

- The DGTD subgrid advances its interface electric edges and adjacent Yee magnetic samples together using Störmer–Verlet integration. At full Courant the DGTD subgrid takes 18 fine steps per host step.
- The FDTD reference uses the Yee-only `SubGridHSG` at full host Courant. Its 0.833 mm fine grid contains 48³ working cells and 102³ cells including the surrounding layers.

At seven frequencies from 2 to 5 GHz, the angular error is the relative L2 difference in linear RCS over 61 angles in each of two principal planes. The band error is the RMS of those seven values. Each run uses its own discrete incident spectrum for normalization. The plotting script checks the time step, record length, coupling settings and finite scattering data before comparing results.

## Effect of the host time step

Reducing the DGTD host Courant factor to 0.5 on the same mesh gave **2.746%** band RMS error with 666 host samples and a median solver time of 2.00 s. At full Courant, the interface filter is active and the local DG step changes from 0.241 to 0.267 ps. The comparison includes both effects.

To reproduce the half-step check, keep the refined Yee reference at full Courant. Pass the same DGTD factor to the solver and the plotter.

```console
python testing/dgtd/subgrid_pec_sphere/run_fdtd.py --gpu 0 --output runs/pec_half
python testing/dgtd/subgrid_pec_sphere/run_dgtd.py --gpu 0 --host-courant 0.5 --output runs/pec_half
python testing/dgtd/subgrid_pec_sphere/plot.py --runs runs/pec_half --host-courant 0.5 --output runs/pec_half
```

## Conductive and dispersive dielectric spheres

The dielectric cases default to a host Courant factor of 0.5. Use `--dielectric` for the high-frequency relative permittivity and `--conductivity` for electric conductivity in S/m. Conductivity defaults to zero. For one Debye pole, pass the permittivity increment and the relaxation time in picoseconds to `--debye`. The two options can be combined. Dielectric cases use a 3.2 ns record. The following commands keep each comparison in its own directory.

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

## Local time stepping

Pass `--integrator lts-verlet` to both `run_dgtd.py` and `plot.py` for local stepping. The runner accepts `--lts-levels 1` through `--lts-levels 4` (default). Keep its results in a separate directory and use the same Yee reference for the PEC comparison. The uniform Verlet clock remains the default. With a nearly uniform mesh or a small subgrid, the extra updates across time groups can outweigh the savings.

The following two-level CUDA runs (`--lts-levels 2`, double precision) used identical meshes and recording windows within each pair. At full Courant the PEC case used 18 fine steps per Yee step with Verlet and 20 with LTS-Verlet. At half Courant the runs used ten and twelve fine steps, respectively. The RCS error uses Mie theory as its reference. The last column compares the complex fields directly with uniform Verlet.

| Target | Tetrahedra at the longer step | Verlet RCS error | LTS-Verlet RCS error | Relative field difference |
| --- | ---: | ---: | ---: | ---: |
| PEC, full Courant | 1,627 / 2,095 | 3.593% | 4.093% | 0.366% |
| PEC, half Courant | 2,021 / 2,095 | 2.746% | 2.880% | 0.131% |
| Conductive | 2,887 / 2,960 | 5.584% | 5.862% | 0.142% |
| Debye | 2,886 / 2,960 | 6.069% | 6.401% | 0.194% |

Repeating the full-Courant PEC run with the four-level default gave the same 4.093% error. The mesh only used `h` and `2h`.

For example, after the uniform Debye run above, use

```console
python testing/dgtd/subgrid_pec_sphere/run_dgtd.py --gpu 0 --integrator lts-verlet --lts-levels 2 --dielectric 2 --debye 2 40 --output runs/debye_lts
python testing/dgtd/compare_integrators.py sphere runs/subgrid_pec_sphere/debye/dgtd_subgrid_p2.h5 runs/debye_lts/dgtd_subgrid_p2.h5
```

The [gap benchmark](run_gap.py) adds a 1.2 mm PEC cube 0.25 mm above the north pole of the sphere. Only a small part of the mesh needs the step imposed by the gap. The cube changes the scattering problem, so this comparison uses the complex exterior fields of the same geometry with uniform Verlet as its reference.

```console
python testing/dgtd/subgrid_pec_sphere/run_gap.py --gpu 0 --lts-levels 2 --output runs/subgrid_gap2
python testing/dgtd/subgrid_pec_sphere/run_gap.py --gpu 0 --lts-levels 3 --output runs/subgrid_gap3
python testing/dgtd/subgrid_pec_sphere/run_gap.py --gpu 0 --output runs/subgrid_gap
```

The runner checks the mesh hashes, host clocks and backends, then writes `comparison.json`. The relative difference is the L2 norm of the complex field difference divided by the uniform-step norm, using both polarizations, all angles and all seven frequencies. The timing ratio uses the solver loop. Choose a fresh directory for each timing repeat.

All three double-precision TITAN RTX comparisons used 19,268 tetrahedra (SHA-256 prefix `2c62f9ea49d8`). Each timing pair includes a separate uniform Verlet control. Compare the timings within each pair.

| LTS levels | Elements at `h` / `2h` / `4h` / `8h` | Fine steps per host step | Uniform | LTS | Relative field difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 27 / 19,241 / 0 / 0 | 52 | 40.91 s | 37.82 s | 0.0107% |
| 3 | 27 / 1,574 / 17,667 / 0 | 56 | 43.84 s | 30.16 s | 0.0826% |
| 4 | 27 / 1,574 / 16,082 / 1,585 | 64 | 33.64 s | 28.61 s | 0.2123% |

Three levels saved the most time relative to the corresponding control. Two levels gave the closest agreement with uniform Verlet. At four levels, rounding the number of fine steps to fit complete blocks added work.

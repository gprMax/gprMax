# Mie scattering by a sphere in a DGTD subgrid

A plane wave illuminates a 16 mm radius PEC sphere inside a 120 mm Yee box. We compare all five `interface_matching` settings on the same P2 mesh of 2,058 tetrahedra. A separate 3:1 refined Yee grid voxelizes the sphere. All six runs use the full host Courant step, the same incident wave and the same exterior Yee near-to-far-field surface.

![Angular RCS errors and band RMS errors against Mie theory, with the H-plane cut and its difference from Mie at 3.5 GHz](comparison.png)

| Requested setting or reference | Resolved interface | Exterior Yee rows | Band RMS RCS error vs Mie |
|---|---|---:|---:|
| `none` | Whitney | 1 | 3.680% |
| `compact` | `compact` | 3 | 2.848% |
| `broadband` | `broadband` | 4 | 2.101% |
| `broadband-phase` | `broadband-phase` | 4 | **2.017%** |
| `auto` | `broadband` | 4 | 2.101% |
| Refined Yee grid (3:1) | HSG | — | 9.121% |

For this sphere, `broadband-phase` had the lowest angular error at all seven frequencies. It reduced the band RMS error by 45.2% relative to unmatched Whitney coupling and by 4.0% relative to `broadband`. The separate `auto` and `broadband` runs gave identical RCS samples and share one curve. The lower right panel shows the signed difference in dB where the H-plane curves nearly coincide. For the effect of incidence angle alone, see the [empty subgrid comparison](../subgrid_interface_matching/README.md).

All six runs recorded 334 host samples at 4.815 ps intervals in double precision on an NVIDIA GeForce RTX 4070 Laptop GPU. The DG runs used the same mesh hash and 16 uniform Verlet substeps per host step. Mesh sizes and time steps can vary with the Gmsh version.

## Reproduce the comparison

Run from the repository root with a new output directory. Omit `--gpu 0` to use Cython/OpenMP.

```console
python -m testing.dgtd.subgrid_pec_sphere.run_matching --gpu 0 --output runs/subgrid_pec_sphere/matching
python -m testing.dgtd.subgrid_pec_sphere.plot --runs runs/subgrid_pec_sphere/matching --output runs/subgrid_pec_sphere/matching
```

The runner writes a manifest and one HDF5 file per run. The plotter checks completion, requested and resolved profiles, mesh hashes, clocks and agreement between `auto` and `broadband`. Running the plotter without arguments redraws the figure from the [angular data](comparison.csv). The [run summary](run_summary.csv) records the interface settings, time steps, mesh hash, solver time and weakest incident spectral power relative to the band peak.

For a single comparison, run `run_fdtd.py` and `run_dgtd.py` in the same output directory and pass it to the plotter with `--runs` and `--output`. The standalone benchmark driver defaults to `--interface-matching none` for the Whitney reference. The public `SubGridDGTD` default is `auto`. Pass `--order` to both the DG driver and plotter to change field order. Both solvers accept `--empty` for a vacuum control and `--geometry-only` to export their meshes.

## Geometry and sampling

The host spacing is 2.5 mm. A 3.5 GHz Ricker plane wave travels along +x with a z-polarized electric field. Both cases use a 1.6 ns record and six exterior Yee PML cells per side. The working box extends from 40 to 80 mm in each direction.

- The DGTD subgrid advances its interface electric edges and adjacent Yee magnetic samples together using Störmer–Verlet integration. At full Courant the DGTD subgrid takes 16 fine steps per host step.
- The FDTD reference uses the Yee-only `SubGridHSG` at full host Courant. Its 0.833 mm fine grid contains 48³ working cells and 102³ cells including the surrounding layers.

At seven frequencies from 2 to 5 GHz, the angular error is the relative L2 difference in linear RCS over 61 angles in each of two principal planes. The band error is the RMS of those seven values. Each run uses its own discrete incident spectrum for normalization. The plotting script checks the time step, record length, coupling settings and finite scattering data before comparing results.

## Effect of the host time step

With unmatched Whitney coupling, reducing the DGTD host Courant factor to 0.5 on the same mesh gave **2.817%** band RMS error with 666 host samples. The local DG step stayed at 0.301 ps. The slow magnetic exchange filter was active at full Courant and inactive at half Courant.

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

The final term vanishes for the conductivity-only example. Both comparisons use the DGTD result and the corresponding analytical reference.

| Dielectric sphere | P2 tetrahedra | Band RMS error vs Mie |
|---|---:|---:|
| Relative permittivity 4 and conductivity 0.1 S/m | 2,916 | 5.444% |
| Debye pole with $\epsilon_\infty=2$, $\Delta\epsilon_r=2$ and $\tau=40$ ps | 2,916 | 5.932% |

The [closed-cavity benchmark](../subgrid_stability/README.md) measures long-term energy stability in lossless media.

## Local time stepping

Pass `--integrator lts-verlet` to both `run_dgtd.py` and `plot.py` for local stepping. The runner accepts `--lts-levels 1` through `--lts-levels 4` (default). Keep its results in a separate directory and use the same Yee reference for the PEC comparison. The uniform Verlet clock remains the default. With a nearly uniform mesh or a small subgrid, the extra updates across time groups can outweigh the savings.

The following two-level CUDA runs with unmatched Whitney coupling (`--lts-levels 2`, double precision) used identical meshes and recording windows within each pair. Both integrators used 16 fine steps per Yee step for the full-Courant PEC case and eight at half Courant. The RCS error uses Mie theory as its reference. The last column compares the complex fields directly with uniform Verlet.

| Target | Tetrahedra at the longer step | Verlet RCS error | LTS-Verlet RCS error | Relative field difference |
| --- | ---: | ---: | ---: | ---: |
| PEC, full Courant | 841 / 2,058 | 3.680% | 4.469% | 0.545% |
| PEC, half Courant | 841 / 2,058 | 2.817% | 3.606% | 0.544% |
| Conductive | 1,699 / 2,916 | 5.444% | 6.595% | 0.557% |
| Debye | 1,419 / 2,916 | 5.932% | 7.365% | 0.754% |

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

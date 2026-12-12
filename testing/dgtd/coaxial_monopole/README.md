# Coax through-line and finite-ground monopole

The straight vacuum coax has a 2 mm inner radius and a 4.6 mm bore radius. Its eigenmode ports are 12 mm apart and terminate in 5 mm of axial PML. At the native line impedance, TEM theory gives S11 = 0 and S21 = exp(−j2πfL/c). Across 3–6 GHz, the original P2 CUDA comparison recorded a maximum reflection of −64.17 dB and a maximum transmission phase error of 0.0146°. [Complex line samples](through.csv) · [Mesh hashes and backend comparison](summary.json)

![Coax transmission and reflection relative to TEM](through.png)

The monopole extends the pin 12 mm above a 1 mm thick PEC ground disk of radius 14 mm. All three solvers use vacuum and the same feed plane 6 mm below the ground. COMSOL RF 6.4 uses quadratic Nédélec elements and a coaxial lumped port. gprMax FDTD voxelizes the conductors on a 0.5 mm Yee grid and terminates the feed with a virtual waveguide. gprMax DGTD meshes the conductors and uses an eigenmode port backed by PML. The comparison uses a common 49.94 Ω reference. Each φ = 0° field cut is normalized to its peak amplitude. [Complex reflection](monopole_s11.csv) · [Angular samples](monopole_patterns.csv) · [COMSOL export](comsol_monopole_cut.csv)

| Solver | S11 at 6 GHz | Relative field error vs COMSOL at 3 / 4.5 / 6 GHz |
| --- | ---: | ---: |
| COMSOL | −8.28 dB | Reference |
| gprMax FDTD | −12.74 dB | 14.50% / 27.36% / 9.54% |
| gprMax DGTD | −8.13 dB | 0.23% / 1.05% / 2.08% |

![Monopole reflection and three normalized radiation cuts against COMSOL](monopole.png)

## Run the solvers

From the repository root, run either solver independently. Both commands write to `runs/coaxial_monopole` by default. Use `--output DIRECTORY` to change it, omit `--gpu 0` for Cython/OpenMP, or add `--geometry-only` to build the model without time stepping.

```console
python testing/dgtd/coaxial_monopole/run_dgtd.py --gpu 0
python testing/dgtd/coaxial_monopole/run_fdtd.py --gpu 0
```

The default DGTD model uses a standalone domain. Add `--coupled` to run the same driven eigenmode port inside a DGTD subgrid with a half-Courant Yee host. The host PML surrounds the tetrahedral domain. The port retains its own local backing. The coupled run uses Verlet by default and writes `dgtd_subgrid.h5`. The standalone run uses RK4 by default and writes `dgtd.h5`.

The standalone monopole partitions the vacuum at a half-width of 20 mm. This keeps tetrahedra that cross the 18 mm radiation surface clear of the PML starting at 21 mm. The checked-in comparison records its own mesh hashes. Use matching hashes for a time-integration comparison.

### Compare local time stepping

Run the standalone through-line in separate output directories. Omit `--through` for the radiating antenna.

```console
python testing/dgtd/coaxial_monopole/run_dgtd.py --through --integrator rk4 --gpu 0 --output runs/line_rk4
python testing/dgtd/coaxial_monopole/run_dgtd.py --through --integrator ab3 --gpu 0 --output runs/line_ab3
python testing/dgtd/coaxial_monopole/run_dgtd.py --through --integrator lts-ab3 --gpu 0 --output runs/line_lts
python testing/dgtd/compare_integrators.py line runs/line_rk4/through_cuda.h5 runs/line_ab3/through_cuda.h5 runs/line_lts/through_cuda.h5
```

Read `through_cuda.h5` from each directory with `spectra.load`. Compare the complex S11 and S21 arrays and the `time_loop_seconds` attribute on `/dgtd`. The two-rate run also records `integration_dt`, `slow_tetrahedra` and the `element_time_stride` dataset. The launch, measurement and absorbing elements use the fine step. The standalone integrator options apply to both modeled and virtual port backings.

With the projected PML profile, all three standalone CUDA runs on the same 15,673-element P2 mesh (SHA-256 prefix `b8475e9ddadc`) gave a peak S11 of −60.77 dB and a maximum transmission phase error of 0.0145°. The largest absolute difference in complex S21 from RK4 was 3.27 × 10⁻¹¹ for AB3 and 2.62 × 10⁻¹⁰ for LTS-AB3. The two-rate run advanced 9,908 elements at twice the fine step.

For the same test in a DGTD subgrid, use the two runs below. The port, its backing and the adjacent elements advance on the fine clock. Both runs record the port coefficients at the Yee time step.

```console
python testing/dgtd/coaxial_monopole/run_dgtd.py --coupled --through --integrator verlet --gpu 0 --output runs/subgrid_line
python testing/dgtd/coaxial_monopole/run_dgtd.py --coupled --through --integrator lts-verlet --gpu 0 --output runs/subgrid_line_lts
python testing/dgtd/compare_integrators.py line runs/subgrid_line/subgrid_through_cuda.h5 runs/subgrid_line_lts/subgrid_through_cuda.h5
```

Read `subgrid_through_cuda.h5` from each directory with `spectra.load`. For the radiating case, omit `--through` and compare `dgtd_subgrid.h5` from two new output directories.

On the same 15,673-element P2 mesh (SHA-256 prefix `a88afa345f13`), both methods resolved the straight line's TEM mode. The largest absolute difference between the two complex S21 samples at any frequency was 0.000321.

| DGTD subgrid | Elements at twice the fine step | Peak S11 | Maximum S21 phase error vs TEM |
| --- | ---: | ---: | ---: |
| Verlet | 0 | −62.18 dB | 0.037° |
| LTS-Verlet | 7,568 | −61.60 dB | 0.022° |

For the radiating monopole, both CUDA runs used 21,906 P2 tetrahedra (SHA-256 prefix `f50014a68182`) and 625 Yee samples. LTS-Verlet advanced 17,502 tetrahedra at twice the fine step. Relative to uniform Verlet, the largest absolute differences were 0.000369 in complex S11 and 0.0000102 in the normalized radiation cut.

```console
python testing/dgtd/coaxial_monopole/run_dgtd.py --coupled --integrator verlet --gpu 0 --output runs/monopole_uniform
python testing/dgtd/coaxial_monopole/run_dgtd.py --coupled --integrator lts-verlet --gpu 0 --output runs/monopole_lts
python testing/dgtd/compare_integrators.py monopole runs/monopole_uniform/dgtd_subgrid.h5 runs/monopole_lts/dgtd_subgrid.h5
```

To include the separate through-line comparison, run the DGTD script once per backend.

```console
python testing/dgtd/coaxial_monopole/run_dgtd.py --through
python testing/dgtd/coaxial_monopole/run_dgtd.py --through --gpu 0
```

## Plot the comparison

Redraw the published data, or use `--runs` to read your simulation outputs. Figures are written to `figures/coaxial_monopole` by default. Use `--output DIRECTORY` to select another destination.

```console
python testing/dgtd/coaxial_monopole/plot.py
python testing/dgtd/coaxial_monopole/plot.py --runs runs/coaxial_monopole
```

Add `--through` to the second plot command to use your Cython and CUDA through-line runs. Otherwise the through-line figure uses the published data. Both commands use the supplied COMSOL monopole export.

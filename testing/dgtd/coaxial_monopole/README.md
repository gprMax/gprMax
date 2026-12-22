# Coax through-line and finite-ground monopole

Both standalone benchmarks start from coarse sizing, use P2 fields with automatic Q2 geometry and run a refinement pilot. LTS-AB3 permits four step sizes. The [run summary](results/summary.json) records the mesh hashes, steps, port checks and timing for each solver.

## Matched through-line

The straight vacuum coax has a 2 mm inner radius and a 4.6 mm bore radius. Its eigenmode ports are 12 mm apart and terminate in 5 mm of axial PML. At the native line impedance, TEM theory gives S11 = 0 and S21 = exp(−j2πfL/c). The 0.7 ns runs use the [same seven frequencies](results/through.csv) from 3 to 6 GHz. The largest reflection is −109.29 dB and the maximum phase error is 0.000454°. The largest departure from 0 dB transmission is 0.0000162 dB.

![Coax transmission and reflection relative to TEM](figures/through.png)

The pilot kept the 15,742-element mesh, including 7,338 curved tetrahedra. The solver advances 8,070 tetrahedra at h, 2,951 at 2h, 2,122 at 4h and 2,599 at 8h. The largest absolute difference between four-thread OpenMP and CUDA over both complex S-parameters is 2.48 × 10⁻¹⁶.

## Radiating monopole

The monopole extends the pin 12 mm above a 1 mm thick PEC ground disk of radius 14 mm. All three solvers use vacuum and the same feed plane 6 mm below the ground. COMSOL RF 6.4 uses quadratic Nédélec elements and a coaxial lumped port. gprMax FDTD voxelizes the conductors on a 0.5 mm Yee grid and terminates the feed with a virtual waveguide. gprMax DGTD meshes the conductors and uses an eigenmode port backed by PML. The comparison uses a common 49.94 Ω reference. Each φ = 0° field cut is normalized to its peak amplitude. The pilot recommended local refinement. The 1.2 ns DGTD run used the accepted mesh of 23,671 tetrahedra, including 5,668 curved elements.

| Solver | S11 at 6 GHz | Relative field error vs COMSOL at 3 / 4.5 / 6 GHz |
| --- | ---: | ---: |
| COMSOL | −8.28 dB | Reference |
| gprMax FDTD | −12.74 dB | 14.50% / 27.36% / 9.54% |
| gprMax DGTD | −8.15 dB | 0.047% / 0.582% / 0.274% |

![Monopole reflection and three normalized radiation cuts against COMSOL](figures/monopole.png)

The field error is the relative L2 norm of the difference in normalized linear amplitudes over 37 angles. Across the seven frequencies, the largest difference in S11 magnitude from COMSOL is 0.127 dB for DGTD and 4.463 dB for FDTD. See the [complex reflection](results/monopole_s11.csv), [angular samples](results/monopole_patterns.csv) and [COMSOL export](results/comsol_monopole_cut.csv).

Both benchmarks require finite scattering coefficients and valid power waves on every port at all seven requested frequencies. The DGTD HDF5 files also contain frequencies used to track the port mode. The 18 GHz sample lies outside the measurement band and fails the power check. It is flagged in the summary and excluded from every comparison.

## Reproduce the comparison

Run these commands from the repository root. They write the two line records and the monopole record to `runs/coaxial_monopole`. The plot command reuses the archived COMSOL and FDTD samples and writes new tables and figures to `runs/coaxial_monopole/comparison`.

```console
python testing/dgtd/coaxial_monopole/run_dgtd.py --through
python testing/dgtd/coaxial_monopole/run_dgtd.py --through --gpu 0
python testing/dgtd/coaxial_monopole/run_dgtd.py --gpu 0
python testing/dgtd/coaxial_monopole/plot.py --runs runs/coaxial_monopole --dgtd-only --through
```

Omit `--through` from the plot command to reuse the archived through-line. To refresh FDTD too, run `python testing/dgtd/coaxial_monopole/run_fdtd.py --gpu 0` and omit `--dgtd-only`. Run `plot.py` without arguments to redraw the archived figures in `figures/coaxial_monopole`. Use `--output` to change the destination.

The default DGTD model uses a standalone domain. Add `--coupled` to run the same driven eigenmode port inside a DGTD subgrid with a half-Courant Yee host. The host PML surrounds the tetrahedral domain. The port retains its own local backing. The coupled run uses LTS-Verlet by default and writes `dgtd_subgrid.h5`. The standalone run uses LTS-AB3 by default and writes `dgtd.h5`.

The standalone monopole partitions the vacuum at a half-width of 20 mm. This keeps tetrahedra that cross the 18 mm radiation surface clear of the PML starting at 21 mm.

## Compare local time stepping

Run the standalone through-line in separate output directories. Omit `--through` for the radiating antenna.

```console
python testing/dgtd/coaxial_monopole/run_dgtd.py --no-mesh-refinement --through --lts-levels 1 --gpu 0 --output runs/line_one
python testing/dgtd/coaxial_monopole/run_dgtd.py --no-mesh-refinement --through --integrator lts-ab3 --gpu 0 --output runs/line_lts
python testing/dgtd/compare_integrators.py line runs/line_one/through_cuda.h5 runs/line_lts/through_cuda.h5
```

Read `through_cuda.h5` from each directory with `spectra.load`. Compare the complex S11 and S21 arrays and the `time_loop_seconds` attribute on `/dgtd`. The local run also records `integration_dt`, `lts_levels`, `slow_tetrahedra` and the `element_time_stride` dataset. The launch, measurement and absorbing elements use the fine step. The standalone integrator options apply to both modeled and virtual port backings.

For the coupled control, compare the same mesh with one and four allowed LTS-Verlet levels. The port, backing and adjacent elements use the fine step. The host sets the output interval.

```console
python testing/dgtd/coaxial_monopole/run_dgtd.py --no-mesh-refinement --coupled --through --lts-levels 1 --gpu 0 --output runs/subgrid_line
python testing/dgtd/coaxial_monopole/run_dgtd.py --no-mesh-refinement --coupled --through --gpu 0 --output runs/subgrid_line_lts
python testing/dgtd/compare_integrators.py line runs/subgrid_line/subgrid_through_cuda.h5 runs/subgrid_line_lts/subgrid_through_cuda.h5
```

Omit `--through` and compare `dgtd_subgrid.h5` from separate directories with `compare_integrators.py monopole` for the radiating case.

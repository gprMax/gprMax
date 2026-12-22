# Coax through-line and finite-ground monopole

Both standalone benchmarks start from coarse sizing, use P2 fields with automatic Q2 geometry and run a refinement pilot. LTS-AB3 permits four step sizes. The [run summary](results/summary.json) records the mesh hashes, steps, port checks and timing for each solver.

## Matched through-line S11 and S21

The straight vacuum coax has a 2 mm inner radius and a 4.6 mm bore radius. Its eigenmode ports are 12 mm apart and terminate in 5 mm of axial PML. At the native line impedance, TEM theory gives S11 = 0 and S21 = exp(−j2πfL/c). The 0.7 ns runs use the [same seven frequencies](results/through.csv) from 3 to 6 GHz. The largest reflection is −109.29 dB and the maximum phase error is 0.000454°. The largest departure from 0 dB transmission is 0.0000162 dB.

![Coax transmission and reflection relative to TEM](figures/through.png)

The pilot kept the 15,742-element mesh, including 7,338 curved tetrahedra. The solver advances 8,070 tetrahedra at h, 2,951 at 2h, 2,122 at 4h and 2,599 at 8h. The largest absolute difference between four-thread OpenMP and CUDA over both complex S-parameters is 2.48 × 10⁻¹⁶.

## Radiating monopole

The monopole extends the pin 12 mm above a 1 mm thick PEC ground disk of radius 14 mm. All three solvers use vacuum and the same feed plane 6 mm below the ground. COMSOL RF 6.4 uses quadratic Nédélec fields and cubic geometry. A boundary eigenmode analysis at 6 GHz supplies the fundamental TEM mode for its Numeric waveguide port. gprMax FDTD voxelizes the conductors on a 0.5 mm Yee grid and terminates the feed with a virtual waveguide. gprMax DGTD meshes the conductors and uses an eigenmode port backed by PML. The pilot recommended local refinement. The 1.2 ns DGTD run used the accepted mesh of 23,671 tetrahedra, including 5,668 curved elements.

### Monopole S11 at 50 Ω

The monopole has one port. Its [complex S11](results/monopole_s11.csv) gives the reflection at the feed. The plots show magnitude and unwrapped phase at all seven frequencies.

![Monopole S11 magnitude and unwrapped phase from 3 to 6 GHz](figures/monopole_s11.png)

| Frequency (GHz) | COMSOL (dB) | gprMax DGTD (dB) | gprMax FDTD (dB) |
| ---: | ---: | ---: | ---: |
| 3.0 | −0.921 | −0.936 | −0.665 |
| 3.5 | −1.821 | −1.810 | −1.086 |
| 4.0 | −2.704 | −2.711 | −1.825 |
| 4.5 | −3.207 | −3.206 | −3.128 |
| 5.0 | −3.898 | −3.932 | −5.367 |
| 5.5 | −5.698 | −5.746 | −8.906 |
| 6.0 | −8.209 | −8.159 | −12.756 |

Across the band, gprMax DGTD differs from COMSOL by at most 0.050 dB in magnitude and 0.67° in phase. The maximum magnitude difference for gprMax FDTD is 4.547 dB.

### Radiation patterns

![Normalized monopole radiation patterns at three frequencies](figures/monopole.png)

Each φ = 0° cut is normalized to its own peak. The relative field error compares the normalized linear amplitudes with COMSOL over 37 angles.

| Solver | 3 GHz | 4.5 GHz | 6 GHz |
| --- | ---: | ---: | ---: |
| gprMax DGTD | 0.135% | 0.175% | 0.241% |
| gprMax FDTD | 14.59% | 27.14% | 9.31% |

See the [angular samples](results/monopole_patterns.csv) and [raw COMSOL modal coefficients and fields](results/comsol_monopole_cut.csv).

### Mesh and port checks

Three adaptive refinements at 6 GHz increased the COMSOL mesh from 134,911 to 241,611 tetrahedra. We repeated the three radiation frequencies on the preceding mesh of 200,104 tetrahedra. The largest changes were 0.00019 in complex S11 and 0.0012% in normalized cut amplitude. The [run summary](results/summary.json) gives the mesh quality and results at each check.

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

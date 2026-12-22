# DGTD comparisons

Each case contains the plotting data, comparison figures and commands to rerun either gprMax solver. Run the scripts from the repository root in a gprMax environment. The plotting scripts use NumPy, SciPy, pandas, h5py and Matplotlib. Each run script declares the sources, geometry and monitors in model order. DGTD passes the solids and sheets to Gmsh and generates its own tetrahedral mesh. The microstrip patch comparison scripts read the shared dimensions from `geometry.json`. The COMSOL references are stored as data for plotting.

The eight case directories separate numerical samples and run summaries in `results/` from rendered plots in `figures/`. The drivers, model inputs and plotting scripts stay at the case root. Keep full HDF5 solutions in a separate run directory. Use a fresh directory for each configuration.

Each standalone DGTD versus FDTD case has a `run_dgtd.py`, a `run_fdtd.py`, and a `plot.py`. For example, these commands run the same monopole with each solver and compare both outputs with COMSOL.

```console
python testing/dgtd/coaxial_monopole/run_dgtd.py --gpu 0
python testing/dgtd/coaxial_monopole/run_fdtd.py --gpu 0
python testing/dgtd/coaxial_monopole/plot.py --runs runs/coaxial_monopole
```

The PEC sphere, horn, patch and coaxial DGTD drivers start with coarse sizing and run the default mesh refinement pilot. Use `--no-mesh-refinement` to keep the starting mesh. The fixed-mesh interface tests and dedicated refinement controls specify their own settings. Omit `--gpu 0` for Cython/OpenMP. Use `--output DIRECTORY` to choose where a runner writes its data. The scattering and antenna cases also accept `--geometry-only`. Running a plotting script without arguments redraws the figure from the supplied data.

| Case | Reference | Outputs |
| --- | --- | --- |
| [PEC sphere](pec_sphere/README.md) | Analytic PEC Mie series | LTS-AB3 with a coarse mesh, automatic refinement and matched P1–P4 geometry |
| [Coax through-line and monopole](coaxial_monopole/README.md) | TEM theory for the line, COMSOL and gprMax FDTD for the antenna | Complex S11 and S21 for the line, input reflection and radiation cuts for the antenna |
| [Microstrip patch](microstrip_patch/README.md) | COMSOL frequency-domain FEM and voxelized Yee FDTD | Feed reflection and principal-plane radiation cuts |
| [Inset patch mesh refinement](mesh_refinement/README.md) | Original fine mesh and a DGTD response with manually refined slots | Pilot marks, conductor edge targets, both production meshes and complex S11 |
| [WR-90 horn](horn/README.md) | COMSOL frequency-domain FEM and Yee FDTD | Complex S11, E- and H-plane directivity, and solve times |
| [Sphere in a subgrid](subgrid_pec_sphere/README.md) | Mie series for PEC, conductive and Debye spheres, plus a 3:1 refined `SubGridHSG` reference for PEC | LTS-Verlet RCS, P1–P4 accuracy and CPU/CUDA comparisons |
| [Interface matching](subgrid_interface_matching/README.md) | Unmatched Whitney coupling on the same DG mesh and an all-Yee reference | Incident-side residual, transmission phase and amplitude, plus projection and local stepping checks |
| [Conductive interface matching](lossy_matching/README.md) | Geometric Whitney coupling with the same physical loss | Analytic spatial fit, modal reflection, pulse errors, cavity decay and automatic profile selection |
| [Subgrid stability](subgrid_stability/README.md) | Pulsed PEC cavity with a Yee-only reference | Curved PEC sphere with broadband matching and LTS-Verlet, plus long-time Whitney controls |
| [Local time stepping in a narrow gap](subgrid_pec_sphere/README.md#local-time-stepping) | Uniform Verlet on the same DGTD subgrid mesh | Complex far-field difference and solver time for a 0.25 mm PEC gap |

## Standalone port benchmarks

The four benchmarks below use the current driver defaults. A P1 pilot evaluates the coarse mesh before the P2 solve. Automatic geometry selects Q2. The LTS-AB3 solver can assign up to four step sizes. The pilot can keep the original mesh and a planar model can have zero curved elements.

| Benchmark | Final tetrahedra | Curved | Pilot decision | Result |
| --- | ---: | ---: | --- | --- |
| [Coax through-line](coaxial_monopole/figures/through.png) | 15,742 | 7,338 | Unchanged mesh | Peak S11 of −109.29 dB and maximum phase error of 0.000454° over 3–6 GHz |
| [Monopole](coaxial_monopole/figures/monopole_s11.png) | 23,671 | 5,668 | Accepted | Maximum S11 differences of 0.050 dB and 0.67° from COMSOL. [Pattern errors](coaxial_monopole/figures/monopole.png) of 0.135%, 0.175% and 0.241% at 3, 4.5 and 6 GHz |
| [WR-90 horn](horn/figures/reflection.png) | 25,064 | 0 | No nearby PEC edge | Sampled S11 minimum at 8.4 GHz for DGTD (−39.68 dB) and COMSOL (−39.34 dB) |
| [Microstrip patch](microstrip_patch/figures/reflection.png) | 34,054 | 3,872 | Accepted | Normalized pattern errors of 0.32–1.52% against COMSOL, with a 25 MHz shift in the sampled S11 minimum |

The DGTD runs use double precision and Gmsh 4.15.2. All four ran on CUDA and the through-line also ran on OpenMP. The [coaxial](coaxial_monopole/results/summary.json), [horn](horn/results/summary.json) and [patch](microstrip_patch/results/summary.json) summaries give the actual step populations and valid port samples. The CPU and CUDA jobs shared the machine, so the loop times describe these runs only. The Yee samples come from the original FDTD runs.

The fixed-spacing sphere, inset refinement, interface and stability controls retain their own configurations for comparisons across parameters. See the case guides for the reproduction flags.

## COMSOL antenna comparisons

COMSOL RF 6.4 uses cubic geometry and quadratic Nédélec fields. The monopole and patch use a [Numeric waveguide port](https://doc.comsol.com/6.4/doc/com.comsol.help.rf/rf_ug_radio_frequency.07.020.html). A boundary mode analysis supplies the fundamental coaxial TEM mode. Both gprMax solvers and COMSOL report S11 at the same plane and **50 Ω** for these antennas. The horn uses the rectangular TE10 mode.

| Antenna | Sweep tetrahedra | Frequencies | Comparison tetrahedra | Largest change in complex S11 |
| --- | ---: | ---: | ---: | ---: |
| [Monopole](coaxial_monopole/results/summary.json) | 241,611 | 7 | 200,104 | 0.00019 over three checks |
| [Patch](microstrip_patch/results/summary.json) | 145,023 | 23 | 113,730 | 0.01170 over six checks |
| [Horn](horn/results/summary.json) | 84,341 | 10 | 102,250 | 0.00010 at 8.4 GHz |

Each sweep uses a single mesh. We used longest-edge bisection guided by the electric and magnetic fields outside the PML. For each coaxial antenna we solved both adapted meshes again with the Numeric port. The table shows the largest absolute difference between the two complex reflection coefficients at the checked frequencies. The linked summaries record mesh quality, solver residuals and timings.

## PEC sphere plots

Both sweeps use seven frequencies from 2 to 5 GHz. Each entry is the band RMS of the relative angular RCS errors against Mie theory. Click a solver name for the frequency curves and the number of tetrahedra on each time step.

| Solver | P1/Q1 | P2/Q2 | P3/Q3 | P4/Q3 |
|---|---:|---:|---:|---:|
| [Standalone LTS-AB3](pec_sphere/figures/orders.png) | 5.479% | 0.296% | 0.152% | **0.054%** |
| [Subgrid LTS-Verlet](subgrid_pec_sphere/figures/orders.png) | 4.550% | **0.879%** | 1.001% | 1.026% |

The [geometry comparison](subgrid_pec_sphere/figures/geometry.png) pairs the error with CPU and CUDA solve times. The [interface comparison](subgrid_pec_sphere/figures/comparison.png) holds the P2/Q2 mesh fixed across matching profiles. A [closed-cavity test](subgrid_stability/figures/sphere_energy.png) tracks the energy after the source switches off.

## Field order, geometry and automatic refinement

The sphere study starts each run from `DGTDMesh("coarse", max_frequency=6e9)` and enables `mesh_refinement=True`. The default geometry follows the field order up to cubic. A P1 pilot estimates where to refine. Each run records the initial and final element counts, the pilot decision, the actual local step sizes and the error against Mie theory. Since the pilot can make different decisions for each geometry, these results compare complete solver configurations.

```console
python -m testing.dgtd.pec_sphere.run_orders --gpu 0 --output runs/sphere_orders
python -m testing.dgtd.pec_sphere.plot_orders --mode standalone --runs runs/sphere_orders --output runs/sphere_orders/standalone
python -m testing.dgtd.pec_sphere.plot_orders --mode subgrid --runs runs/sphere_orders --output runs/sphere_orders/subgrid
```

## Local time stepping

The default is `lts-ab3` in a standalone `DGTDDomain` and `lts-verlet` for `SubGridDGTD` in a Yee grid.

Sources, ports, wall models and materials use the selected integrator. The subgrid sphere and cavity have a Yee source. The coaxial case also exercises a source and an absorbing port inside the DGTD subgrid. For the following timing control, both runs use the same unrefined mesh. Changing the level limit can affect the refinement pilot.

```console
python testing/dgtd/coaxial_monopole/run_dgtd.py --no-mesh-refinement --gpu 0 --coupled --lts-levels 1 --output runs/monopole_uniform
python testing/dgtd/coaxial_monopole/run_dgtd.py --no-mesh-refinement --gpu 0 --coupled --integrator lts-verlet --output runs/monopole_lts
```

For either LTS method, `--lts-levels` accepts 1 through 4 and defaults to 4. A level count of 4 allows local steps of `h`, `2h`, `4h` and `8h`. Each mesh uses only the levels its stability limits and sources permit. A level count of 1 gives a uniform step. In a standalone domain the output interval is `2**(lts_levels - 1) * h`. A subgrid completes whole blocks inside each Yee half step and keeps the host output interval.

Use a separate output directory for each run. Under `/dgtd`, inspect `lts_levels`, the actual step multipliers in `element_time_stride` and the count of multipliers above one in `slow_tetrahedra`. A nearly uniform mesh may offer little benefit from local stepping. Compare spectra at the same frequencies over the same physical time window. You can compare two runs of the same LTS method with different level counts.

[Compare integrators](compare_integrators.py) checks the mesh, backend, order, material, boundary and interface matching metadata, and recording window. Use the same physical model and excitation for each run. The first file supplies the reference complex samples. The `sphere` option uses Mie theory for standalone PEC spheres and for PEC, conductive or Debye spheres in a DGTD subgrid. The `line`, `monopole` and `horn` options work in either region. The `patch` option compares the 50 Ω reflection and normalized pattern cuts of the standalone patch. For the two runs above use

```console
python testing/dgtd/compare_integrators.py monopole runs/monopole_uniform/dgtd_subgrid.h5 runs/monopole_lts/dgtd_subgrid.h5
```

The command prints a JSON report. For subgrid timings, keep the matching log beside each HDF5 file. Compare solve times on an otherwise idle device.

The DG interior can include conductivity, Cartesian diagonal anisotropy and electric dispersion. Keep the shared electric edges and adjacent Yee magnetic samples homogeneous and isotropic. Geometric Whitney coupling supports [conductive backgrounds](subgrid_interface_matching/README.md#homogeneous-conductive-background) and experimental [dispersive backgrounds](subgrid_interface_matching/README.md#homogeneous-dispersive-background) with identical material laws across the coupling faces. [Subgrid guide](../../docs/source/DGTD_subgrid.rst) · [Python regression suite](../../tests/dgtd)

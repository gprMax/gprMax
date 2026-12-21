# DGTD comparisons

Each case contains the plotting data, comparison figures and commands to rerun either gprMax solver. Run the scripts from the repository root in a gprMax environment. The plotting scripts use NumPy, SciPy, pandas, h5py and Matplotlib. Each run script declares the sources, geometry and monitors in model order. DGTD passes the solids and sheets to Gmsh and generates its own tetrahedral mesh. The microstrip patch comparison scripts read the shared dimensions from `geometry.json`. The COMSOL references are stored as data for plotting.

Each standalone DGTD versus FDTD case has a `run_dgtd.py`, a `run_fdtd.py`, and a `plot.py`. For example, these commands run the same monopole with each solver and compare both outputs with COMSOL.

```console
python testing/dgtd/coaxial_monopole/run_dgtd.py --gpu 0
python testing/dgtd/coaxial_monopole/run_fdtd.py --gpu 0
python testing/dgtd/coaxial_monopole/plot.py --runs runs/coaxial_monopole
```

Omit `--gpu 0` for Cython/OpenMP. Use `--output DIRECTORY` to choose where a runner writes its data. The scattering and antenna cases also accept `--geometry-only`. Running a plotting script without arguments redraws the figure from the supplied data.

| Case | Reference | Outputs |
| --- | --- | --- |
| [PEC sphere](pec_sphere/README.md) | Analytic PEC Mie series and three Yee FDTD spacings | Absolute bistatic RCS and CUDA stepping time for P1 and P2 on three matched meshes |
| [Coax through-line and monopole](coaxial_monopole/README.md) | TEM theory for the line, COMSOL and gprMax FDTD for the antenna | Complex S11 and S21 for the line, input reflection and radiation cuts for the antenna |
| [Microstrip patch](microstrip_patch/README.md) | COMSOL frequency-domain FEM and voxelized Yee FDTD | Feed reflection and principal-plane radiation cuts |
| [Inset patch mesh refinement](mesh_refinement/README.md) | Original fine mesh and a DGTD response with manually refined slots | Pilot marks, conductor edge targets, both production meshes and complex S11 |
| [WR-90 horn](horn/README.md) | COMSOL frequency-domain FEM and Yee FDTD | Complex S11, E- and H-plane directivity, and solve times |
| [Sphere in a subgrid](subgrid_pec_sphere/README.md) | Mie series for PEC, conductive and Debye spheres, plus a 3:1 refined `SubGridHSG` reference for PEC | Exterior Yee RCS and angular error for all five PEC interface settings |
| [Interface matching](subgrid_interface_matching/README.md) | Unmatched Whitney coupling on the same DG mesh and an all-Yee reference | Incident-side residual, transmission phase and amplitude, plus projection and local stepping checks |
| [Subgrid stability](subgrid_stability/README.md) | Pulsed PEC cavity with a Yee-only reference | Full-Courant matching sweep and longer Whitney controls in vacuum and with a dielectric inclusion |
| [Local time stepping in a narrow gap](subgrid_pec_sphere/README.md#local-time-stepping) | Uniform Verlet on the same DGTD subgrid mesh | Complex far-field difference and solver time for a 0.25 mm PEC gap |

## Comparing time integrators

| Region | Default | Other `--integrator` choices |
| --- | --- | --- |
| Standalone `DGTDDomain` | `rk4` | `ab3`, `lts-ab3` |
| `SubGridDGTD` in a Yee grid | `verlet` | `lts-verlet` |

Sources, ports, wall models and materials use the selected integrator. The subgrid sphere and cavity have a Yee source. The coaxial case also exercises a source and an absorbing port inside the DGTD subgrid.

```console
python testing/dgtd/coaxial_monopole/run_dgtd.py --gpu 0 --coupled --integrator verlet --output runs/monopole_uniform
python testing/dgtd/coaxial_monopole/run_dgtd.py --gpu 0 --coupled --integrator lts-verlet --output runs/monopole_lts
```

For either LTS method, `--lts-levels` accepts 1 through 4 and defaults to 4. A level count of 4 allows local steps of `h`, `2h`, `4h` and `8h`. Each mesh uses only the levels its stability limits and sources permit. A level count of 1 gives a uniform step. In a standalone domain the output interval is `2**(lts_levels - 1) * h`. A subgrid completes whole blocks inside each Yee half step and keeps the host output interval.

Use a separate output directory for each run. Under `/dgtd`, inspect `lts_levels`, the actual step multipliers in `element_time_stride` and the count of multipliers above one in `slow_tetrahedra`. A nearly uniform mesh may offer little benefit from local stepping. Compare spectra at the same frequencies over the same physical time window. You can compare two runs of the same LTS method with different level counts.

[Compare integrators](compare_integrators.py) checks the mesh, backend, order, material and boundary metadata, and recording window. Use the same physical model and excitation for each run. The first file supplies the reference complex samples. The `sphere` option uses Mie theory for standalone PEC spheres and for PEC, conductive or Debye spheres in a DGTD subgrid. The `line`, `monopole` and `horn` options work in either region. The `patch` option compares the 50 Ω reflection and normalized pattern cuts of the standalone patch. For the two runs above use

```console
python testing/dgtd/compare_integrators.py monopole runs/monopole_uniform/dgtd_subgrid.h5 runs/monopole_lts/dgtd_subgrid.h5
```

The command prints a JSON report. For subgrid timings, keep the matching log beside each HDF5 file. Compare solve times on an otherwise idle device.

The DG interior can include conductivity, Cartesian diagonal anisotropy and electric dispersion. Keep the shared electric edges and adjacent Yee magnetic samples homogeneous, isotropic, lossless and nondispersive. [Subgrid guide](../../docs/source/DGTD_subgrid.rst) · [Python regression suite](../../tests/dgtd)

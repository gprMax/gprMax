# DGTD verification and performance studies

For one simulation, see the [standalone](../../examples/dgtd/) and
[subgrid](../../examples/dgtd_subgrid/) case guides. The studies here use
those models where the physical problem is the same. Each report gives its
own controls, measurements and reproduction commands.

## Start with subgrid stability

The [closed cavity](subgrid_stability/) isolates energy exchange after the
source switches off. Inspect the physical field energy and the corrected
invariant separately. Redraw the archived trace from the repository root
without repeating the 50,000-step calculation.

```console
python -m testing.dgtd.subgrid_stability.plot_orders --output runs/stability_plot
```

![Closed-cavity energy and invariant](subgrid_stability/figures/sphere_energy.png)

| Study | Question |
|---|---|
| [Subgrid stability](subgrid_stability/) | Does a closed cavity gain energy after the pulse? |
| [Interface matching](subgrid_interface_matching/) | How much of an incident wave reflects from an empty box? |
| [Lossy interface](lossy_matching/) | Can physical attenuation be separated from interface error? |
| [Standalone sphere](pec_sphere/) | How do geometry and field order affect error against Mie theory? |
| [Coupled sphere](subgrid_pec_sphere/) | What changes when the scattered field crosses the Yee interface? |
| [Cubical SAR](sar_phantom/) | How do FDTD and both DGTD configurations average absorption over 1 g and 10 g of tissue? |
| [Antenna comparisons](antenna_comparisons/) | How do port spectra and patterns compare with FDTD, TEM theory and COMSOL? |
| [Mesh and order refinement](hp_refinement/) | What accuracy and work follow from changes in resolution and local time step? |
| [Acceleration measurements](acceleration_audit/) | Which operations dominate runtime on each backend? |

Use fresh run directories for new measurements. The [automated tests](../../tests/dgtd/)
check selected data and small models. The full sweeps can require a GPU and
considerably more time.

## Local time stepping

The default is `lts-ab3` in a standalone `DGTDDomain` and `lts-verlet` for `SubGridDGTD` in a Yee grid.

Sources, ports, wall models and materials use the selected integrator. The subgrid sphere and cavity have a Yee source. The coaxial case also exercises a source and an absorbing port inside the DGTD subgrid. For the following timing control, both runs use the same unrefined mesh. Changing the level limit can affect the refinement pilot.

```console
python examples/dgtd/coaxial_monopole/run_dgtd.py --no-mesh-refinement --gpu 0 --coupled --lts-levels 1 --output runs/monopole_uniform
python examples/dgtd/coaxial_monopole/run_dgtd.py --no-mesh-refinement --gpu 0 --coupled --integrator lts-verlet --output runs/monopole_lts
```

For either LTS method, `--lts-levels` accepts 1 through 4 and defaults to 4. A level count of 4 allows local steps of `h`, `2h`, `4h` and `8h`. Each mesh uses only the levels its stability limits and sources permit. A level count of 1 gives a uniform step. In a standalone domain the output interval is `2**(lts_levels - 1) * h`. A subgrid completes whole blocks inside each Yee half step and keeps the host output interval.

Use a separate output directory for each run. Under `/dgtd`, inspect `lts_levels`, the actual step multipliers in `element_time_stride` and the count of multipliers above one in `slow_tetrahedra`. A nearly uniform mesh may offer little benefit from local stepping. Compare spectra at the same frequencies over the same physical time window. You can compare two runs of the same LTS method with different level counts.

[Compare integrators](compare_integrators.py) checks the mesh, backend, order, material, boundary and interface matching metadata, and recording window. Use the same physical model and excitation for each run. The first file supplies the reference complex samples. The `sphere` option uses Mie theory for standalone PEC spheres and for PEC, conductive or Debye spheres in a DGTD subgrid. The `line`, `monopole` and `horn` options work in either region. The `patch` option compares the 50 Ω reflection and normalized pattern cuts of the standalone patch. For the two runs above use

```console
python testing/dgtd/compare_integrators.py monopole runs/monopole_uniform/dgtd_subgrid.h5 runs/monopole_lts/dgtd_subgrid.h5
```

The command prints a JSON report. For subgrid timings, keep the matching log beside each HDF5 file. Compare solve times on an otherwise idle device.

The DG interior can include conductivity, Cartesian diagonal anisotropy and electric dispersion. Keep the shared electric edges and adjacent Yee magnetic samples homogeneous and isotropic. Geometric Whitney coupling supports [conductive backgrounds](subgrid_interface_matching/README.md#homogeneous-conductive-background) and experimental [dispersive backgrounds](subgrid_interface_matching/README.md#homogeneous-dispersive-background) with identical material laws across the coupling faces. [Subgrid guide](../../docs/source/DGTD_subgrid.rst) · [Python regression suite](../../tests/dgtd)

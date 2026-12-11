# Coax through-line and finite-ground monopole

The straight vacuum coax has a 2 mm inner radius and a 4.6 mm bore radius. Its eigenmode ports are 12 mm apart and terminate in 5 mm of axial PML. At the native line impedance, TEM theory gives S11 = 0 and S21 = exp(−j2πfL/c). Across 3–6 GHz, the P2 CUDA run gives a maximum reflection of −64.17 dB and a maximum transmission phase error of 0.0146°. [Complex line samples](through.csv) · [Mesh hashes and backend comparison](summary.json)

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

The default DGTD model uses a standalone domain. Add `--coupled` to run the same driven eigenmode port inside a magnetic-collar subgrid with a half-Courant Yee host. The host PML surrounds the tetrahedral domain. The port retains its own local backing, and the solver uses synchronized RK4 for the driven subgrid. The coupled run writes `dgtd_subgrid.h5` and keeps the published standalone comparison in `dgtd.h5` separate.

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

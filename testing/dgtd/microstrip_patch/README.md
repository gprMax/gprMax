# Coax-fed microstrip patch antenna

A coaxial probe feeds a rectangular PEC patch on a finite FR-4 board. The comparison uses one [geometry specification](geometry.json) for COMSOL, gprMax FDTD and gprMax DGTD. All three measure reflection at the same cross-section of the coax, 5 mm below the substrate. The common reference impedance is 50 Ω.

| Quantity | Model value |
| --- | --- |
| Substrate | 43.4 × 37.4 × 2 mm, relative permittivity 4.4, conductivity 0.005 S/m |
| Patch | 17.4 × 24.4 × 1 mm PEC, centred at (−4.7, 0) mm |
| Ground | Same footprint as the substrate, 1 mm PEC |
| Coax | Air dielectric, 2 mm pin radius, 4.6 mm bore radius, probe at (0, 0) mm |
| Frequency range | 3–5.5 GHz, 23 reflection samples and 11 radiation frequencies |

COMSOL uses quadratic frequency-domain Nédélec elements and a coaxial lumped port. gprMax DGTD uses P2 fields on a Gmsh tetrahedral mesh and an eigenmode port with PML backing. Both construct the physical antenna from the specified solids. The straight-sided DGTD tetrahedra approximate the circular conductor surfaces by facets. gprMax FDTD assigns the same solids to a 0.5 mm Yee grid and uses an eigenmode port with a virtual waveguide termination. The two time-domain records are 5 ns long.

![Antenna plan and port discretizations](mesh.png)

The plan view overlays the nominal board and patch outlines on the Yee metal cells. The voxelized patch measures 17.5 × 24.0 mm. The other panels show the solved port cross-sections at the same scale. Circles mark the nominal pin and bore radii. The COMSOL and DGTD panels show triangle edges joining mesh vertices.

![Input reflection across the sweep and near resonance](reflection.png)

The [reflection table](s11.csv) contains the real and imaginary parts of the 50 Ω reflection coefficient. The comparison renormalizes each gprMax wave ratio from its port impedance to 50 Ω. The FDTD impedance comes from the voltage across the dielectric and the power carried by the exported numerical mode. Near the minimum, COMSOL solves at 25 MHz intervals and the two gprMax solvers evaluate the DFT of their 5 ns records at the same frequencies. The time window also affects the depth of a narrow reflection minimum.

![Principal-plane radiation patterns at three frequencies](patterns.png)

The [angular samples](patterns.csv) contain the total far-field magnitude every 5° in the xz and yz planes. At each frequency, each solver's two cuts share one normalization. This retains their relative levels and permits a comparison of pattern shape.

| Solver | Frequency of lowest sampled reflection | Reflection at that sample | Normalized pattern error vs COMSOL, 3–5.5 GHz |
| --- | ---: | ---: | ---: |
| COMSOL | 3.675 GHz | −29.43 dB | Reference |
| gprMax FDTD | 3.700 GHz | −20.93 dB | 1.15–13.68% |
| gprMax DGTD | 3.725 GHz | −25.94 dB | 0.32–2.13% |

The last column gives the range over the eleven radiation frequencies. At each frequency, the relative L2 error is the norm of the difference between the two solvers' 74 linear field magnitudes divided by the norm of the COMSOL magnitudes. gprMax FDTD placed the reflection minimum closer to the COMSOL frequency. The gprMax DGTD minimum was 3.49 dB shallower than the COMSOL minimum.

COMSOL 6.4 build 293 used 73,965 tetrahedra. Both gprMax runs used double precision. FDTD took 5,194 steps on a 160³ grid on an RTX 4070 Laptop GPU. The archived fixed-step DGTD run recorded 171,417 samples on an NVIDIA TITAN RTX. Gmsh 4.15.2 generated 32,362 tetrahedra (SHA-256 prefix `d316b0e38199`).

On the same mesh, LTS-AB3 advanced 30,036 tetrahedra at twice the fine step. The LTS-AB3 result placed the minimum at 3.725 GHz.

## Run the solvers

From the repository root, run either solver independently. Both commands write to `runs/microstrip_patch` by default. Use `--output DIRECTORY` to change it, omit `--gpu 0` for Cython/OpenMP, or add `--geometry-only` to build the model without time stepping.

The local time stepping results here use `--lts-levels 2`. Omit this option to allow up to four levels.

```console
python testing/dgtd/microstrip_patch/run_dgtd.py --gpu 0
python testing/dgtd/microstrip_patch/run_fdtd.py --gpu 0
python testing/dgtd/microstrip_patch/run_dgtd.py --gpu 0 --integrator lts-ab3 --lts-levels 2 --output runs/patch_lts
python testing/dgtd/compare_integrators.py patch runs/microstrip_patch/dgtd.h5 runs/patch_lts/dgtd.h5
```

The current standalone driver starts from coarse Q2 geometry, runs the default refinement pilot and uses LTS-AB3 with up to four levels. The figures above retain the original straight-sided mesh and timings. The feed has an explicit, shielded backing PML. The vacuum partition keeps elements on the radiation surface clear of the exterior PML. Use separate output directories for timing comparisons and check the mesh hashes.

## Plot the comparison

Redraw the published data, or use `--runs` to read your simulation outputs. Figures are written to `figures/microstrip_patch` by default. Use `--output DIRECTORY` to select another destination.

```console
python testing/dgtd/microstrip_patch/plot.py
python testing/dgtd/microstrip_patch/plot.py --runs runs/microstrip_patch
python testing/dgtd/microstrip_patch/plot.py --dgtd runs/microstrip_patch/dgtd.h5
```

The last command replaces just the DGTD curves and port mesh in the comparison. It uses the archived Yee data. The retained COMSOL reference consists of the reflection and pattern tables and the exported port mesh.

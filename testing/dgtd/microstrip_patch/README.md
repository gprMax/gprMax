# Coax-fed microstrip patch antenna

A coaxial probe feeds a rectangular PEC patch on a finite FR-4 board. The comparison uses one [geometry specification](geometry.json) for COMSOL, gprMax FDTD and gprMax DGTD. All three measure reflection at the same cross-section of the coax, 5 mm below the substrate. The common reference impedance is 50 Ω.

| Quantity | Model value |
| --- | --- |
| Substrate | 43.4 × 37.4 × 2 mm, relative permittivity 4.4, conductivity 0.005 S/m |
| Patch | 17.4 × 24.4 × 1 mm PEC, centred at (−4.7, 0) mm |
| Ground | Same footprint as the substrate, 1 mm PEC |
| Coax | Air dielectric, 2 mm pin radius, 4.6 mm bore radius, probe at (0, 0) mm |
| Frequency range | 3–5.5 GHz, 23 reflection samples and 11 radiation frequencies |

COMSOL uses quadratic Nédélec fields and cubic geometry. A boundary eigenmode analysis at 3.7 GHz supplies the fundamental TEM mode for the Numeric waveguide port. gprMax DGTD uses P2 fields on a Gmsh tetrahedral mesh and an eigenmode port with PML backing. Both construct the physical antenna from the specified solids. The automatic Q2 geometry in DGTD follows the circular pin and bore. gprMax FDTD assigns the same solids to a 0.5 mm Yee grid and uses an eigenmode port with a virtual waveguide termination. The two time-domain records are 5 ns long.

![Antenna plan and port discretizations](figures/mesh.png)

The plan view overlays the nominal board and patch outlines on the Yee metal cells. The voxelized patch measures 17.5 × 24.0 mm. The other panels show the solved port cross-sections at the same scale. Circles mark the nominal pin and bore radii. The COMSOL panel joins the exported corner vertices with straight lines. The solver uses cubic elements along the circular boundaries. The DGTD panel evaluates each edge through its three geometry nodes, including the midpoints on the circular boundaries. The [mesh data](results/geometry.npz) also contain the Yee metal masks.

![Input reflection across the sweep and near resonance](figures/reflection.png)

The [reflection table](results/s11.csv) contains the real and imaginary parts of the 50 Ω reflection coefficient. All three solvers report S11 at 50 Ω. Near the minimum, COMSOL solves at 25 MHz intervals and the two gprMax solvers evaluate the DFT of their 5 ns records at the same frequencies. The time window also affects the depth of a narrow reflection minimum.

![Principal-plane radiation patterns at three frequencies](figures/patterns.png)

The [angular samples](results/patterns.csv) contain the total far-field magnitude every 5° in the xz and yz planes. At each frequency, each solver's two cuts share one normalization. This retains their relative levels and permits a comparison of pattern shape.

| Solver | Frequency of lowest sampled reflection | Reflection at that sample | RMS complex S11 error | Normalized pattern error |
| --- | ---: | ---: | ---: | ---: |
| COMSOL | 3.700 GHz | −35.36 dB | Reference | Reference |
| gprMax FDTD | 3.700 GHz | −20.93 dB | 0.0761 | 1.09–11.90% |
| gprMax DGTD | 3.725 GHz | −38.48 dB | 0.0768 | 0.32–1.52% |

COMSOL and FDTD reach their sampled minima at the same frequency. The DGTD minimum lies one 25 MHz sample higher and is 3.12 dB deeper than the COMSOL minimum. The two gprMax solvers have similar RMS differences in complex S11 over all 23 samples. DGTD gives the smaller pattern error at each of the eleven radiation frequencies. At each frequency the relative L2 error divides the norm of the differences in 74 normalized linear field amplitudes by the norm of the COMSOL amplitudes. At 3.75 GHz the errors are 0.39% for DGTD and 1.69% for FDTD.

Three adaptive refinements at 3.7 GHz increased the COMSOL mesh from 73,965 to 145,023 tetrahedra. We used the Numeric waveguide port on the final mesh and repeated six samples on the preceding mesh of 113,730 tetrahedra. The largest change in complex S11 at the four checks from 3.675 to 3.750 GHz was 0.00084. At 5.5 GHz the change was 0.01170. The largest relative change in the normalized pattern was 0.202%.

The FDTD comparison used 5,194 steps on a 160³ grid. The double-precision DGTD run started with 32,267 tetrahedra at coarse sizing. The 4,387-element pilot led to a refined mesh with 34,054 tetrahedra, including 3,872 curved elements. LTS-AB3 used all four levels and recorded 81,569 samples. The [run summary](results/summary.json) gives the step populations, mesh hash, timing and port validity checks.

## Reproduce the comparison

From the repository root, run the standalone model and extract its results with the archived FDTD and COMSOL samples.

```console
python testing/dgtd/microstrip_patch/run_dgtd.py --gpu 0
python testing/dgtd/microstrip_patch/plot.py --dgtd runs/microstrip_patch/dgtd.h5
```

To refresh the Yee comparison too, run the following commands in the same checkout.

```console
python testing/dgtd/microstrip_patch/run_fdtd.py --gpu 0
python testing/dgtd/microstrip_patch/plot.py --runs runs/microstrip_patch
```

For a new COMSOL export, pass `--fem` with the raw Numeric port samples before renormalization. Keep the corresponding `port_mesh.csv` beside the first export. The input requires the real and imaginary parts of S11 and of Ex, Ey and Ez for each frequency and angle.

The extracted tables, mesh and figures go to `runs/microstrip_patch/comparison`. Run `plot.py` without arguments to redraw the archived figures in `figures/microstrip_patch`. Use `--output` to select a different destination. Omit `--gpu 0` to run on OpenMP. The feed has a shielded backing PML. A vacuum partition keeps the elements that intersect the radiation surface clear of the exterior PML.

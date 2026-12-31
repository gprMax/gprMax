# DGTD antenna validation

Use the [coaxial monopole and through-line](../../../examples/dgtd/coaxial_monopole/README.md), [WR-90 horn](../../../examples/dgtd/horn/README.md) and [microstrip patch](../../../examples/dgtd/microstrip_patch/README.md) guides to regenerate plots or run a model. Each example includes the reference samples, including the COMSOL exports used by its plotter. The tables below document the archived runs. Commands in this guide assume a source checkout and start at the repository root.

## Standalone port benchmarks

The three radiating DGTD cases use upwind numerical fluxes from both sides of each fitted Huygens face. The matched through-line tests the feed without a radiation monitor. The counts below include the auxiliary tetrahedra in each matched guide. A P1 pilot evaluates the coarse mesh before the P2 solve. Automatic geometry selects Q2. The LTS-AB3 solver can assign up to four step sizes. The pilot can keep the original mesh and a planar model can have zero curved elements.

| Benchmark | Final tetrahedra | Curved | Pilot decision | Result |
| --- | ---: | ---: | --- | --- |
| [Coax through-line](../../../examples/dgtd/coaxial_monopole/figures/through.png) | 32,322 | 10,878 | Unchanged mesh | Peak S11 of −116.48 dB and maximum phase error of 0.000394° over 3–6 GHz |
| [Monopole](../../../examples/dgtd/coaxial_monopole/figures/monopole_s11.png) | 34,316 | 7,447 | Accepted | Maximum S11 differences of 0.065 dB and 0.60° from COMSOL. [Pattern errors](../../../examples/dgtd/coaxial_monopole/figures/monopole.png) of 0.173%, 0.257% and 0.176% at 3, 4.5 and 6 GHz |
| [WR-90 horn](../../../examples/dgtd/horn/figures/reflection.png) | 27,579 | 0 | Accepted | Sampled S11 minimum at 8.4 GHz for DGTD (−40.20 dB) and COMSOL (−39.34 dB) |
| [Microstrip patch](../../../examples/dgtd/microstrip_patch/figures/reflection.png) | 46,877 | 5,922 | Accepted | Normalized pattern errors of 0.38–1.93% against COMSOL, with a 25 MHz shift in the sampled S11 minimum |

The DGTD runs use double precision and Gmsh 4.15.2. All four ran on CUDA and the through-line also ran on OpenMP. The [coaxial](../../../examples/dgtd/coaxial_monopole/results/summary.json), [horn](../../../examples/dgtd/horn/results/summary.json) and [patch](../../../examples/dgtd/microstrip_patch/results/summary.json) summaries give the actual step populations and valid port samples. The CPU and CUDA jobs shared the machine, so the loop times describe these runs only.

We repeated all three Yee runs in double precision on CUDA with the default automatic tracking and midpoint refinement. All 71 published frequencies passed both S-parameter validity checks. The monopole and patch tables retain their original samples, which matched the reruns within 2 × 10⁻¹² in complex S11. The horn tables and plots use the new run. Its 16 additional modal solves improve interpolation across the passband. The 41 output frequencies stay fixed.

## COMSOL antenna comparisons

COMSOL RF 6.4 uses cubic geometry and quadratic Nédélec fields. The monopole and patch use a [Numeric waveguide port](https://doc.comsol.com/6.4/doc/com.comsol.help.rf/rf_ug_radio_frequency.07.020.html). A boundary mode analysis supplies the fundamental coaxial TEM mode. Both gprMax solvers and COMSOL report S11 at the same plane and **50 Ω** for these antennas. The horn uses the rectangular TE10 mode.

| Antenna | Sweep tetrahedra | Frequencies | Comparison tetrahedra | Largest change in complex S11 |
| --- | ---: | ---: | ---: | ---: |
| [Monopole](../../../examples/dgtd/coaxial_monopole/results/summary.json) | 241,611 | 7 | 200,104 | 0.00019 over three checks |
| [Patch](../../../examples/dgtd/microstrip_patch/results/summary.json) | 145,023 | 23 | 113,730 | 0.01170 over six checks |
| [Horn](../../../examples/dgtd/horn/results/summary.json) | 84,341 | 10 | 102,250 | 0.00010 at 8.4 GHz |

Each sweep uses a single mesh. We used longest-edge bisection guided by the electric and magnetic fields outside the PML. For each coaxial antenna we solved both adapted meshes again with the Numeric port. The table shows the largest absolute difference between the two complex reflection coefficients at the checked frequencies. The linked summaries record mesh quality, solver residuals and timings.

## Coaxial feed and monopole

Both standalone benchmarks start from coarse sizing, use P2 fields with automatic Q2 geometry and run a refinement pilot. LTS-AB3 permits four step sizes. The [run summary](../../../examples/dgtd/coaxial_monopole/results/summary.json) records the mesh hashes, steps, port checks and timing for each solver.

### Matched through-line S11 and S21

The straight vacuum coax has a 2 mm inner radius and a 4.6 mm bore radius. Its eigenmode ports are 12 mm apart. Each port has a matched auxiliary guide with 30 axial layers, including 12 PML layers. At the native line impedance, TEM theory gives S11 = 0 and S21 = exp(−j2πfL/c). The 0.7 ns runs use the [same seven frequencies](../../../examples/dgtd/coaxial_monopole/results/through.csv) from 3 to 6 GHz. The largest reflection is −116.48 dB and the maximum phase error is 0.000394°. The largest departure from 0 dB transmission is 0.0000419 dB.

![Coax transmission and reflection relative to TEM](../../../examples/dgtd/coaxial_monopole/figures/through.png)

The pilot kept the 32,322-element mesh, with 7,482 tetrahedra in the physical domain and 24,840 in the two matched guides. The solver advances 26,419 tetrahedra at h, 2,375 at 2h, 1,657 at 4h and 1,871 at 8h. The largest absolute difference between four-thread OpenMP and CUDA over both complex S-parameters is 8.57 × 10⁻¹⁶.

### Radiating monopole

The monopole extends the pin 12 mm above a 1 mm thick PEC ground disk of radius 14 mm. All three solvers use vacuum and the same feed plane 6 mm below the ground. COMSOL RF 6.4 uses quadratic Nédélec fields and cubic geometry. A boundary eigenmode analysis at 6 GHz supplies the fundamental TEM mode for its Numeric waveguide port. gprMax FDTD voxelizes the conductors on a 0.5 mm Yee grid and terminates the feed with a virtual waveguide. gprMax DGTD meshes the conductors and uses an eigenmode port backed by PML. The pilot recommended local refinement. The 1.2 ns DGTD run used the accepted mesh of 34,316 tetrahedra, including 7,447 curved elements.

#### Monopole S11 at 50 Ω

The monopole has one port. Its [complex S11](../../../examples/dgtd/coaxial_monopole/results/monopole_s11.csv) gives the reflection at the feed. The plots show magnitude and unwrapped phase at all seven frequencies.

For FDTD, the lower requested endpoint is 1 GHz. This keeps a low-frequency mode ambiguity in the spectral guard, where automatic tracking can trim the guard and retain the broadband mode across 3–6 GHz. A 0.15 GHz lower endpoint instead triggered a single-anchor fallback at 9.075 GHz.

![Monopole S11 magnitude and unwrapped phase from 3 to 6 GHz](../../../examples/dgtd/coaxial_monopole/figures/monopole_s11.png)

| Frequency (GHz) | COMSOL (dB) | gprMax DGTD (dB) | gprMax FDTD (dB) |
| ---: | ---: | ---: | ---: |
| 3.0 | −0.921 | −0.936 | −0.665 |
| 3.5 | −1.821 | −1.817 | −1.086 |
| 4.0 | −2.704 | −2.714 | −1.825 |
| 4.5 | −3.207 | −3.183 | −3.128 |
| 5.0 | −3.898 | −3.927 | −5.367 |
| 5.5 | −5.698 | −5.763 | −8.906 |
| 6.0 | −8.209 | −8.159 | −12.756 |

Across the band, gprMax DGTD differs from COMSOL by at most 0.065 dB in magnitude and 0.60° in phase. The maximum magnitude difference for gprMax FDTD is 4.547 dB.

#### Radiation patterns

![Normalized monopole radiation patterns at three frequencies](../../../examples/dgtd/coaxial_monopole/figures/monopole.png)

Each φ = 0° cut is normalized to its own peak. The relative field error compares the normalized linear amplitudes with COMSOL over 37 angles.

| Solver | 3 GHz | 4.5 GHz | 6 GHz |
| --- | ---: | ---: | ---: |
| gprMax DGTD | 0.173% | 0.257% | 0.176% |
| gprMax FDTD | 14.59% | 27.14% | 9.31% |

See the [angular samples](../../../examples/dgtd/coaxial_monopole/results/monopole_patterns.csv) and [raw COMSOL modal coefficients and fields](../../../examples/dgtd/coaxial_monopole/results/comsol_monopole_cut.csv).

#### Mesh and port checks

Three adaptive refinements at 6 GHz increased the COMSOL mesh from 134,911 to 241,611 tetrahedra. We repeated the three radiation frequencies on the preceding mesh of 200,104 tetrahedra. The largest changes were 0.00019 in complex S11 and 0.0012% in normalized cut amplitude. The [run summary](../../../examples/dgtd/coaxial_monopole/results/summary.json) gives the mesh quality and results at each check.

Both benchmarks require finite scattering coefficients and valid power waves on every port at all seven requested frequencies. The DGTD HDF5 files also contain frequencies used to track the port mode. The 18 GHz sample lies outside the measurement band and fails the power check. It is flagged in the summary and excluded from every comparison.

### Check the time integrator

Add `--through` to substitute the matched line. Refreshing the through-line plot requires both an OpenMP and a CUDA file on matching meshes, plus the standalone monopole run above. On CPU-only machines, omit `--through` from the plot command to retain the archived line results.

```console
python -m examples.dgtd.coaxial_monopole.run_dgtd --through
python -m examples.dgtd.coaxial_monopole.run_dgtd --through --gpu 0
python -m examples.dgtd.coaxial_monopole.plot --runs runs/coaxial_monopole --dgtd-only --through
```

For a coupled model, add `--coupled` to the solver command. A Yee host surrounds the DGTD region. The host owns the outer PML and sets the output clock, while the feed keeps its local backing. Coupled runs default to LTS-Verlet. They write `dgtd_subgrid.h5` for the antenna and `subgrid_through_cpu.h5` or `subgrid_through_cuda.h5` for the line.

To isolate local time stepping, keep the mesh fixed and compare the complex S11 and S21 arrays with [spectra.load](../../../examples/dgtd/coaxial_monopole/spectra.py). Use [compare_integrators.py](../compare_integrators.py) to check that the two runs share the same mesh and report the differences.

```console
python -m examples.dgtd.coaxial_monopole.run_dgtd --through --no-mesh-refinement --lts-levels 1 --output runs/line_one
python -m examples.dgtd.coaxial_monopole.run_dgtd --through --no-mesh-refinement --lts-levels 4 --output runs/line_lts
python testing/dgtd/compare_integrators.py line runs/line_one/through_cpu.h5 runs/line_lts/through_cpu.h5
```

## WR-90 horn

A 22.86 × 10.16 mm vacuum guide feeds a 30 mm PEC flare with a 42 × 32 mm aperture. The common TE10 reference plane lies 12 mm behind the throat. The E-plane is yz, the H-plane is xz and boresight is +z. The Yee model uses 0.635 × 0.635 × 1 mm cells with staircased walls. COMSOL uses quadratic Nédélec fields, cubic geometry and a spherical PML.

The standalone DGTD run uses P2 fields, automatic Q2 geometry and LTS-AB3 over 3 ns. The pilot refined the initial mesh from 27,026 to 27,579 tetrahedra, with 24,411 in the physical domain and 3,168 in the virtual feed. The walls are planar, so all elements are affine. The solver advanced 3,368 elements at h, 13,107 at 2h, 11,100 at 4h and 4 at 8h.

![Reflection of the WR-90 horn at the TE10 feed plane](../../../examples/dgtd/horn/figures/reflection.png)

| Solver | Lowest sampled S11 | Frequency | Largest absolute complex S11 difference from COMSOL | Largest main-beam RMS error |
| --- | ---: | ---: | ---: | ---: |
| COMSOL | −39.34 dB | 8.4 GHz | Reference | Reference |
| gprMax FDTD | −40.61 dB | 8.4 GHz | 0.01952 | 0.142 dB |
| gprMax DGTD | −40.20 dB | 8.4 GHz | 0.00428 | 0.091 dB |

COMSOL excites the rectangular TE10 mode with 1 W. Both gprMax solvers use the fundamental eigenmode. COMSOL refined the mesh at 8.4 GHz from 70,386 to 84,341 tetrahedra. The ten-frequency sweep used that mesh. A further check with 102,250 tetrahedra changed complex S11 by 0.00010 at 8.4 GHz.

The [reflection table](../../../examples/dgtd/horn/results/s11.csv) contains 41 frequencies per gprMax solver and ten COMSOL samples. The complex error uses only the ten shared frequencies. The circles show individual COMSOL solutions. The minima are taken from each solver's sampled sweep.

![Directivity in the principal planes from 8 to 12 GHz](../../../examples/dgtd/horn/figures/patterns.png)

The [angular samples](../../../examples/dgtd/horn/results/far_field_cuts.csv) give directivity every 5°. For each plane and frequency, the [beam and power table](../../../examples/dgtd/horn/results/metrics.csv) specifies the angular interval used for the RMS error in dB. The last column above gives the largest of these ten errors. Integrated radiation was 98.39–99.44% of the accepted power in DGTD and 101.39–103.41% in COMSOL across the five pattern frequencies. The excess above 100% in the lossless model is a numerical power balance error. The [run summary](../../../examples/dgtd/horn/results/summary.json) separates the COMSOL adaptation, frequency sweep and mesh check times. The Yee and DGTD timings cover different machines and solve scopes.

## Coax-fed microstrip patch

COMSOL uses quadratic Nédélec fields and cubic geometry. A boundary eigenmode analysis at 3.7 GHz supplies the fundamental TEM mode for the Numeric waveguide port. gprMax DGTD uses P2 fields on a Gmsh tetrahedral mesh and an eigenmode port with PML backing. Both construct the physical antenna from the specified solids. The automatic Q2 geometry in DGTD follows the circular pin and bore. gprMax FDTD assigns the same solids to a 0.5 mm Yee grid and uses an eigenmode port with a virtual waveguide termination. The two time-domain records are 5 ns long.

### Inspect the mesh

![Antenna plan and port discretizations](../../../examples/dgtd/microstrip_patch/figures/mesh.png)

The plan view overlays the nominal board and patch outlines on the Yee metal cells. The voxelized patch measures 17.5 × 24.0 mm. The other panels show the solved port cross-sections at the same scale. Circles mark the nominal pin and bore radii. The COMSOL panel joins the exported corner vertices with straight lines. The solver uses cubic elements along the circular boundaries. The DGTD panel evaluates each edge through its three geometry nodes, including the midpoints on the circular boundaries. The [mesh data](../../../examples/dgtd/microstrip_patch/results/geometry.npz) also contain the Yee metal masks.

### Compare reflection and radiation

![Input reflection across the sweep and near resonance](../../../examples/dgtd/microstrip_patch/figures/reflection.png)

The [reflection table](../../../examples/dgtd/microstrip_patch/results/s11.csv) contains the real and imaginary parts of the 50 Ω reflection coefficient. All three solvers report S11 at 50 Ω. Near the minimum, COMSOL solves at 25 MHz intervals and the two gprMax solvers evaluate the DFT of their 5 ns records at the same frequencies. The time window also affects the depth of a narrow reflection minimum.

![Principal-plane radiation patterns at three frequencies](../../../examples/dgtd/microstrip_patch/figures/patterns.png)

The [angular samples](../../../examples/dgtd/microstrip_patch/results/patterns.csv) contain the total far-field magnitude every 5° in the xz and yz planes. At each frequency, each solver's two cuts share one normalization. This retains their relative levels and permits a comparison of pattern shape.

| Solver | Frequency of lowest sampled reflection | Reflection at that sample | RMS complex S11 error | Normalized pattern error |
| --- | ---: | ---: | ---: | ---: |
| COMSOL | 3.700 GHz | −35.36 dB | Reference | Reference |
| gprMax FDTD | 3.700 GHz | −20.93 dB | 0.0761 | 1.09–11.90% |
| gprMax DGTD | 3.725 GHz | −28.39 dB | 0.0972 | 0.38–1.93% |

COMSOL and FDTD reach their sampled minima at the same frequency. The DGTD minimum lies one 25 MHz sample higher and is 6.97 dB shallower than the COMSOL minimum. FDTD gives the smaller RMS difference in complex S11 over all 23 samples. DGTD gives the smaller pattern error at each of the eleven radiation frequencies. At each frequency the relative L2 error divides the norm of the differences in 74 normalized linear field amplitudes by the norm of the COMSOL amplitudes. At 3.75 GHz the errors are 0.45% for DGTD and 1.69% for FDTD.

### Check convergence

Three adaptive refinements at 3.7 GHz increased the COMSOL mesh from 73,965 to 145,023 tetrahedra. We used the Numeric waveguide port on the final mesh and repeated six samples on the preceding mesh of 113,730 tetrahedra. The largest change in complex S11 at the four checks from 3.675 to 3.750 GHz was 0.00084. At 5.5 GHz the change was 0.01170. The largest relative change in the normalized pattern was 0.202%.

The FDTD comparison used 5,194 steps on a 160³ grid. The double-precision DGTD run started with 42,104 tetrahedra at coarse sizing. The 6,781-element pilot led to a refined mesh with 46,877 tetrahedra, including 5,922 curved elements. LTS-AB3 used all four levels and recorded 74,319 samples. The [run summary](../../../examples/dgtd/microstrip_patch/results/summary.json) gives the step populations, mesh hash, timing and port validity checks.

## Coupled horn checks

### WR-90 example on a Yee grid

The [coupled horn](../../../examples/dgtd_subgrid/horn/README.md) uses a different mesh from the standalone benchmark. Run it with two different limits on the number of local time steps and compare the 41 complex S11 samples and five radiation patterns.

```console
python -m examples.dgtd_subgrid.horn.dgtd_horn --hybrid --integrator verlet --gpu 0 --output runs/subgrid_horn/regular
python -m examples.dgtd_subgrid.horn.dgtd_horn --hybrid --integrator lts-verlet --lts-levels 2 --gpu 0 --output runs/subgrid_horn/lts
python testing/dgtd/compare_integrators.py horn runs/subgrid_horn/regular.h5 runs/subgrid_horn/lts.h5
```

### Copper guide and horn walls

Add `--copper` to the coupled horn to exercise a four-pole surface impedance on the guide, virtual extension and flare. The option works with all five integrators. Omit `--hybrid` for the standalone domain.

```console
python -m examples.dgtd_subgrid.horn.dgtd_horn --hybrid --copper --integrator verlet --gpu 0 --output runs/copper/regular
python -m examples.dgtd_subgrid.horn.dgtd_horn --hybrid --copper --integrator lts-verlet --lts-levels 2 --gpu 0 --output runs/copper/lts
```

The PEC horn comparison requires valid power waves throughout the band. In the lossy guide, appreciable reactive flux can invalidate a power interpretation while the complex mode coefficients remain usable. For this case compare the coefficient ratios directly.

```python
import h5py
import numpy as np

def coefficients(name):
    with h5py.File(f"runs/copper/{name}.h5") as h:
        port = h["dgtd/eigenmode_ports/port1"]
        assert port["coefficient_valid_S"][:].all()
        return port["frequency"][:], port["S"][0, :]

f, regular = coefficients("regular")
g, local = coefficients("lts")
np.testing.assert_array_equal(f, g)
print(np.max(abs(local - regular)))
```

For standalone files, read `eigenmode_ports/port1` at the file root. Report the coefficient ratios and the power-validity mask separately.

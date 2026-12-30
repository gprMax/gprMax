# Compare material losses in a 2.45 GHz patch

A matched vacuum coax excites the same probe-fed rectangular patch in both
models. The PEC case has a lossless board. The copper case uses a surface
impedance on the patch and ground and finite conductivity in the board.
Both changes affect the comparison. Separate controls would be needed to
attribute the loss to each material.

The [dimensions](geometry.json) are in millimetres relative to the centre
of the probe on the top of the ground plane. The 26.1 × 36.6 mm patch sits
on a 65.1 × 56.1 × 3 mm substrate with relative permittivity 4.4. The two
models use a PEC pin and coax shield, a 3 mm pin radius, a 6.9 mm bore
radius and a reference plane 7.5 mm below the substrate. The domain has
a 14 mm PML and an air partition outside the 82 × 76 × 56 mm Huygens box.
The [3–5.5 GHz patch](../microstrip_patch/) is a separate example.

The board conductivity of 0.01199437 S/m corresponds to a loss tangent
of 0.02 at 2.45 GHz. With fixed conductivity, the loss tangent varies
inversely with frequency. Copper conductivity is 58 MS/m. The report
checks the poles, the real part of the impedance and its relative error
against the bulk-conductor formula at 1,001 frequencies from 0.25 to 5 GHz.

## Inspect the feed

Run from the directory containing `examples/` with gprMax, Gmsh, SciPy,
NumPy and h5py installed. These previews write the mesh and the feed
mode fields without advancing time.

```console
python -m examples.dgtd.patch_2450.run pec --geometry-only --verify-feed --output runs/preview_p1
python -m examples.dgtd.patch_2450.run pec --geometry-only --verify-feed --order 2 --output runs/preview_p2
```

Read `ports/1/verification/mesh_overlap` and `ports/1/power_wave_valid` in
`pec_feed.modes.h5`. The fundamental TEM mode has effective index 1. The
analytic impedance for the circular vacuum coax is 49.940 Ω. The P1/Q1
preview gave a minimum squared field overlap of 0.985416 against a
subdivided aperture, below the full verification threshold of 0.999.
It invalidated all 53 measurement bins and both source guards. Quadratic
fields on straight elements (`--order 2 --geometry-order 1`) reached
0.998442, still below threshold. With quadratic fields and geometry
(P2/Q2), the overlap reached 0.999788 and all 55 frequencies passed.
The largest effective-index error across these previews was below
6 × 10⁻¹³. Effective index alone cannot establish field overlap.

## Solve the pair

The default P1/Q1 runs use standard fast mode checks. Treat these runs
as **exploratory**. For higher-order calculations with the full feed
check, add `--order 2 --verify-feed` to both runs and use a fresh output
directory. Add `--gpu 0` to use the first CUDA device.

```console
python -m examples.dgtd.patch_2450.run pec
python -m examples.dgtd.patch_2450.run copper
python -m examples.dgtd.patch_2450.report runs/patch_2450/pec_p1_pass0.h5 runs/patch_2450/copper_p1_pass0.h5 --output runs/materials --plot
```

Each transient has a 30 ns cap. After the drive decays, three consecutive
intervals must have energy at most 10⁻⁴ of peak and maximum relative complex
spectral change at most 10⁻³. A `time_window` stop leaves time convergence
unconfirmed. Inspect the complete history in `dgtd/convergence`.

## Check time and spatial resolution independently

Delay early stopping beyond the original stop time for one repeat. Keep
the excitation and mesh unchanged. Increase `--cap-ns` when needed.

```console
python -m examples.dgtd.patch_2450.run copper --min-ns 15 --output runs/extended
python -m examples.dgtd.patch_2450.report runs/patch_2450/copper_p1_pass0.h5 runs/extended/copper_p1_pass0.h5 --output runs/time
```

Run a pilot followed by the full solution on the selected mesh. Repeat
these commands for the PEC case. Use `--passes 2` for another pass. The
report rejects unchanged meshes and rejected refinement proposals.

```console
python -m examples.dgtd.patch_2450.run copper --passes 1
python -m examples.dgtd.patch_2450.report runs/patch_2450/copper_p1_pass0.h5 runs/patch_2450/copper_p1_pass1.h5 --output runs/mesh
```

## P2/Q2 results with independent feed verification

![Reflection at 50 ohms and two normalized pattern cuts at three frequencies](figures/comparison.png)

These double-precision CUDA runs used Gmsh 4.15.2 and NVIDIA TITAN RTX
devices. Each solve met both stopping criteria for three consecutive
checks. All 53 feed samples passed the full power-wave checks. The
minimum squared field overlap on the independently refined aperture
was 0.999788. The maximum impedance error against the vacuum coax
solution was 0.0227%.

| Case | Tetrahedra | Stop (ns) | Relative energy | Relative DFT change | Time loop (s) | Wall time (s) | Host peak (MiB) | Sampled GPU maximum (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PEC | 35,057 | 13.411 | 1.10e−8 | 3.27e−4 | 1,453 | 1,489 | 469 | 494 |
| Copper | 35,095 | 11.662 | 4.06e−9 | 2.32e−4 | 1,221 | 1,256 | 472 | 580 |

The sampled 50 Ω reflection minima were −24.35 dB for PEC and −20.22 dB
for copper, both at 2.4794 GHz. The largest complex difference between
the two materials was 0.1448 at that frequency. The largest difference
in normalized field magnitude across the three pairs of cuts was 0.00861.
At 2.45 GHz the ratio of radiated to accepted power was 96.66% for PEC
and 71.73% for copper. The 3.34% deficit in the lossless model is a
numerical uncertainty to investigate before interpreting physical losses.

| Raw data | Reflection | Pattern cuts | Power |
|---|---|---|---|
| PEC | [Complex S₁₁](results/pec_s11.csv) | [Fields](results/pec_patterns.csv) | [Power and efficiency](results/pec_power.csv) |
| Copper | [Complex S₁₁](results/copper_s11.csv) | [Fields](results/copper_patterns.csv) | [Power and efficiency](results/copper_power.csv) |

Changing from the exploratory P1/Q1 base runs below to P2/Q2 shifted
both sampled minima up by two frequency intervals. Complex S₁₁ changed
by up to 0.417 for PEC and 0.301 for copper. Both field and geometry
order changed. Further spatial refinement is needed to assess accuracy.

```console
python -m examples.dgtd.patch_2450.run pec --order 2 --verify-feed --gpu 0
python -m examples.dgtd.patch_2450.run copper --order 2 --verify-feed --gpu 0
python -m examples.dgtd.patch_2450.report runs/patch_2450/pec_p2_pass0.h5 runs/patch_2450/copper_p2_pass0.h5 --output runs/materials-p2 --plot
```

## Exploratory P1/Q1 measurements

The following double-precision CUDA runs used NVIDIA TITAN RTX devices,
Gmsh 4.15.2 and four local time steps. Each time loop stopped after three
passing intervals. The 53 requested samples passed the fast power-wave
checks in each case. There were 55 native mode solves, including two
additional anchors for the sampled drive. The independent TEM impedance
check found a 2.32% error. On the lossless base mesh, radiated power at
2.45 GHz was only 84.9% of accepted power. **Spatial convergence remains
unproven.** Use the full feed checks and refine further before using
these models for quantitative efficiency predictions.

| Case | Tetrahedra | Stop (ns) | Relative energy | Relative DFT change | Time loop (s) | Wall time (s) | Host peak (MiB) | Sampled GPU maximum (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PEC | 35,057 | 13.998 | 2.54e−8 | 3.32e−4 | 172 | 190 | 338 | 284 |
| PEC, one pass | 35,463 | 13.413 | 1.37e−8 | 2.71e−4 | 211 | 299 | 383 | 288 |
| Copper | 35,095 | 11.082 | 3.06e−8 | 2.54e−4 | 109 | 129 | 347 | 322 |
| Copper, one pass | 35,403 | 11.083 | 2.77e−8 | 2.54e−4 | 127 | 192 | 360 | 320 |
| Copper, longer repeat | 35,095 | 16.914 | 5.19e−9 | 1.17e−5 | 358 | 373 | 345 | 322 |

The machines shared other workloads. Wall times include setup, any pilot
and output. The NTFF accumulators alone used 707,328 bytes in each run.
The copper fit used seven poles with maximum relative error 0.0858%
over the fit band.

The longer copper repeat changed complex S₁₁ by at most 4.43 × 10⁻⁵.
One accepted refinement pass changed it by up to 0.0115 for copper and
0.0890 for PEC. The maximum normalized pattern changes across both cuts
and all three pattern frequencies were 0.00204 and 0.00897, respectively.
All five runs placed the minimum at the same 2.4206 GHz sample. The
29.4 MHz spacing limits the resolution of this comparison.

## Read the results

Keep each HDF5 file with its same-name JSON metadata file. The report
writes `summary.json` and raw CSV files for each input. The optional
`--plot` flag uses Matplotlib to generate `comparison.png`.

* `*_s11.csv` contains the complex reflection at the numerical coax
  impedance and at 50 Ω. The 51 uniform bins cover 1.715 to 3.185 GHz.
  The two additional bins at 2.205 and 2.695 GHz provide exact modal
  power samples for the far field. The comparison uses only common valid
  uniform bins, reports excluded frequencies and computes the largest
  complex difference. The reflection minimum is a sampled estimate of
  resonance. Grid spacing is 29.4 MHz.
* `*_patterns.csv` contains complex Eθ and Eφ, gain, realized gain and
  the total electric-field magnitude normalized to the peak over both
  cuts at each frequency. The maximum absolute change compares the two
  normalized patterns at 2.205, 2.45 and 2.695 GHz. The cuts use φ of
  0° and 90° and θ from 0° to 180° in 5° steps.
* `*_power.csv` contains incident, accepted and radiated spectral power,
  validity flags and linear efficiencies. The single-mode cross-check
  uses the native reflection, verifying accepted divided by incident
  power against 1 − |S₁₁|². The NTFF transform uses the upwind flux from
  both sides of each fitted face and a rectangular DFT window.
* `volume_dft/volume1` in HDF5 contains all six complex field components
  at 2.45 GHz, indexed by frequency, x, y and z. Use the `valid` mask
  to exclude points inside conductors. The Cartesian grid has 25 × 25 × 17
  samples. The saved surface DFT is in `ntff/box/frequency/ff`.
* The summary distinguishes host peak RSS on Linux from NTFF accumulator
  storage. To capture device memory, run the following in a separate
  terminal during a CUDA solve. The report reads this optional file next
  to the HDF5 output and filters by process ID. Sampling can miss peaks.

```console
nvidia-smi --query-compute-apps=timestamp,pid,gpu_name,used_gpu_memory --format=csv,noheader,nounits -l 2 > runs/patch_2450/cuda-memory.csv
```

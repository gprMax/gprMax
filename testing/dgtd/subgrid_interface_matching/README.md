# Matching a DGTD subgrid to the Yee grid

## Triangular 2D subgrids

Run the following from the checkout to reproduce the TM and TE profiles
and check their response. The fit caches the pulse sensitivities under
`runs/dgtd_2d/fit`. Use a new `--cache` path after changing the solver.

```console
python -m testing.dgtd.subgrid_interface_matching.fit_matching2d --check
python -m testing.dgtd.subgrid_interface_matching.validate_matching2d
python -m testing.dgtd.subgrid_interface_matching.cavity2d
```

The fit uses a 12 × 16 cell P2 subgrid and two arrays of seven receivers.
The incident fields are line pulses, plus axial and 30° plane waves in
vacuum. Each shot is repeated with a uniform Yee grid, geometric masses
and perturbations of the three active columns per row and the trace
weight. The optimizer redistributes the entries in each column while
preserving its sum. It rewards lower mean and worst-case upstream
residuals, bounds the downstream error and screens the planar Yee
operator at the tangential band edge. The downstream limits on the
linearized **squared** error ratios are 0.92 for vacuum and 1.02 for the
dielectric. The guard leaves room for dispersion through the subgrid.

For validation, a separate 18 × 18 cell empty subgrid uses LTS-Verlet
and two arrays of five receivers. Each array error is the L2 norm of
the difference from an all-Yee run divided by the corresponding all-Yee
signal norm. The table gives the RMS across eight shots covering both
polarizations, axial and 45° plane waves in vacuum, and line pulses in
vacuum and conductive soil. The late residual uses the last quarter of
each record and the full-record signal norm.

| Profile | Upstream | Downstream | Late residual |
|---|---:|---:|---:|
| `none` | 3.019% | 11.189% | 0.014% |
| `compact` | 1.416% | 10.608% | 0.022% |
| `broadband` | 1.337% | 10.536% | 0.023% |

Each profile reduced the full upstream and downstream errors in all
eight shots. This depends on the pulse and geometry. For example, with
40 cells per wavelength and a TE line only eight cells from the subgrid,
the upstream residual at one near-field receiver went from 0.511% to
0.523% with broadband matching.

The cavity driver compares early and late positive field energy after
the source stops. Over 10,000 full-Courant steps in closed vacuum
cavities with 4 × 4 and 10 × 10 subgrids, the two matched profiles gave
late-to-early mean ratios of 0.989 to 1.002. This is a finite-duration
stability check. The staggered energy oscillates during the run.

The buried-cylinder example uses a separate fine P3 Q3 DGTD reference.
Run `python -m examples.dgtd.buried_cylinder.dgtd_cylinder_2d --compare` and
repeat with `--interface-matching none --output cylinder_unmatched`.
The three cells before the lower PML allow compact matching. The
background-subtracted relative echo errors fell from 1.58% to 1.04%
for TM and from 1.37% to 0.97% for TE.

## Tetrahedral 3D subgrids

The baseline is **unmatched Whitney coupling** (`interface_matching="none"`).
A separate uniform Yee run provides the incident field and the transmission
reference. All four other settings use the same vacuum subgrid, probes and
excitation as Whitney. `auto` selects `broadband` in both directions here.
The driver runs it separately and checks the complex spectra for agreement.

![Upstream residual and transmission phase at axial and diagonal incidence](figures/comparison.png)

The [comparison data](results/comparison.csv) contain seven frequency samples per
direction and profile. Each table entry is an RMS over those samples.

| Requested | Upstream residual, 0° | Upstream residual, 45° | Phase error, 0° | Phase error, 45° | Amplitude error, 0° | Amplitude error, 45° |
|---|---:|---:|---:|---:|---:|---:|
| `none` (Whitney) | 11.340% | 2.041% | 8.241° | 3.778° | 13.716% | 6.749% |
| `compact` | 3.552% | **0.730%** | 4.944° | 0.841° | 8.248% | 1.994% |
| `broadband` | **3.160%** | 0.974% | 3.774° | **0.079°** | 6.787% | 1.817% |
| `broadband-phase` | 3.261% | 0.979% | **0.235°** | 0.162° | **0.048%** | **1.412%** |
| `auto` → `broadband` | 3.160% | 0.974% | 3.774° | 0.079° | 6.787% | 1.817% |

At normal incidence, `broadband` reduced the upstream RMS residual by
11.10 dB relative to Whitney. The phase correction reduced the axial
transmission error further, at a small cost in upstream residual. At
45°, `compact` gave the lowest upstream residual. The finite box includes
returns from the opposite face, edges and corners. Its residual can
increase at individual frequencies, as it does for both broadband options
at 7.5 cells per wavelength at normal incidence.

## Reproduce the matching sweep

Run from the repository root. Omit `--gpu 0` for OpenMP. Choose an unused
output directory for the solver. Running the plotter without arguments
redraws the figure in `figures/` from `results/`. With `--runs`, the plotter
writes beside the run unless you specify `--output`.

```console
python -m testing.dgtd.subgrid_interface_matching.compare --gpu 0 --output runs/subgrid_interface_matching/comparison
python -m testing.dgtd.subgrid_interface_matching.plot --runs runs/subgrid_interface_matching/comparison --output runs/subgrid_interface_matching/comparison
```

A 6 GHz Ricker pulse illuminates an 8 × 10 × 10 cell subgrid in a 64³ host
with 5 mm cells, eight PML cells per side and 310 full Courant steps.
To isolate the matching profile, all five cases use uniform Verlet on
a fixed lattice of 4,800 straight-sided P2 Kuhn tetrahedra. The
double-precision CUDA sweep used 18 substeps per host step and mesh hash
`dc663bff68ec6cbe8674a8c68e4d41616d65587b7f79aa6199971b46586909c9`.
The run manifest records the requested and resolved settings and clocks.

For each direction, sample the complex Ez field on two upstream and two
downstream planes with 20 receivers per plane. For each upstream plane
calculate the squared norm of the difference from uniform Yee divided by
the squared norm of that reference. Take the square root of the mean
over the two planes. The gain column is 20 log10 of the Whitney residual
divided by the profile residual. On each downstream plane, project the
field onto the uniform Yee field and divide by its squared norm. Average
the two complex projections before taking phase and modulus. Amplitude
error measures departure of the modulus from one. This overlap does not
measure total transmitted power.

For target scattering see the [PEC sphere comparison](../subgrid_pec_sphere/README.md).

## Projection and incident-side probe checks

These controls share the 2.5 mm Yee host and 2–5 GHz band of the
[sphere benchmark](../subgrid_pec_sphere/README.md). Their fixed P2/Q1 meshes
use a 4 mm boundary size cap with refinement disabled. The projection check
uses the outer faces of the PEC sphere model. The reflection check fills
the sphere with vacuum and compares the empty box with uniform Yee.

### Tangential field projection

A manufactured unit plane wave supplies analytic averages along the Yee
edges. Independent quadrature on the six faces compares the Whitney
projection with the exact tangential field. The [56 measurements](results/projection.csv)
span four azimuths, two polarizations and seven frequencies. The relative
L² error ranges from 0.046% to 1.751%. The check uses geometry only. With
either broadband profile it also includes the transverse trace correction.

```console
python -m testing.dgtd.subgrid_interface_matching.diagnostics projection --interface-matching none --output runs/projection
```

### Local time stepping in an empty box

The [probe data](results/reflection.csv) compare three step schedules at
half Courant on the same 1,477 straight-sided P2 tetrahedra (mesh hash
prefix `cfb7701860bc`). All three CUDA runs used double precision and the
Whitney trace. These records predate the named matching options, so
`interface_matching_requested` is blank. The equivalent setting today is
`interface_matching="none"`.

A probe three Yee cells from the box measures the difference between the
coupled and uniform Yee electric field spectra, divided by the uniform
Yee spectrum. The table gives the maximum residual amplitude over the
seven frequencies. The signal includes scattering from edges and corners.

| Subgrid method | Elements at `h` / `2h` / `4h` / `8h` | Axial | 45° |
| --- | ---: | ---: | ---: |
| Verlet | 1,477 / 0 / 0 / 0 | 0.306% | 0.191% |
| LTS-Verlet, two levels | 375 / 1,102 / 0 / 0 | 0.325% | 0.212% |
| LTS-Verlet, four levels allowed | 375 / 1,094 / 8 / 0 | 0.285% | 0.187% |

```console
python -m testing.dgtd.subgrid_interface_matching.diagnostics reflection --gpu 0 --integrator verlet --output runs/reflection
python -m testing.dgtd.subgrid_interface_matching.diagnostics reflection --gpu 0 --integrator lts-verlet --lts-levels 2 --output runs/reflection_lts
python -m testing.dgtd.subgrid_interface_matching.diagnostics reflection --gpu 0 --integrator lts-verlet --lts-levels 4 --output runs/reflection_lts4
```

Each command writes a separate `reflection.csv`. The diagnostic defaults
to half Courant and Whitney coupling. To compare matching profiles instead,
use `--host-courant 1 --probe-offset 5` for every profile, including
`none`. Select each profile with `--interface-matching` and a fresh output
directory. The five-cell offset keeps the probe outside the matched rows.

## Homogeneous conductive background

[lossy.py](lossy.py) sends a 3 GHz Ricker pulse through a 12 mm cube
filled with the same material as the host (εᵣ = 4, μᵣ = 1). The 64³ host
uses 3 mm Yee cells at the full Courant step of 5.7775 ps. The subgrid
uses P2 LTS-Verlet and geometric Whitney coupling. The measured mesh had
448 tetrahedra. The dipole and receiver are 81 mm apart along x.

For each material, the reference is an all-Yee solution. The table gives
the relative L² difference of the transmitted Ez over the first 210
samples. The last column omits conductivity only on shared electric edges
and adjacent magnetic samples, keeping both bulk materials and the mesh
fixed. This diagnostic control is internal to the script. OpenMP and CUDA
double precision agreed to the figures shown.

| Electric conductivity (S/m) | Magnetic conductivity (Ω/m) | With interface loss | Interface loss omitted |
| ---: | ---: | ---: | ---: |
| 0 | 0 | 1.024% | — |
| 0.05 | 0 | 1.011% | 1.237% |
| 0.20 | 0 | 0.964% | 2.774% |
| 0 | 1000 | 0.973% | 1.364% |
| 0.05 | 1000 | 0.960% | 1.846% |

These differences include the effects of the finite box and the DG
discretisation. The test measures a single transmitted waveform. It does
not isolate the interface reflection coefficient or establish long-time
stability. Run from the repository root to print the error ratios.

```console
python -m testing.dgtd.subgrid_interface_matching.lossy
python -m testing.dgtd.subgrid_interface_matching.lossy --gpu 0
```

## Homogeneous dispersive background

[dispersive.py](dispersive.py) compares an empty, 12 mm P2 LTS-Verlet
subgrid to an all-Yee run with the same dispersive material. The host
uses the full 3-D Courant step, 5.7775 ps at 3 mm. The pulse runs use
`interface_matching="auto"`, which selects geometric Whitney coupling.
The edge polarization advances once per fine electric step. All six
faces see the same material on both sides. The spatial fits for conductive
media do not apply to media with poles.

The [pulse data](results/dispersive_pulse.csv) give relative L² errors
over the complete Ez traces, with no time shift or amplitude rescaling.
A z-directed 1.5 GHz Ricker dipole sits 48 mm upstream of the centre.
The probes sit 21 mm either side of the centre along x. The run length
is 512 host steps at 3 mm, 1024 at 1.5 mm and 1536 at 1 mm. The physical
geometry and PML thickness stay fixed. Native Gmsh meshes have 358,
1521 and 3501 tetrahedra respectively. For each control (`omit`), the
diagnostic removes only the polarization from the shared electric solve,
keeping the Ohmic loss, both bulk laws, mesh and time steps fixed. This
intentionally inconsistent control is available only in the diagnostic.

| Material | 3 mm transmission error | 3 mm control | 1.5 mm transmission error | 1.5 mm control |
| --- | ---: | ---: | ---: | ---: |
| Peplinski soil, 10% water | 0.2609% | 2.0284% | 0.0921% | 0.9256% |
| Debye, one pole | 0.1218% | 1.1665% | 0.0628% | 0.5479% |
| Debye, two poles | 0.1334% | 1.1915% | 0.0661% | 0.5600% |
| Lorentz | 0.1040% | 0.7516% | 0.0560% | 0.3553% |
| Drude, 0.75 GHz | 0.1438% | 0.0920% | 0.0736% | 0.0449% |
| Drude, 1.5 GHz | 0.1486% | 0.3472% | 0.0771% | 0.1576% |

The soil row uses the properties of one homogeneous bin from
`PeplinskiSoil("soil", 0.5, 0.15, 1.6, 2.66, (0.09, 0.11))` with
`calculate_properties(1, grid)`. The frozen parameters are ε∞ ≈ 5.774,
σ = 0.03244 S/m, Δε ≈ 2.037 and τ ≈ 8.099 ps. This exercises a short
relaxation time on the full host step. A spatially varying mixture on a
coupling face remains unsupported.

The other five media have ε∞ = 4 and σ = 0.01 S/m. The Debye poles use
(Δε, τ) of (2, 80 ps) or (1.2, 30 ps) and (0.8, 200 ps). The Lorentz
pole has Δε = 0.6, resonance 2.5 GHz and damping 4 × 10⁹ s⁻¹. The Drude
poles have the plasma frequencies shown and collision rate 5 × 10⁹ s⁻¹.
All cases have μᵣ = 1 and zero magnetic conductivity. These are numerical
comparisons of the two discretisations. The finite box, near field and
DG volume also contribute to the errors. The upstream residual includes
all six faces and cannot isolate a planar reflection coefficient.

For the 0.75 GHz Drude case the control has smaller transmission error
at all three resolutions, including 0.0265% versus 0.0448% at 1 mm. At
3 mm let `a = dgtd - yee` and `b = omit - dgtd` be downstream trace
differences. Their normalised dot product is −0.770 and ‖b‖/‖a‖ = 0.728.
The change partially cancels the residual. At 1.5 GHz plasma frequency
the dot product is −0.769 and the ratio is 3.016, so the change more
than offsets the original residual. This comparison does not identify
the source of the residual. All cases retain the physical polarization
regardless of the matching setting.

The table uses double-precision CUDA. At 3 mm the largest relative L²
difference between OpenMP and CUDA over both probes, all six materials
and all three runs per material was below 8 × 10⁻¹⁵. The
[regression tests](../../../tests/dgtd/test_dispersive_interface.py)
also check the default single-precision host with double-precision DGTD,
the midpoint work balance and the independence of shared fields from
the host's provisional polarization histories.

The [cavity data](results/dispersive_cavity.csv) cover 12 double-precision
CUDA runs of 50,000 full host steps at 3 mm. The 16³ PEC cavity contains
a four-cell-wide subgrid of 48 P2 tetrahedra with geometric Whitney
coupling. Each material runs with its listed conductivity and again
with σ = 0. The source stops at 3.2 periods. Every 50 steps and at
release and completion, the diagnostic samples the electric and magnetic
field norm weighted by the high-frequency material masses, counting
each volume once. The largest ratio of peak squared norm in the final
tenth of the source-free interval to that in the first tenth was
3.20 × 10⁻⁸. This check excludes stored polarization energy. Observed
decay in these cavities does not establish stability for arbitrary
materials, meshes or run lengths.

Run from the repository root with fresh output directories. The cavity
driver also saves sampled field norms. Use `--law soil` to run only the
homogeneous soil example.

```console
python -m testing.dgtd.subgrid_interface_matching.dispersive --omit --output runs/disp_cpu
python -m testing.dgtd.subgrid_interface_matching.dispersive --gpu 0 --omit --output runs/disp_cuda
python -m testing.dgtd.subgrid_interface_matching.dispersive --gpu 0 --omit --refinement 2 --output runs/disp_fine
python -m testing.dgtd.subgrid_interface_matching.dispersive --gpu 0 --omit --refinement 3 --law drude --output runs/disp_drude
python -m testing.dgtd.subgrid_interface_matching.dispersive --gpu 0 --cavity --output runs/disp_cavity
```

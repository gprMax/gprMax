# Matching a DGTD subgrid to the Yee grid

The baseline is **unmatched Whitney coupling** (`interface_matching="none"`).
A separate uniform Yee run provides the incident field and the transmission
reference. All four other settings use the same vacuum insert, probes and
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

A 6 GHz Ricker pulse illuminates an 8 × 10 × 10 cell insert in a 64³ host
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

# Matching a DGTD subgrid to the Yee grid

The baseline is **unmatched Whitney coupling** (`interface_matching="none"`).
A separate uniform Yee run provides the incident field and the transmission
reference. All four other settings use the same vacuum insert, probes and
excitation as Whitney. `auto` selects `broadband` in both directions here.
The driver runs it separately and checks the complex spectra for agreement.

![Upstream residual and transmission phase at axial and diagonal incidence](comparison.png)

The [comparison data](comparison.csv) contain seven frequency samples per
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
redraws the checked-in data.

```console
python -m testing.dgtd.subgrid_interface_matching.compare --gpu 0 --output runs/subgrid_interface_matching/comparison
python -m testing.dgtd.subgrid_interface_matching.plot --runs runs/subgrid_interface_matching/comparison --output runs/subgrid_interface_matching/comparison
```

A 6 GHz Ricker pulse illuminates an 8 × 10 × 10 cell insert in a 64³ host
with 5 mm cells, eight PML cells per side and 310 full Courant steps.
The driver supplies a fixed mesh of 4,800 P2 Kuhn tetrahedra in place of
the mesh generator. All other updates use the production solver. The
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

The separate diagnostics command defaults to `--interface-matching none` for a geometric
Whitney reference. Compare `none`, `compact`, `broadband` and
`broadband-phase` at `--host-courant 1` using separate output directories.
Use `--probe-offset 5` for every run so the receiver stays outside the
matched rows and at the same location. The reflection CSV records both
the requested and resolved settings. The finite-box residual includes
interference between faces and cannot isolate one interface.

The manufactured projection check uses the full host step and includes
the transverse trace correction for both broadband options.

These checks share the Yee host and 2–5 GHz band of the
[sphere benchmark](../subgrid_pec_sphere/README.md). They use a fixed P2 mesh
in an empty box with a 4 mm boundary size cap. Run them from the repository root.

```console
python -m testing.dgtd.subgrid_interface_matching.diagnostics projection
python -m testing.dgtd.subgrid_interface_matching.diagnostics reflection --gpu 0 --host-courant 1 --probe-offset 5 --interface-matching none --output runs/probe_none
python -m testing.dgtd.subgrid_interface_matching.diagnostics reflection --gpu 0 --host-courant 1 --probe-offset 5 --interface-matching compact --output runs/probe_compact
python -m testing.dgtd.subgrid_interface_matching.diagnostics reflection --gpu 0 --host-courant 1 --probe-offset 5 --interface-matching broadband --output runs/probe_broadband
python -m testing.dgtd.subgrid_interface_matching.diagnostics reflection --gpu 0 --host-courant 1 --probe-offset 5 --interface-matching broadband-phase --output runs/probe_phase
python -m testing.dgtd.subgrid_interface_matching.diagnostics reflection --gpu 0 --integrator lts-verlet --lts-levels 2 --output runs/reflection_lts
python -m testing.dgtd.subgrid_interface_matching.diagnostics reflection --gpu 0 --integrator lts-verlet --output runs/reflection_lts4
```

Results go to `runs/subgrid_interface_matching/diagnostics` by default.
Use `--output DIRECTORY` to change it. Omit `--gpu 0` for OpenMP.
The reflection run defaults to `--integrator verlet`. Repeat it with
`--integrator lts-verlet` in a separate output directory for a local
stepping comparison. The default host Courant factor for reflection is 0.5.
The manufactured projection check is independent of time stepping.

## Full-step comparison five cells from the box

The archived full-step measurements below include a perimeter-only
control from before the edge fit. All three columns use the same seven frequencies, P2
mesh and probe locations. The following values are the RMS of
`relative_amplitude` across frequency, expressed as a percentage.

| Azimuth | Compact | Perimeter-only research control | Broadband |
|---|---:|---:|---:|
| 0° | 0.1692% | 0.1835% | 0.1814% |
| 45° | 0.1171% | 0.0706% | 0.0821% |

These measurements span roughly 24–60 host cells per wavelength, well
above the 6–10 cells per wavelength used to design the four-row profile.

## Tangential field projection

The manufactured field is a unit plane wave. Its analytic averages along
the Yee edges are passed through the same Whitney map as
in a simulation. Independent quadrature on the six box faces compares
the projected field with the exact tangential field in the relative
L² norm. The [56 measurements](projection.csv) range from 0.046% to
1.751% over four azimuths, two polarizations and seven frequencies.

## Scattering by an empty box

Replace the sphere with vacuum and run both the coupled box and a
uniform Yee reference at half Courant. At one incident-side probe, the
complex residual is the difference between the two electric field
spectra divided by the Yee spectrum. All three double-precision CUDA runs used
the same 1,477 P2 tetrahedra (SHA-256 prefix `cfb7701860bc`). The table
gives the maximum residual amplitude across the seven frequencies.

| Subgrid method | Elements at `h` / `2h` / `4h` / `8h` | Axial | 45° |
| --- | ---: | ---: | ---: |
| [Verlet](reflection.csv) | 1,477 / 0 / 0 / 0 | 0.306% | 0.191% |
| [LTS-Verlet, two levels](reflection_lts.csv) | 375 / 1,102 / 0 / 0 | 0.325% | 0.212% |
| [LTS-Verlet, four levels allowed](reflection_lts4.csv) | 375 / 1,094 / 8 / 0 | 0.285% | 0.187% |

This includes scattering by the box edges and corners. A single probe
cannot isolate the reflection coefficient of an infinite planar interface.

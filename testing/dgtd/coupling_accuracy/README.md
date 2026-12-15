# DGTD subgrid accuracy

These checks use the P2 mesh and the 2–5 GHz frequency band of the
[sphere benchmark](../subgrid_pec_sphere/README.md). Run them from the repository root.

```console
python -m testing.dgtd.coupling_accuracy.diagnostics projection
python -m testing.dgtd.coupling_accuracy.diagnostics reflection --gpu 0
python -m testing.dgtd.coupling_accuracy.diagnostics reflection --gpu 0 --integrator lts-verlet --lts-levels 2 --output runs/reflection_lts
python -m testing.dgtd.coupling_accuracy.diagnostics reflection --gpu 0 --integrator lts-verlet --output runs/reflection_lts4
```

Results go to `runs/subgrid_pec_sphere/research/diagnostics` by default.
Use `--output DIRECTORY` to change it. Omit `--gpu 0` for OpenMP.
The reflection run defaults to `--integrator verlet`. Repeat it with
`--integrator lts-verlet` in a separate output directory for a local
stepping comparison. Both sides use a host Courant factor of 0.5.
The manufactured projection check is independent of time stepping.

## Tangential field projection

The manufactured field is a unit plane wave. Its analytic averages along
the Yee edges are passed through the same mass-corrected Whitney map as
in a simulation. Independent quadrature on the six box faces compares
the projected field with the exact tangential field in the relative
L² norm. The [56 measurements](projection.csv) range from 0.177% to
1.747% over four azimuths, two polarizations and seven frequencies.

## Scattering by an empty box

Replace the sphere with vacuum and run both the coupled box and a
uniform Yee reference at half Courant. At one incident-side probe, the
complex residual is the difference between the two electric field
spectra divided by the Yee spectrum. All three double-precision CUDA runs used
the same 1,448 P2 tetrahedra (SHA-256 prefix `5ffa05b2f67f`). The table
gives the maximum residual amplitude across the seven frequencies.

| Subgrid method | Elements at `h` / `2h` / `4h` / `8h` | Axial | 45° |
| --- | ---: | ---: | ---: |
| [Verlet](reflection.csv) | 1,448 / 0 / 0 / 0 | 0.457% | 0.149% |
| [LTS-Verlet, two levels](reflection_lts.csv) | 360 / 1,088 / 0 / 0 | 0.380% | 0.182% |
| [LTS-Verlet, four levels allowed](reflection_lts4.csv) | 360 / 1,078 / 10 / 0 | 0.401% | 0.150% |

This includes scattering by the box edges and corners. A single probe
cannot isolate the reflection coefficient of an infinite planar interface.

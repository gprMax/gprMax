# Magnetic collar accuracy

These checks use the P2 mesh and the 2–5 GHz frequency band of the
[sphere benchmark](../subgrid_pec_sphere/README.md). Run them from the repository root.

```console
python -m testing.dgtd.coupling_accuracy.diagnostics projection
python -m testing.dgtd.coupling_accuracy.diagnostics reflection --gpu 0
```

Results go to `runs/subgrid_pec_sphere/research/diagnostics` by default.
Use `--output DIRECTORY` to change it. Omit `--gpu 0` for OpenMP.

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
spectra divided by the Yee spectrum. Its [peak amplitude](reflection.csv)
is 0.457% at axial incidence and 0.149% at 45° on CUDA in double precision.
This includes scattering by the box edges and corners. A single probe
cannot isolate the reflection coefficient of an infinite planar interface.

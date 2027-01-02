# Mixed-order triangles in a cavity and a uniform channel

The two experiments in [run.py](run.py) separate spatial convergence from time
integration error. They use the standalone planar solver's OpenMP operator and stepper with
unit permittivity and permeability. Explicit order maps isolate the effects of the degree
change from pilot selection and remeshing.

Run from the repository root with the compiled DGTD extensions. Choose an output directory
without existing CSV files. Pass `--quick` for just the coarsest meshes.

```sh
python -m testing.dgtd.hp_refinement.planar.run --case cavity --output scratch/planar
python -m testing.dgtd.hp_refinement.planar.run --case interface --threads 2 --output scratch/planar
```

## Graded unit square

The square PEC cavity supports TM11 and TE11 modes of period √2. Split each of n × n rectangles
into two triangles. Use uniformly spaced s and y and let x = 0.2s + 0.8s². The mixed case
places P2 on the narrow elements in the left half of the columns and P3 on the wider elements
to the right. The two uniform cases use the same triangles.

The table shows relative L² field errors at a quarter period using RK4 and degree-12 quadrature
against the analytic fields. The [72 runs](results/cavity.csv) also include local time stepping with
AB3 and a repeated run at half the fine step, holding the tier assignment fixed. The relative
frequency shift comes from the projected phase at one period divided by 2π.

| Mode | n | Uniform P2 | Mixed P2/P3 | Uniform P3 |
|---|---:|---:|---:|---:|
| TM11 | 4 | 1.085e-2 | 2.369e-3 | 1.133e-3 |
| TM11 | 8 | 1.225e-3 | 2.716e-4 | 7.562e-5 |
| TM11 | 12 | 3.490e-4 | 7.796e-5 | 1.531e-5 |
| TE11 | 4 | 1.282e-2 | 2.628e-3 | 1.235e-3 |
| TE11 | 8 | 1.330e-3 | 2.818e-4 | 8.194e-5 |
| TE11 | 12 | 3.694e-4 | 7.951e-5 | 1.642e-5 |

At n = 12 the mixed case required 6,912 active field values and 1,760 RK4 steps per period.
Uniform P2 took 5,184 values and the same steps. Uniform P3 took 8,640 values and 2,932 steps.
The mixed case reduced the field error by a factor of 4.48–4.65 relative to uniform P2. Uniform
P3 still gave the smallest errors.

With the same n, the mixed runs retained over 99.9998% of their initial energy and the absolute
relative frequency shift was below 6.4e-9. Halving the step changed the relative L² errors by
at most 2.5e-10 in RK4 and 1.1e-7 in AB3 across the entire sweep. AB3 used a maximum stride of
two except on the coarsest mixed mesh, where all cells shared a clock.

## A degree step in a homogeneous channel

The channel spans −2 ≤ x ≤ 2 and 0 ≤ y ≤ 0.25 with PEC walls. A Gaussian sum of forward channel
modes begins at x = −1. Each term has transverse wavenumber 4π with the electric and magnetic
components chosen for propagation towards positive x. The spectrum is centered on 30° incidence
to the normal of the degree step at x = 0. The central wavelength is 0.25. The grid uses square
spacing 1/n before splitting the cells into triangles.

Each [mixed RK4 run](results/interface.csv) has a uniform reference with the same incident-side order,
initial upstream data, mesh and time step. At t = 2.2 the packet center has passed the degree
step and cannot yet have reached the far end and returned. The residual is the
energy of the difference field on x < 0 divided by the reference initial energy, expressed in
dB. It includes upstream numerical error as well as reflected energy. The measurement uses a
finite-band pulse and can depend on propagation loss.

| Squares per wavelength | TM P2 to P3 | TM P3 to P2 | TE P2 to P3 | TE P3 to P2 |
|---:|---:|---:|---:|---:|
| 3 | −64.85 | −61.10 | −57.88 | −55.18 |
| 4 | −77.41 | −76.47 | −71.70 | −70.88 |
| 6 | −95.28 | −95.12 | −89.87 | −89.66 |

At three squares per wavelength the mixed runs retained 82.0–83.4% of the initial energy.
Dissipation in the uniform P2 reference was substantial, with about 70% retained. At six
squares per wavelength the mixed runs retained 99.20–99.26%, and halving the step changed every
upstream residual in the sweep by less than 0.000001 dB.

For this packet the six-square grid was the first tested spacing to keep the energy loss below
1% in both directions and both polarizations. Use both the residual and retained energy to
evaluate a local order transition. A small residual by itself can conceal excessive
attenuation.

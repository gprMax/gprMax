# Mixed-order Yee subgrid around a PEC sphere

The lowest band RMS radar cross section (RCS) error in this sweep was **0.789%**
with a P2 pilot and `refine_fraction=0.80`. Uniform P2 gave 0.864% on the same
mesh. A cheaper choice for this example was `pilot=False, refine_fraction=0.50`.
It gave 0.931% error with 19.0% fewer active field degrees of freedom (DOFs)
and skipped the preliminary field solve.

| Case | Tetrahedra | P1 cells | P2 cells | Active DG field DOFs | Band RMS error |
|---|---:|---:|---:|---:|---:|
| `uniform` | 1,242 | 0 | 1,242 | 74,520 | 0.864% |
| `linear` | 1,242 | 788 | 454 | 46,152 | 1.326% |
| `shell` | 1,242 | 403 | 839 | 60,012 | 1.307% |
| `geometry` | 1,242 | 630 | 612 | 51,840 | 1.013% |
| `geometry_50` | 1,242 | 394 | 848 | 60,336 | 0.931% |
| `pilot` | 1,242 | 630 | 612 | 51,840 | 1.064% |
| `pilot_50` | 1,242 | 394 | 848 | 60,336 | 0.960% |
| `pilot_80` | 1,242 | 157 | 1,085 | 68,868 | 0.789% |
| `remesh_p2` | 1,401 | 0 | 1,401 | 84,060 | 0.874% |
| `remesh` | 1,401 | 465 | 936 | 67,320 | 0.823% |

All runs used the [coupled sphere benchmark](../../subgrid_pec_sphere/README.md)
with its 16 mm radius conductor, 40 mm DG cube, 2.5 mm Yee grid, 3.5 GHz
Ricker plane wave, broadband matching and LTS-Verlet. The 334 host samples
span the same 1.6 ns window. At each of seven frequencies from 2 to 5 GHz,
the error is the relative L2 difference in linear RCS against Mie theory over
61 directions in each of two principal planes. The table reports the RMS
over those seven errors. This measurement includes the host and interface.

## Where the field degree changed

The first eight cases share one coarse Q2 mesh. The 454 tetrahedra touching
the Yee interface retain P2. The `linear` case uses P1 everywhere else.
The `shell` case assigns P1 only to unprotected cells whose centers lie
within 4 mm of the sphere surface. This distance rule gave higher error
than ranking cells by optical size at a comparable DOF count.

The `geometry` cases rank by optical size. The `pilot` cases also use the
measured field residual and smoothness. Both families promote up to 20% of
unpinned cells by default. The suffixes `_50` and `_80` request 50% and 80%.

The two `remesh` cases share a second Q2 mesh. Both use a P2 pilot with
`smoothness_threshold=0.01` to mark rougher regions for smaller tetrahedra.
The default threshold of 0.1 marked no cells in a separate trial.
With the finer mesh, lowering the minimum degree from P2 to P1 and setting
`refine_fraction=0.50` reduced active DOFs by 19.9% and error from 0.874%
to 0.823%. Relative to uniform P2 on the original mesh, the combined
change saved 9.7% of active DOFs.

Each P1 tetrahedron contributes 24 active field DOFs and each P2 tetrahedron
contributes 60. The coupled solver retains the full P2 arrays and projects
the driven rates into the local polynomial spaces. These counts describe
the approximation space. Storage, projection cost, local steps and pilot
time all affect performance. The [frequency errors and clocks](results/sphere.csv)
include single-run timings on a shared NVIDIA TITAN RTX. The two remeshed
cases were measured separately. Repeating `remesh` gave the same angular
errors while solve time varied from 3.32 to 12.92 seconds.

## Reproduce

Run from the repository root with a fresh output directory. Omit `--gpu 0`
for OpenMP. The recorded results used double precision and Gmsh 4.15.2.

```console
python -m testing.dgtd.hp_refinement.sphere.run --gpu 0 --output runs/hp_refinement/sphere
```

The [runner](run.py) checks the host clock, mesh hashes, protected
orders and scattering samples. It writes per-case HDF5 files, logs,
`sphere.json` and `sphere.csv`. The CSV stores relative errors as fractions.

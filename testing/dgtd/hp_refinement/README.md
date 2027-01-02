# DGTD field order studies

These historical benchmarks use the private [study controls](controls.py)
to isolate polynomial degree placement. For production, use the nested
[mesh refinement option](../../../docs/source/DGTD_refinement.rst#joint-mesh-and-field-order-refinement).

The mesh size *h* controls which features the mesh can represent. The polynomial
degree *p* controls how the fields vary within each cell. These studies compare
fixed order maps and maps chosen by a short pilot. The production solve starts
from the prescribed initial fields and keeps its orders fixed throughout the shot.

The [joint refinement experiments](joint/README.md) compare larger high-order cells in air and soil at the mesh-only clock.

## First comparison

Run this command from the repository root with the DGTD extensions compiled.
It advances a known cavity mode on 48 tetrahedra using one OpenMP thread.

```console
python -m testing.dgtd.hp_refinement.volume.run --sizes 2 --policies P2 small large P3 --output runs/hp/cavity.csv
```

In `runs/hp/cavity.csv`, compare the rows with `substeps=1`. Both mixed
placements use 3,840 field degrees of freedom. The `small` policy raises the
degree from P2 to P3 on the smallest third of the cells. The `large` policy
raises it on the largest third. The recorded relative field error fell from
5.09% to 3.22% when the higher degree went to the larger cells. The
`substeps=2` rows repeat the calculation with half the time step.

## Choose a study

Each folder contains the report, drivers and a `results/` directory with the
measurements cited in the report. Use a fresh output directory for new runs.

| Study | What to compare |
|---|---|
| [Planar cavities and interfaces](planar/README.md) | TM and TE convergence and reflection at a degree change |
| [Tetrahedral cavity](volume/README.md) | P2 and P3 placement at fixed field storage |
| [Higher orders](high_order/README.md) | P5 and P6 placement, accuracy and compact CUDA storage |
| [Buried pipe](ground/README.md) | Gated echoes in homogeneous and seeded soil |
| [Inset antenna](antenna/README.md) | Complex reflection with and without board protection |
| [PEC sphere](sphere/README.md) | Coupled Yee and DGTD scattering against a Mie reference |
| [Order selection](selection/README.md) | Error reduction under a predicted work budget |
| [Cost and observation goals](optimization/README.md) | RK4 calibration, neighbour costs, pilot reuse and receiver or port weighting |
| [Local time stepping](lts/README.md) | LTS-AB3 calibration, tier limits and source protection |

Start with a uniform reference and a p-only run on the same mesh. Add mesh
refinement for short features or a large unresolved field fraction. Keep
geometry order, excitation and time window fixed. Compare receiver, port or
scattering errors, including phase where applicable. The [internal degree policy](../../../gprMax/dgtd/user_objects.py) defines the study controls.
The RK4 and LTS-AB3 studies provide separate TITAN RTX profiles. Recalibrate
on your device before using their cost predictions for a deployment decision.

## Implementation and verification

| Batch | Capability | Checks |
|---|---|---|
| HP1 | Shared traces and physical mass restriction on affine and curved cells | [All P1–P4 face pairings, orientations and energy tests](../../../tests/dgtd/test_hp_core.py) |
| HP2 | Compact triangular TM and TE operators, auxiliary states and monitors | [Planar regression tests](../../../tests/dgtd/test_hp_planar.py) and [cavity and interface sweeps](planar/README.md) |
| HP3 | P2 pilot with a mass-weighted polynomial tail and tangential field jumps | [Transfer and pilot tests](../../../tests/dgtd/test_hp_selection.py) |
| HP4 | Local degree maps, h marks, DOF and work limits, wavelength and region controls | [Study controls](controls.py) and [buried-pipe comparisons](ground/README.md) |
| HP5 | Tetrahedral mixed-order evolution with physical mass projection and local stability estimates | [Volume tests](../../../tests/dgtd/test_hp_volume.py) and [36 cavity solves](volume/results/volume.csv) |
| HP6 | Degree-specific CUDA Maxwell kernels, compact fields and histories, projected updates and mixed precision | [Oriented P1–P6 face transfers](../../../tests/dgtd/test_hp_maxwell.py), [local clocks](../../../tests/dgtd/test_hp_compact_lts.py) and [loads](../../../tests/dgtd/test_hp_compact_loads.py) checked against OpenMP |
| HP7 | Yee coupling, aperture protection, LTS-Verlet and LTS-AB3 | [Coupled power, reversal and scan tests](../../../tests/dgtd/test_hp_coupled.py) and [modal cut tests](../../../tests/dgtd/test_hp_ports.py) |
| HP8 | Application comparisons with fixed windows and numerical or analytical references | [Antenna S11](antenna/README.md), [PEC sphere versus Mie](sphere/README.md) and [homogeneous and seeded soil](ground/README.md) |

Run the focused tests from the repository root with compiled DGTD extensions. CAD cases need Gmsh and the STEP example uses the STEP extra. The second command needs CUDA.

```console
python -m pytest tests/dgtd/test_joint_mesh.py tests/dgtd/test_hp_*.py -m "not gpu"
python -m pytest tests/dgtd/test_joint_mesh.py tests/dgtd/test_hp_*.py -m gpu
```

Standalone planar solves pack the field vector at local degrees.
Eligible affine tetrahedral runs also support compact storage on OpenMP,
CUDA and Metal. Check the `storage` attribute in the region's `hp` group
to see which layout ran. The [refinement report](../../../docs/source/DGTD_refinement.rst#read-the-refinement-report)
explains how to compare measured cost and estimated work. Repeat timings
on dedicated hardware and compare runs satisfying the same error limit.

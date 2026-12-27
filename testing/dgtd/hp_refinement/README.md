# Static hp refinement in DGTD

Use a short pilot to choose where to reduce mesh size (h) or change field order (p). The production solve starts from zero on the selected conforming mesh. Orders stay fixed throughout a shot. The solver keeps its previous uniform behavior unless you enable a refinement policy.

```python
import gprMax as g

region.add(g.DGTDSolver(
    field_order=3,
    hp_refinement=g.DGTDHPRefinement(min_order=2, refine_fraction=0.35),
    mesh_refinement=g.DGTDMeshRefinement(max_work_ratio=1.5),
))
```

Start with a uniform reference and a p-only run on the same mesh. Add mesh refinement for short features or a large unresolved field fraction. Keep geometry order, excitation and time window fixed. Measure receiver, port or scattering errors, including phase where applicable. A lower active DOF count alone gives no guarantee of a faster or more accurate solution.

## Work-constrained automatic selection

Use `g.DGTDHPRefinement(selector="cost", min_order=2, refine_fraction=1/3)` to allocate the estimated work of the existing hp policy by predicted squared error reduction. For an explicit fraction of uniform maximum-degree work, set `max_work_ratio` on that same object. The [selector study](selection.md) compares these choices against legacy hp and uniform P5 and P6, including measured field errors and timings.

The [optimization study](optimized.md) tests GPU calibration, mixed-face costs, pilot reuse and receiver or port weighting. It includes paired timings, errors and [configuration examples](../../../docs/source/dgtd_hp.inc). Existing runs keep their previous settings.

The [LTS-AB3 study](calibrated-lts.md) measures history and trace costs, tests automatic time-tier limits and compares CUDA hp with uniform P5 and P6.

## Higher orders and CUDA

Standalone CPU and CUDA domains accept **P5 and P6** in 2D and 3D. On a smooth graded cavity, assigning P6 to the largest third of the tetrahedra and P5 elsewhere reduced error by 6.26–7.64 times compared with the reverse placement at equal DOFs. Uniform P6 was more accurate. See the [accuracy, runtime and storage measurements](high-order.md) for the placement study, planar comparisons and CUDA controls.

![Field errors and measured CUDA times on a graded PEC cube](high-order.png)

## Implementation and verification

| Batch | Capability | Checks |
|---|---|---|
| HP1 | Shared traces and physical mass restriction on affine and curved cells | [All P1–P4 face pairings, orientations and energy tests](../../../tests/dgtd/test_hp_core.py) |
| HP2 | Compact triangular TM and TE operators, auxiliary states and monitors | [Planar regression tests](../../../tests/dgtd/test_hp_planar.py) and [cavity and interface sweeps](planar.md) |
| HP3 | P2 pilot with a mass-weighted polynomial tail and tangential field jumps | [Transfer and pilot tests](../../../tests/dgtd/test_hp_selection.py) |
| HP4 | Local degree maps, h marks, DOF and work limits, wavelength and region controls | [Policy controls](../../../docs/source/dgtd_hp.inc) and [buried-pipe comparisons](ground.md) |
| HP5 | Tetrahedral mixed-order evolution with physical mass projection and local stability estimates | [Volume tests](../../../tests/dgtd/test_hp_volume.py) and [36 cavity solves](volume.csv) |
| HP6 | Degree-specific CUDA Maxwell kernels, compact fields and histories, projected updates and mixed precision | [Oriented P1–P6 face transfers](../../../tests/dgtd/test_hp_maxwell.py), [local clocks](../../../tests/dgtd/test_hp_compact_lts.py) and [loads](../../../tests/dgtd/test_hp_compact_loads.py) checked against OpenMP |
| HP7 | Yee coupling, aperture protection, LTS-Verlet and LTS-AB3 | [Coupled power, reversal and scan tests](../../../tests/dgtd/test_hp_coupled.py) and [modal cut tests](../../../tests/dgtd/test_hp_ports.py) |
| HP8 | Application comparisons with fixed windows and numerical or analytical references | [Antenna S11](antenna.md), [PEC sphere versus Mie](sphere.md) and [homogeneous and seeded soil](ground.md) |

Run the focused tests from the repository root with compiled DGTD extensions. CAD cases need Gmsh and the STEP example uses the STEP extra. The second command needs CUDA.

```console
python -m pytest tests/dgtd/test_hp_*.py -m "not gpu"
python -m pytest tests/dgtd/test_hp_*.py -m gpu
```

## Where to use P3 on a graded mesh

[volume.py](volume.py) splits each graded hexahedron into six tetrahedra and evolves a unit-speed TM110 mode of the unit PEC cube through a quarter period. Both horizontal axes use the coordinate map (s + s²)/2. The vertical coordinate is uniform. The initial field is projected with a degree-12 quadrature rule. The relative error uses all six field components and physical volume weights. Both mixed layouts use P3 on one third of the tetrahedra ranked by inradius and P2 elsewhere.

| Tetrahedra | Mixed field DOFs | P3 on small cells | P3 on large cells | Uniform P2 | Uniform P3 |
|---|---:|---:|---:|---:|---:|
| 48 | 3,840 | 5.092% | 3.224% | 5.233% | 1.232% |
| 162 | 12,960 | 1.715% | 0.866% | 1.714% | 0.274% |
| 384 | 30,720 | 0.729% | 0.425% | 0.734% | 0.088% |

On the finest mesh the larger-cell policy took 70 RK steps and the smaller-cell policy took 106. Halving the time step left both errors unchanged to the displayed precision. Uniform P3 had 46,080 active field DOFs and still gave the lowest error of these four choices. The [full data](volume.csv) include uniform P1 and P4 and a second solve at half the step for every case.

```console
python -m testing.dgtd.hp_refinement.volume --output runs/hp/volume.csv
```

## Reading the results

* [The planar report](planar.md) covers graded TM and TE cavities and oblique packets crossing an artificial P3/P2 interface.
* [The sphere report](sphere.md) includes two uniform P2 mesh controls and a sweep of the promotion fraction.
* [The inset antenna report](antenna.md) compares complex reflection at a fixed 50 Ω port. Its board-protection experiment checks how much the feed and substrate influence the result.
* [The ground report](ground.md) uses a conducting pipe in homogeneous soil and a lossy insert beneath seeded soil. Compare target and background using the same subtraction gate.

![Field order on the remeshed buried-pipe problem and the subtracted receiver trace](ground.png)

Standalone planar solves and eligible affine CUDA tetrahedra store the reduced field vector. Other tetrahedral and coupled solvers retain expanded fields. Some CUDA time histories are packed separately. The [storage guide](../../../docs/source/dgtd_hp.inc) describes dispatch and output. For a deployment decision repeat the timings on dedicated hardware and compare the fastest controls satisfying the same error limit.

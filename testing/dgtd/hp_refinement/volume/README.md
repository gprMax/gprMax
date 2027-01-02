# Where to use P3 on a graded mesh

[The cavity driver](run.py) splits each graded hexahedron into six tetrahedra and evolves a unit-speed TM110 mode of the unit PEC cube through a quarter period. Both horizontal axes use the coordinate map (s + s²)/2. The vertical coordinate is uniform. The initial field is projected with a degree-12 quadrature rule. The relative error uses all six field components and physical volume weights. Both mixed layouts use P3 on one third of the tetrahedra ranked by inradius and P2 elsewhere.

| Tetrahedra | Mixed field DOFs | P3 on small cells | P3 on large cells | Uniform P2 | Uniform P3 |
|---|---:|---:|---:|---:|---:|
| 48 | 3,840 | 5.092% | 3.224% | 5.233% | 1.232% |
| 162 | 12,960 | 1.715% | 0.866% | 1.714% | 0.274% |
| 384 | 30,720 | 0.729% | 0.425% | 0.734% | 0.088% |

On the finest mesh the larger-cell policy took 70 RK steps and the smaller-cell policy took 106. Halving the time step left both errors unchanged to the displayed precision. Uniform P3 had 46,080 active field DOFs and still gave the lowest error of these four choices. The [full data](results/volume.csv) include uniform P1 and P4 and a second solve at half the step for every case.

## Reproduce the comparison

Run from the repository root with the DGTD extensions compiled. This runs all six placements
on three meshes with two time steps per placement. For the P5 and P6 controls see the
[high-order study](../high_order/README.md).

```console
python -m testing.dgtd.hp_refinement.volume.run --output runs/hp/volume.csv
```

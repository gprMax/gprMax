# Buried conducting pipe

In this 2D TMz test, **keeping at least P2 along the propagation path** made a much larger difference to the echo than protecting the transmitter and receiver alone. With the same remeshing rules and promotion fraction, changing the minimum degree from P1 to P2 reduced the gated error from 13.93% to 0.90%. The P2–P3 solution used 13.1% fewer field degrees of freedom (DOFs) than uniform P3. Uniform P3 was more accurate and finished sooner in this short simulation.

![Element orders on the accepted mesh and a comparison of pipe echoes](results/ground.png)

## Experiment

The 360 × 300 mm cross section contains 160 mm of homogeneous soil with relative permittivity 4, relative permeability 1 and conductivity 0.01 S/m. The air and soil are terminated by 40 mm PMLs at the outer boundaries. A 1.5 GHz Ricker line source and the receiver are 60 mm apart, 20 mm above the soil. The conducting cylinder is centered below their midpoint. Its radius is 16 mm and its axis is 80 mm below the air–soil interface. The cross section is invariant along the cylinder axis.

Each case solves the full 2.6 ns record twice, with and without the pipe. Both runs use LTS-AB3, quadratic geometry, the same material and pulse, and their own stable time steps. We interpolate both receiver traces onto a common 2 ps grid using cubic splines, then subtract the target-free trace from the trace with the pipe. This subtraction includes the effect of any differences between the two meshes. The [run summaries](results/comparison.json) include the pre-echo residual through 1.35 ns.

We compare the [subtracted electric fields](results/echoes.csv) between 1.60 and 2.50 ns. The relative error is the L2 norm of the difference divided by the norm of the reference echo. The peak is the signed sample with the largest magnitude in this gate. The reference peak is 393.57 V/m at 1.936 ns. The two uniform P4 runs differ by 0.019% in the gate, which gives a numerical check on the reference. This is a mesh study of an idealized pipe.

## Results

Triangle and field DOF counts refer to the run with the pipe and exclude auxiliary state variables. The time column sums both runs including mesh generation, pilots and output. The machine was shared and these single timings varied with system load.

| Case | Triangles | Field DOFs | Relative error | Peak error | Shift (ps) | Pair (s) |
|---|---:|---:|---:|---:|---:|---:|
| `reference` | 1,366 | 61,470 | 0.000% | 0.000% | 0 | 180.43 |
| `check` | 796 | 35,820 | 0.019% | −0.014% | 0 | 95.64 |
| `uniform2` | 456 | 8,208 | 1.750% | −0.819% | 0 | 7.78 |
| `uniform` | 456 | 13,680 | 0.190% | −0.051% | 0 | 16.59 |
| `h` | 478 | 14,340 | 1.316% | +0.438% | +2 | 20.80 |
| `p_wide` | 456 | 10,113 | 12.952% | −11.363% | −4 | 16.67 |
| `hp_wide` | 474 | 10,146 | 13.927% | −12.450% | −6 | 18.00 |
| `p` | 456 | 12,000 | 0.345% | −0.158% | 0 | 21.35 |
| `hp` | 474 | 12,336 | 0.758% | −0.232% | 0 | 22.31 |
| `hp_floor` | 474 | 11,892 | 0.900% | −0.464% | 0 | 33.74 |
| `hp_guard` | 474 | 11,679 | 1.854% | −1.903% | 0 | 36.82 |
| `hp_roi` | 474 | 10,818 | 11.549% | −9.467% | −8 | 31.43 |
| `uniform_band` | 796 | 23,880 | 0.145% | −0.019% | 0 | 44.52 |
| `hp_band` | 824 | 19,698 | 1.859% | −1.919% | 0 | 51.78 |

The P4 reference uses the `normal` preset and a 28 mm size cap. The P4 check and both `_band` cases use `coarse` and 34 mm. All other cases use `coarser` and 40 mm. All meshes use a 2 GHz sizing frequency. The maximum degree is P3 except for the P4 controls and `uniform2`, which uses P2.

* `h` uses the ordinary P1 pilot to request smaller elements. Every remeshing case marks up to 5% of eligible pilot cells with a 10 mm size target and a work limit of three times the initial estimate.
* `p` changes the local degree on the starting mesh. `hp` also remeshes at locations with large unresolved energy. Both promote up to 35% of the unprotected elements to P3 with a P2 minimum. `hp_floor` uses the default 20% promotion fraction and the same P2 minimum.
* The `_wide` cases allow P1–P3 at 20%. `hp_roi` also pins cells whose centres lie within 30 mm of either antenna to P3. The resulting peak still falls 9.5% below the reference.
* `hp_guard` and `hp_band` allow P1–P3 at 20% and require ten polynomial intervals per wavelength at 1.3 and 1.5 GHz respectively. The tighter starting mesh accommodates 1.5 GHz at P3. A check at the centre frequency alone leaves the high-frequency part of the pulse less resolved.

## Reproduction

The [driver](run.py) ran 28 double-precision OpenMP solves with two threads and Gmsh 4.15.2. From the repository root, use a fresh output directory.

```console
python -m testing.dgtd.hp_refinement.ground.run --output runs/hp_ground
```

Pass `--cases uniform hp_floor` for a shorter pair of comparisons or `--gpu 0` for CUDA. After all cases have been saved, `--compare-only` rebuilds the comparison from their trace and summary files.

The [plot driver](plot_ground.py) takes the degree map from the new P2–P3 mesh and the curves from the [archived traces](results/echoes.csv).

```console
python -m testing.dgtd.hp_refinement.ground.plot_ground runs/hp_ground/hp_floor_present.h5 --output runs/hp_ground/ground.png
```

## Fixed, heterogeneous soil

[seeded.py](seeded.py) separates the effect of polynomial degree from changes to the material distribution. It uses a 60 mm upper layer of seeded Peplinski soil, with three moisture bins between 5% and 14% by volume and seed 42. The lower layer has relative permittivity 4 and conductivity 0.01 S/m. An embedded 40 × 30 mm rectangle in this lower layer has the same properties in the background solve. The target solve raises its conductivity to 0.30 S/m. The code checks **identical vertices, triangles, material groups and names in all eight solves**, including target and background. No remeshing is requested.

| Field order | Active field DOFs with target | Gated echo error vs P4 |
|---|---:|---:|
| P2 | 15,300 | 1.293% |
| P2–P3, automatic | 21,432 | 0.223% |
| P3 | 25,500 | 0.040% |
| P4 reference | 38,250 | — |

All four gated peaks occurred at 2.258 ns. The [paired results](results/seeded.json) include the mesh hash and elapsed times. This P4 comparison tests the field discretization on a single material realization. It leaves geometric and material sampling error unmeasured.

```console
python -m testing.dgtd.hp_refinement.ground.seeded --output runs/seeded_hp
```

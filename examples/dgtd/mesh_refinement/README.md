# Automatic mesh refinement on an inset-fed patch

From the workspace containing `examples/`, inspect the saved comparison before running a new solve.

```console
python -m examples.dgtd.mesh_refinement.plot
python -m examples.dgtd.mesh_refinement.run_dgtd --case base --geometry-only --output runs/inset_preview
```

Open the pilot and mesh panels in `figures/mesh_refinement`. Follow the marked edges near the feed slots. The [full run](#reproduce) measures the effect on reflection.

The same microstrip-fed antenna runs twice. Both runs request a fine mesh at 10 GHz, P2 fields and four-level LTS-AB3. The second run enables one automatic pilot on the solver. This controlled refinement study used linear geometry on planar surfaces. The current driver requests Q2 for the same planar model with automatic geometry.

```python
region.add(g.DGTDMesh(preset="fine", max_frequency=10e9))
region.add(g.DGTDSolver(time_integrator="lts-ab3", mesh_refinement=True))
```

The [model](inset.py) has a 24 × 19.5 mm PEC patch on a 40 × 44 × 1.6 mm board with relative permittivity 2.2 and a full ground plane. Two 1.2 × 6.5 mm slots flank the 4.8 mm feed. A 50 Ω voltage source excites the same fitted volume under the strip with a 5 GHz Ricker pulse on each mesh.

## Where the pilot placed the marks

![Plan view of the antenna, strongest magnetic divergence marks and selected edge points](figures/pilot.png)

The 0.50 ns P1 pilot used 2,556 tetrahedra and sampled 33 field states. Of the 1,279 cells outside the absorber, the strongest 1% gave 13 marks. Ten fell near the slots and five near their inner ends. The solver mapped the marks to nearby open PEC edges and requested 0.684 mm spacing there. It used the field and the triangulated geometry without any slot-specific refinement instructions.

The dashed boxes in the middle panel define a count for this plot. Each box extends 1.8 mm either side of the slot centreline, from y = −7.5 to 3 mm and within 2 mm of the sheet. The right panel zooms into the highlighted part of the antenna. Some selected edges continue down the feed.

## Original and refined meshes

![Two surface meshes at the inset, with the same axes and slot outlines](figures/mesh.png)

The count near the slots more than tripled while the total mesh grew by 5.7%. The smallest integration step fell by 41%. LTS allows other cells to advance less frequently. The estimated DG updates per unit of simulated time rose by 13%.

On one NVIDIA TITAN RTX rerun, the pilot took 1.94 s of the 22.74 s spent on mesh refinement, including remeshing and checking the candidate. The final time loop took 285 s. The HDF5 output records these timings separately so you can measure the cost on your hardware.

| Measure | Original fine | Automatic refinement |
|---|---:|---:|
| Total tetrahedra | 69,649 | 73,640 |
| Tetrahedra near slots | 476 | 1,478 |
| Smallest time step | 0.03136 ps | 0.01855 ps |
| Sampled reflection minimum | −10.65 dB at 4.87 GHz | −12.97 dB at 4.88 GHz |
| Complex S11 RMS difference to 0.4 mm reference | 0.11132 | 0.04149 |
| Complex S11 RMS difference to 0.6 mm check | 0.07777 | 0.05259 |

## Reflection

![Reflection magnitude and complex difference from a manually refined calculation](figures/reflection.png)

The left panel shows the 50 Ω terminal response. The right shows the magnitude of the complex difference to a separate calculation with a 0.4 mm target along the slots. The overall RMS difference dropped by 63%, with most of the benefit above resonance. Below about 4.8 GHz the original mesh was often closer. Both [reference traces](results/reference_s11.csv) come from separate 4 ns P2 LTS-AB3 runs on the same antenna. They used the coarse preset at 6.5 GHz with a 5 mm bulk limit and a 2.4 mm wall limit. The slot edges were sized manually at 0.4 mm for the reference and 0.6 mm for the check. Their complex S11 values differ by 0.0379 RMS, so the numerical reference still has some mesh uncertainty.

The original and automatically refined runs also span 4 ns. The calculation evaluates (V − 50 I)/(V + 50 I) at 120 common frequencies from 4.20 to 5.39 GHz. These samples interpolate a finite record and pass the port amplitude and resolution checks. A finer sampling interval does not increase independent spectral resolution.

## Reproduce

From the repository root, run both cases on CUDA and extract the figures from the resulting HDF5 files.

```console
python examples/dgtd/mesh_refinement/run_dgtd.py --gpu 0
python examples/dgtd/mesh_refinement/plot.py --runs runs/mesh_refinement
```

Omit `--gpu 0` to run on CPU. On separate GPUs run the same command twice with `--case base` and `--case refined`, selecting a different GPU each time. The two files are `base.h5` and `refined.h5`. Use a fresh output folder to repeat a run. A geometry-only preview shows the requested mesh before the pilot.

Run `python examples/dgtd/mesh_refinement/plot.py` to redraw all three figures from the included [plot data](results/comparison.npz) and [reference samples](results/reference_s11.csv). A redraw goes to `figures/mesh_refinement`. With `--runs`, the script writes a `comparison` folder beside the HDF5 files. Use `--output` to override either destination. The saved comparison used double precision, Gmsh 4.15.2 and NVIDIA TITAN RTX GPUs. The script checks that both runs started from the same mesh hash. If the candidate was rejected it reports the reason from `/dgtd/mesh_refinement/pass_1`.

See [Adaptive mesh and polynomial refinement](https://docs.gprmax.com/en/latest/DGTD_refinement.html) for the solver controls.

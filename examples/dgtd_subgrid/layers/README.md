# Follow a pulse across the air–soil boundary

A 40 mm DGTD subgrid straddles the ground surface at y = 80 mm. A 2 GHz
source above the ground illuminates a conducting cylinder buried just
below it. Both the Yee host and the subgrid describe the same soil up
to the same plane. Keep those two `Box` declarations aligned when
editing [the model](dgtd_layers.py).

Run these commands from the directory containing `examples/` with gprMax
and Gmsh available.

```console
python -m examples.dgtd_subgrid.layers.dgtd_layers --empty
python -m examples.dgtd_subgrid.layers.dgtd_layers --empty --yee
python -m examples.dgtd_subgrid.layers.dgtd_layers
python -m examples.dgtd_subgrid.layers.dgtd_layers --yee
```

| Output | What changes |
| --- | --- |
| `coupled_TM_layers.h5` | The subgrid stays in place and the cylinder is removed. |
| `yee_TM_layers.h5` | Only air and soil are present on the Yee grid. |
| `coupled_TM_target.h5` | The subgrid contains air, soil and the cylinder. |
| `yee_TM_target.h5` | The 5 mm Yee grid represents the entire scene, including the cylinder. |

Compare `rxs/rx1/Ez` below the cylinder in the two coupled runs. The
absolute peak fell from about 1275 V/m without the cylinder to 502 V/m
with it. The upper receiver, `rxs/rx2/Ez`, also sees direct coupling.
For each solver, subtract its own empty trace from the target trace
at that receiver to isolate the target response. Compare the two
echoes to see how a grid-aligned representation of the 5 mm radius
cylinder changes the result.

Append `--mode TE` to each command to measure `Hz` or `--mode 3D` to
measure `Ez` for a cylinder of finite length.

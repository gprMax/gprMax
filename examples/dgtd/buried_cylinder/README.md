# Compare meshes for a buried conducting cylinder

A 1 GHz pulse travels from air into conductive soil. The cylinder has a
20 mm radius and its center is 75 mm below the surface. This experiment
uses one transmitter and one receiver 100 mm apart.

From the directory containing `examples/`, use gprMax and Gmsh to preview
the standalone mesh and run the smaller coupled model.

```bash
python -m examples.dgtd.buried_cylinder.dgtd_cylinder_2d --geometry-only --output cylinder
python -m examples.dgtd.buried_cylinder.dgtd_cylinder_2d --solver subgrid --output cylinder
```

Open `cylinder/dgtd_TM_1.dgtd.msh` in Gmsh to examine the initial mesh
around the metal. The preview skips the transient refinement pilot.
In `cylinder/subgrid_TM_1.h5`, `rxs/rx1/Ez` contains the total electric
field. The 5 mm FDTD host surrounds a 90 mm square DGTD insert.

For a full comparison, pass `--compare` instead of `--geometry-only` to
the first command. Allow time for 16 solves and install Matplotlib.
[The script](dgtd_cylinder_2d.py) runs four discretizations in TM and TE,
each with the cylinder present (`_1`) and absent (`_0`). It aligns sample
times before subtracting each background trace.

In `cylinder/cylinder_echoes.png`, compare echo timing on the left and
the residuals on the right. The reference uses third-order DGTD fields,
curved geometry and adaptive refinement. The reported relative L2 errors
measure agreement with that numerical reference.

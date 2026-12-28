# Record a buried-cylinder A-scan with standalone DGTD

Start with [cylinder.py](cylinder.py) to see each step from creating
the scene to running the solver. The commands below use [run.py](run.py)
to build the same model with an optional soil-only control.

Run these commands from the directory containing `examples/` with
gprMax, Gmsh, h5py, NumPy and Matplotlib installed.

```console
python -m examples.dgtd.buried_cylinder.run
python -m examples.dgtd._shared.plot_ascan cylinder.h5
```

The model puts a 1.5 GHz transmitter and receiver in the upper
half of the domain, 20 mm above conductive soil. A 20 mm radius metal
cylinder lies 80 mm below the surface at its centre. The `coarse` preset
targets a 2.4 GHz design frequency. A P1 pilot requests 6 mm elements
in the most active 5% of eligible triangles. The final solve uses
quadratic fields, curved edges and local time steps.

To let gprMax choose local sizes, omit the `refinement` assignment in
`cylinder.py` and set `mesh_refinement=True` on `DGTDSolver`. The default
pilot selects the top 1% of eligible triangles, so your mesh may differ
from the figure. Use `False` to skip the pilot.

![Final mesh and local sizing targets](figures/cylinder_mesh.png)

The plotter reads the accepted mesh from `cylinder.h5`. In the example
run, the pilot increased the triangle count from 1,120 to 1,204.
Compare the trace with a second run using `scene(target=False)` to
check the later crest near 1.85 ns. Align the two sample clocks before
subtraction. The [two-target comparison](../../dgtd_subgrid/buried_targets/)
demonstrates this step.

![Total electric field at the receiver](figures/cylinder_ascan.png)

## Compare four meshes in TM and TE

The separate [comparison](dgtd_cylinder_2d.py) uses a different shot.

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
field. The 5 mm FDTD host surrounds a 90 mm square DGTD subgrid.

For a full comparison, pass `--compare` instead of `--geometry-only` to
the first command. Allow time for 16 solves and install Matplotlib.
[The script](dgtd_cylinder_2d.py) runs four discretizations in TM and TE,
each with the cylinder present (`_1`) and absent (`_0`). It aligns sample
times before subtracting each background trace.

In `cylinder/cylinder_echoes.png`, compare echo timing on the left and
the residuals on the right. The reference uses third-order DGTD fields,
curved geometry and adaptive refinement. The reported relative L2 errors
measure agreement with that numerical reference.

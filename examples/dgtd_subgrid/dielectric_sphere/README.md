# Measure fields inside and beyond a dielectric sphere

A 6 GHz dipole on a 3 mm Yee grid illuminates a sphere of radius 3 mm
and relative permittivity 3. A 12 mm DGTD cube encloses the sphere.
One receiver sits at its center and another measures the transmitted
field on the host.

Use gprMax and Gmsh from the directory containing `examples/`. Start
with first-order fields and the mesh sizes in the bundled
[`dgtd_sphere.geo`](dgtd_sphere.geo).

```bash
python -m examples.dgtd_subgrid.dielectric_sphere.dgtd_sphere --cad-mesh --order 1 --output sphere_fast
```

In `sphere_fast.h5`, compare `dgtd/rxs/rx1/Ez` inside the sphere with
`rxs/rx1/Ez` downstream. The strongest absolute peaks appeared around
0.28 ns and 0.35 ns respectively. Both traces use the host sampling
interval, about 5.78 ps, even though the DGTD update takes smaller
internal steps.

Preview the default higher-order model before committing to a longer run.

```bash
python -m examples.dgtd_subgrid.dielectric_sphere.dgtd_sphere --geometry-only --output sphere_preview
```

Open `sphere_preview.dgtd.msh` or `sphere_preview.dgtd.vtkhdf` to inspect
the curved interface. [The script](dgtd_sphere.py) converts millimetres
in the CAD file to metres. Omitting `--geometry-only` runs the default
quadratic model with frequency-based sizing. To study dielectric loss,
change `--conductivity` in S/m while keeping the mesh and order fixed.

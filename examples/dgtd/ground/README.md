# Inspect a rough soil cross-section

This 2D example fits a triangular mesh to uneven ground, water and grass.
Run it from the directory containing `examples/` with gprMax, Gmsh and
Matplotlib available.

```bash
python -m examples.dgtd.ground.dgtd_ground --seed 42 --output ground
```

Open `ground.png`. The brown shades show five soil moisture classes
spanning 5% to 25% volumetric water content. Blue marks hollows filled
up to a water level of 9.9 cm. Green marks grass. The fine lines are
actual triangle edges in the 40 × 18 cm cross-section.

[The script](dgtd_ground.py) reads the plotted material assignments from
`ground.h5`. In the `dgtd` group, `tri` indexes `vertices` and `tri_group`
indexes `tri_names`. The HDF5 coordinates are in metres.

Change both `--seed` and the output name to see a different realization.
The seed controls the soil, roughness and grass through three consecutive
integers. The four recorded time points and reflective outer walls are
intended for a geometry check. A radar survey needs a longer record,
absorbing boundaries and a receiver.

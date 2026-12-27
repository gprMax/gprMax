.. _dgtd-layers:

Crossing an air–soil boundary with a DGTD subgrid
=================================================

A shallow target can lie too close to the surface to fit a subgrid
entirely in the soil. Several parallel material boundaries can pass through
a 3D box or a 2D TM or TE patch. Each must coincide with a Yee grid
plane strictly inside the box. Layers may be lossy or electrically dispersive.
For rough terrain inside a patch, see :doc:`dgtd_terrain`.

Building the two layers
-----------------------

Keep the soil on the main grid, including inside the footprint of the
insert. Add the portion of the soil inside the box to the DGTD geometry
as well. The rest defaults to free space. In this 3D example the surface
is at 80 mm, which is plane 16 on a 5 mm grid.

.. code-block:: python

   scene.add(g.Material(id="soil", er=4, mr=1, se=0.01, sm=0))
   scene.add(g.Box(p1=(0, 0, 0), p2=(0.16, 0.08, 0.16), material_id="soil"))
   lo, hi = (0.06,) * 3, (0.10,) * 3
   patch = g.SubGridDGTD(p1=lo, p2=hi, id="shallow")
   patch.add(g.Box(p1=lo, p2=(0.10, 0.08, 0.10), material_id="soil"))
   patch.add(g.Cylinder(p1=(0.08, 0.07, 0.07), p2=(0.08, 0.07, 0.09),
                        r=0.005, material_id="pec"))
   patch.add(g.DGTDMesh(preset="coarse", max_frequency=4e9))
   patch.add(g.DGTDSolver(field_order=2, time_integrator="lts-verlet"))
   scene.add(patch)

The cylinder belongs only to the DG mesh. To run the complete example,
choose a mode and compare the coupled model to a full Yee grid. Start
with the cylinder omitted to isolate the effects of the interface.

.. code-block:: console

   python -m examples.dgtd_subgrid.layers.dgtd_layers --mode TM --empty
   python -m examples.dgtd_subgrid.layers.dgtd_layers --mode TM --empty --yee
   python -m examples.dgtd_subgrid.layers.dgtd_layers --mode TE
   python -m examples.dgtd_subgrid.layers.dgtd_layers --mode 3D

The first receiver records the transmitted pulse in soil and the second
records the field in air on the source side. Compare the same component
and time samples in both runs. With the target present, a voxelized
reference cylinder can differ appreciably from the meshed one. Check
convergence before interpreting the scattered field.

Interface checks
----------------

* Use passive isotropic media with positive permittivity and
  permeability and finite nonnegative conductivities. Keep material
  averaging enabled on the host. For dispersive soils enable
  ``g.DispersiveAveraging(True)`` and match the pole laws on each side.
* Extend each layer through the one-cell exterior of the subgrid.
  Keep other targets, sources and PMLs out of that exterior. Targets
  inside the insert must leave the coupling boundary intact.
* Split the DG boundary at the plane. Each coupling triangle or edge
  must lie in one layer and its element must match the local host
  material. Other mesh vertices can be independent of the host grid.
* Use automatic selection or ``interface_matching="none"``. Both use
  geometric Whitney coupling. The fitted homogeneous profiles cannot
  cross a material boundary.

Shared samples use the local Yee material. At the plane, tangential
electric and normal magnetic samples use the host's mixed material,
including its magnetic averaging rule. Because the plane lies strictly
inside the box, clipping a dual cell at the exterior removes equal
fractions from its two layers. The same remaining volume multiplies
storage and conductivity. The exchange keeps the power-adjoint pairing
and uses a midpoint loss update for each distinct local rate. A transverse
edge on a dispersive interface carries the oscillators of each adjacent
material, weighted by its share of high-frequency electric storage.

Inspect the ``/dgtd`` HDF5 attributes ``yee_layer_axis``,
``yee_layer_index`` and ``yee_layer_materials`` to verify the inferred
planes. The index counts grid intervals from the origin. It is a scalar
for a single plane and an ordered vector for a stack. The JSON array
of material IDs lists the lower-coordinate side first.
``yee_electric_loss_rate`` and ``yee_magnetic_loss_rate`` contain the
sorted distinct rates in inverse seconds on the shared samples. They
remain scalars for a homogeneous exterior.

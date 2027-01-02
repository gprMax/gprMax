**************************
Using CAD in a simulation
**************************

One assembly, two discretizations
=================================

The following scene builds a 10 mm conducting sleeve in a 40 mm box.
The sleeve lies along the z axis. The loop passes the same drawing to
FDTD and DGTD in turn.

.. code-block:: python

   import gprMax as g
   from gprMax import cad

   sleeve = cad.Cylinder((0, 0, -0.005), (0, 0, 0.005),
                         radius=0.005, inner_radius=0.003, material_id="pec")
   model = cad.Assembly().add(sleeve, name="sleeve")
   lower = (-0.020, -0.020, -0.020)
   upper = (0.020, 0.020, 0.020)

   for method in ("fdtd", "dgtd"):
       scene = g.Scene()
       scene.add(g.TimeWindow(iterations=2))
       scene.add(g.PMLThickness(thickness=0))
       if method == "fdtd":
           scene.add(g.Domain(lower, upper))
           scene.add(g.Discretisation((0.0005,) * 3))
           scene.add(g.GeometryView(p1=lower, p2=upper, dl=(0.0005,) * 3,
                                    filename="sleeve_grid", output_type="n"))
       else:
           scene.add(g.DGTDDomain(lower, upper))
           scene.add(g.DGTDMesh(max_frequency=6e9, max_size=0.002))
       scene.add(model)
       g.run(scenes=[scene], n=1, geometry_only=True, outputfile="sleeve_" + method)

Both calls prepare geometry only. The time window and zero PML thickness
are convenient for a preview. For a field calculation choose a physical
source, receivers, boundary conditions and a time window appropriate to
the model.

FDTD and the Yee grid
=====================

``scene.add(model)`` samples the placed geometry at the domain's cell
spacing. A solid fills cells and a sheet constrains tangential field
components on cell faces. Direct CAD input requires a scalar material ID
for each active body. Assign a conducting sheet a wall material. Refine
the grid until thin layers, gaps and contacts are resolved.

With a negative domain origin the array index of a point still counts
from the lower corner. The coordinate system of the part stays fixed.
Source and receiver locations, geometry views and snapshots use the same
world coordinates. See :doc:`CAD_placement` for the mapping.

Add a body to ``SubGridHSG`` with ``subgrid.add(body)`` to use the finer
local spacing. With automatic translation enabled, the same global
coordinates locate the body on the main and fine grids. If you explicitly
choose local subgrid coordinates, use that convention throughout the
subgrid.

For repeated runs with a fixed Yee grid, :doc:`CAD_voxelization` explains
how to write a labelled volume to HDF5 and reload it at the stored origin.

DGTD domains and subgrids
=========================

A bounded ``g.DGTDDomain`` or ``g.SubGridDGTD`` accepts a CAD solid, sheet
or assembly through ``region.add``. For an assembly, the mesher fits the
placed boundary representations together. A Gmsh worker builds tetrahedra
in 3D and triangles for a planar section. Display tessellation and Yee
cell size play no part in that boundary transfer.

.. code-block:: python

   import gprMax as g
   from gprMax import cad

   tube = cad.Cylinder((0, 0, -0.005), (0, 0, 0.005), 0.005,
                       inner_radius=0.003, material_id="pec")
   assembly = cad.Assembly().add(tube, name="tube")
   region = g.DGTDDomain((-0.02, -0.02, 0), (0.02, 0.02, float("inf")))
   region.add(assembly, section=0.0)
   region.add(g.DGTDMesh(max_frequency=6e9))

Here ``section=0.0`` takes a cut at z = 0 m. The 2D model represents
that cross section uniformly along z. It omits the tube ends. Use
``section`` only with a 2D region. For an embedded DGTD region, the finite
coupling faces must coincide with host grid lines. On the invariant axis
use the host lower coordinate and an infinite upper coordinate.

See :ref:`dgtd-step` for material priorities, mesh reports and caching.
A standalone scene can mix CAD bodies with ordinary primitives. Keep
parts in their intended order when assigning materials to overlapping
volumes. To preserve separate assembly reports, add each named assembly
to the DGTD region and use ordinary region solids for background layers.

To run a complete antenna model, try the :ref:`bent-wire loop
<dgtd-bent-loop>` or the :ref:`microstrip-fed SIW slot <dgtd-siw-slot>`.
Both examples carry a named CAD assembly directly into a 3D solve.

CST projects
============

The :doc:`CST toolbox <inc_CST>` interprets the supported modelling
history and supplies placed CAD shapes to DGTD. For a geometry inspection
or a separate FDTD model, obtain the assembly from
``read_geometry(path).as_assembly()`` and check its material assignments.
See :doc:`CAD_exchange` for an example. A CAD assembly by itself carries
no CST solver settings or electrical port definitions.

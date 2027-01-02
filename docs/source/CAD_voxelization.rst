*************************
Voxelizing a CAD model
*************************

Use ``scene.add(assembly)`` when the solver should choose the lattice from
the FDTD domain. To inspect or save a cell array before building a scene,
use ``assembly.voxelize``. The command-line converter also writes a material
database, component tags and a marker catalogue for STEP assemblies.

Sampling in Python
==================

Here the cylinder straddles the origin. The voxelizer chooses a box that
encloses the cylinder and snaps the lower corner down to the nearest grid
line on each axis. The stored origin gives the position of the corner of
cell ``(0, 0, 0)`` in world coordinates.

.. code-block:: python

   from gprMax import cad

   pin = cad.Cylinder((0, 0, -0.005), (0, 0, 0.005),
                      0.002, material_id="pec")
   voxels = pin.voxelize(0.00025)
   print(voxels.origin, voxels.spacing, voxels.data.shape)
   voxels.show().figure.savefig("pin.png")

For a prescribed grid, supply the lower corner and the number of cells.
Use the FDTD lower corner when the model origin falls between multiples
of the spacing. The grid clips parts outside its bounds.

.. code-block:: python

   voxels = pin.voxelize((0.00025, 0.00025, 0.0005),
                         origin=(-0.0041, -0.004, -0.006),
                         shape=(32, 32, 24))
   print(voxels.materials)

At a shared face, a sample belongs to just one of the two adjacent
volumes. On an axis-aligned boundary, the lower face is included and
the upper face is excluded. For inclined faces the converter applies
the same small positive offset in global grid coordinates before each
sweep, so the direction of the sweep does not decide ownership.

``data[i, j, k]`` holds a zero-based index into ``materials``. Empty
cells contain ``-1`` and leave existing geometry unchanged on import.
``markers`` gives marker centres in metres. ``faces`` identifies the
Yee faces occupied by sheets. ``write_hdf5(path, material_database=...)``
writes volume labels and material keys for use with an existing database.
Use the direct scene interface when the model includes sheets.

Converting a STEP file
======================

For a first inspection, run the following command with your STEP filename.

.. code-block:: console

   python -m gprMax.cad voxelize fixture.step --resolution 0.00025

This writes ``fixture_voxels`` beside the STEP file. Without an assignment
table, the converter uses part names and leaves material properties for
you to complete. Review the generated materials before running a solver.

For the supplied patch, run these commands at the repository root.

.. code-block:: console

   cd examples/cad/patch_antenna
   python -m gprMax.cad inspect PROBE_FED.stp
   python -m gprMax.cad voxelize PROBE_FED.stp materials.csv output --resolution 0.00007

.. list-table:: Conversion options
   :header-rows: 1
   :widths: 33 22 45

   * - Option
     - Default
     - Meaning
   * - ``--resolution d`` or ``--voxel-size dx dy dz``
     - 0.001 m per axis
     - Use one length for cubic cells or three spacings for rectangular cells.
   * - ``--pad-cells n``
     - 2
     - Add empty cells on each side of the cropped array.
   * - ``--supersample n``
     - 1
     - Take n samples along each dimension in every cell.
   * - ``--sweep-axis``
     - ``auto``
     - Slice along the shortest grid dimension or choose ``x``, ``y`` or ``z``.
   * - ``--rotate rx ry rz``
     - 0 0 0
     - Apply the three angles in degrees about fixed global axes.
   * - ``--rotate-order``
     - ``xyz``
     - Apply the x rotation first, then y, then z. Any permutation is valid.
   * - ``--rotate-about``
     - ``origin``
     - Choose the global origin or ``bbox`` for the assembly centre.
   * - ``--translate x y z``
     - 0 0 0
     - Apply a displacement in metres after rotation.
   * - ``--vtk``
     - Off
     - Write additional ParaView files with PyVista.

Preparing the material table
----------------------------

Run ``python -m gprMax.cad prepare fixture.step materials.csv`` to
create a template. ``--group-mode exact`` groups repeated instances
of one definition. ``--group-mode none`` gives each component its own
row. Split a row when instances need different materials. The optional
``--group-mode similar --group-tolerance 0.01`` compares volume, area,
topology and principal moments. Inspect each proposed group before
assigning a common material. Use ``--overwrite`` to replace a template.

For every included component set ``include`` to ``y``, a ``priority``
and a ``material_name``. Supply the relative permittivity, conductivity,
relative permeability and magnetic loss in the corresponding columns.
Keep markers in the table with ``include=n``. Set ``geometry_tag`` to
group components for analysis independently of material. A blank tag
uses a name derived from the component. See :doc:`CAD_exchange` for
overlap rules.

Files and placement
-------------------

* ``geometry.h5`` contains the volume labels, material keys and tag data.
  ``origin_xyz`` is the lower grid corner in metres.
* ``materials.json`` stores the material properties. Complete any missing
  values before running gprMax.
* ``conversion.json`` records the grid dimensions, origin, placement and
  component assignments.
* ``markers.json`` records reference geometry in CAD and voxel coordinates.
  A point can locate a receiver. A line records two terminal endpoints.
  A planar face can locate an aperture. Check its normal and set the
  source polarity explicitly.
* With ``--vtk``, ``geometry.vti`` shows the component labels.
  ``reference_geometry_cad.vtp`` contains any excluded marker geometry.

The following FDTD declarations reproduce the 70 µm patch conversion
with ten extra cells of space on every side. Run the Python fragment from
the patch directory after conversion.

.. code-block:: python

   import gprMax as g
   from gprMax.cad.voxelization import load_markers

   scene = g.Scene()
   scene.add(g.Domain((-0.01085, -0.01085, -0.00343),
                      ( 0.01085,  0.01085,  0.00091)))
   scene.add(g.Discretisation((70e-6,) * 3))
   scene.add(g.GeometryObjectsRead(geofile="output/geometry.h5",
                                   material_database="materials"))
   port = load_markers("output/markers.json")["port1"]
   print(port.cad_position)

The text input equivalent is ``#geometry_objects_read: output/geometry.h5 materials``.
The file and the FDTD grid must have the same spacing. If you pass ``p1``
to ``GeometryObjectsRead``, it replaces the saved lower corner. In that
case ``port.model_position(p1)`` gives the translated marker centre.
A file without ``origin_xyz`` requires an explicit ``p1``.

.. figure:: ../../examples/cad/patch_antenna/probe_fed_gprmax_reference_overlay.png
   :width: 80%
   :alt: CAD port face overlaid on the feed end of the patch in the FDTD preview.

   The reference face and the Yee grid use the same coordinates. The CAD
   centre lies at z = −2.543 mm. The nearest grid plane is at −2.520 mm.

Resolution and thin conductors
==============================

Both the direct scene interface and the converter tessellate each solid
with a linear tolerance of one tenth of the smallest cell width and an
angular tolerance of 0.1 radians. The voxelizer intersects those triangles
with parallel planes and fills the closed sections. With one sample per
axis, a cell receives the material at its centre. With ``--supersample 2``
a strict majority of eight samples must lie inside.

A STEP round trip can change how OpenCASCADE triangulates a curved face.
Samples very close to that face can change material even if the bounds
and the grid origin stay the same. To compare placements, use the same
source geometry, spacing and origin. Refine the grid to check curved
walls and electrically small gaps.

A thin solid may fall between all cell centres. When an entire component
would disappear and its thickness along an axis is less than one cell,
the converter can sample its mid-plane and retain a single cell layer.
This safeguard cannot recover each narrow branch of a larger component.
Inspect the conductors and the clearance around the feed. For a
zero-thickness wall, pass a sheet directly to the scene.

Credits
========

The STEP converter builds on the `STEP-to-gprMax project
<https://github.com/mahdeeabir1710/STEP-to-gprMax>`_ by Mahdee Abir,
developed as an MEng project at the University of Edinburgh. The
:download:`original MIT notice <../../gprMax/cad/third_party/STEP-to-gprMax-LICENSE.txt>`
applies to the credited code. The scanline approach also draws on
Christian Pederkoff's `stl-to-voxel <https://github.com/cpederkoff/stl-to-voxel>`_
project.

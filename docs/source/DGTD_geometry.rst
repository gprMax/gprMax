*********************************
Geometry, CAD imports and terrain
*********************************

.. _dgtd-geometry:

Defining the geometry
=====================

The code fragments for solids, meshing and absorbing layers use the
:ref:`coax-fed monopole <dgtd-antenna>`. To try the settings, open
``examples/dgtd/coaxial_monopole/monopole.py``. Its ``make_scene()``
function creates a 60 mm air box named ``domain``. The helper
``add_monopole(region)`` receives that domain as ``region`` and adds
the antenna, feed, radiation monitor and mesh settings. Its drawing
coordinates are in millimetres. The ``point`` helper converts them
to global metres relative to the centre of the ground disk.

Solids and overlaps
-------------------

After assigning :doc:`material IDs <DGTD_materials>`, add the antenna parts to the
``DGTDDomain``. Its corners ``p1`` and ``p2`` give the physical extent
of the antenna, surrounding air and absorber in global coordinates, which
may be negative. Each part has a physical shape and a material ID. Where
two solids overlap, the later solid supplies the material in the overlap.
The monopole uses this rule to form its coaxial feed in four operations.

#. Make a solid metal feed housing with a 7 mm outer radius.
#. Add a wider metal disk to its upper end.
#. Overwrite the centre of both pieces with a 4.6 mm radius vacuum bore,
   leaving the bottom of the housing closed.
#. Fill the centre of the bore with a 2 mm radius metal pin that projects
   above the disk. The annular space between pin and housing carries the wave.

See the :ref:`sphere meshes <dgtd-sphere-orders>` for a comparison of
fitted surfaces and staircased Yee cells.

.. list-table:: Geometry accepted by a DG region
   :class: api-parameters
   :header-rows: 1
   :widths: 32 68

   * - Objects
     - DG representation
   * - ``Box``, ``Cylinder``, ``Cone``, ``Sphere``, ``Ellipsoid``
     - Solid regions with one material ID or three directional IDs. PEC, perfect magnetic conductor (PMC) and surface-impedance solids leave opaque boundaries around excluded volumes.
   * - ``CylindricalSector``, ``Triangle``
     - A finite thickness gives a volume. A zero thickness gives a sheet to which a PEC, PMC or impedance boundary can be assigned.
   * - ``Plate``
     - A rectangular wall with a material ID, or a :ref:`current sheet <dgtd-args-sheet>` with a tag.
   * - ``ThinWire``, ``Helix``
     - ``ThinWire`` resolves its physical radius as a PEC cylinder. ``Helix`` sweeps a circular wire of the specified material around its axis.
   * - ``GmshGeometry``
     - An external ``.geo`` model or a labelled ``.msh`` mesh. Physical volumes select materials. Physical surfaces select wall or interface laws. ``length_scale=1e-3`` converts a model drawn in millimetres to metres.
   * - ``STEPGeometry``
     - A placed ``.step`` or ``.stp`` assembly with material assignments. Mesh the solid model or cut a planar section. See :ref:`dgtd-step`.

Keep the ordered solids together on the DG region, or together at scene
level in a standalone run. Choose one external geometry source per region.
For a STEP import, native solids can supply the background material.
For Gmsh inputs, include all geometry in the external model.

For a separate planar antenna model, a dielectric block and a PEC patch
can share the same top face. With ``substrate`` declared as above, the
following dimensions give the block a thickness of 1.6 mm. Gmsh meshes
the dielectric volume and fits the triangular faces to the patch edges.

.. code-block:: python

   region.add(g.Box(p1=(0.030, 0.030, 0.040), p2=(0.062, 0.062, 0.0416),
                    material_id="substrate"))
   region.add(g.Plate(p1=(0.034, 0.036, 0.0416), p2=(0.058, 0.056, 0.0416),
                      material_id="pec"))

Suppose the complete Gmsh model is drawn in millimetres with the feed
centre at its local origin. To place that feed at (30, 40, 20) mm in the
simulation, import the geometry on a fresh region as follows. The names
on the left are Gmsh physical groups. Those on the right belong to gprMax.

.. code-block:: python

   region.add(g.GmshGeometry("patch.geo", length_scale=1e-3,
                             origin=(0.030, 0.040, 0.020),
                             materials={"board": "substrate"},
                             boundaries={"metal": "pec"}))

For example, the CAD point (−5, 0, 2) mm now lies at (25, 40, 22) mm.
Supply port, source and monitor positions in that global frame. The file
describes the whole meshed region, including the surrounding field volume.
If you give the region explicit corners, gprMax checks them against the
placed mesh. The same placement applies to an imported ``.msh``.

.. _dgtd-import:

Import a Gmsh model
-------------------

For a CAD model use ``GmshGeometry`` with a ``.geo`` file. An existing
``.msh`` file already contains the mesh. Give the scale that converts its
coordinates to metres and the global position of the file's local origin.
For example, to place a model drawn in millimetres on a standalone domain,
use the following declarations with your own ``antenna.geo``.

.. code-block:: python

    import gprMax as g

    scene = g.Scene()
    region = g.DGTDDomain(id="antenna")
    scene.add(region)
    scene.add(g.TimeWindow(time=4e-9))
    region.add(g.GmshGeometry("antenna.geo", length_scale=1e-3))
    region.add(g.DGTDMesh(preset="fine", max_frequency=12e9))
    region.add(g.DGTDSolver(field_order=2))
    region.add(g.PMLThickness(thickness_m=(0.01,) * 6))

A Gmsh physical volume selects its gprMax material by name. Physical surface
names select PEC, PMC or surface impedance, including internal two-sided
sheets. The ``materials`` and ``boundaries`` dictionaries on ``GmshGeometry``
remap CAD names to model names. Reversing a surface in a physical group
preserves its name. The solver orients each face relative to its
tetrahedron. Build shared faces with conformal CAD
operations such as ``BooleanFragments``. A premeshed ``.msh`` can be imported
by omitting ``DGTDMesh``. Select a ``.geo`` input to change mesh controls.

For a coupled model the bounding faces have to lie on the host lattice.
See :ref:`dgtd-subgrid-box` for the interface tags and clearance and
:ref:`dgtd-args-gmsh` for the argument definitions.

.. _dgtd-step:

Meshing a STEP assembly in DGTD
-------------------------------

Use ``g.STEPGeometry`` inside a ``DGTDDomain`` or ``SubGridDGTD`` with explicit
bounding corners. The STEP reader resolves instance names, locations and
material assignments using the STEPtoVoxel toolbox. It passes placed CAD
shapes directly to OpenCASCADE in Gmsh. No tessellation, voxel grid or
intermediate STL is required. The output is a conforming tetrahedral mesh
in 3D or a triangular mesh of a section in TM and TE.

Install the STEP reader with ``python -m pip install "gprMax[step]"``.
In a source checkout use ``python -m pip install -e ".[step]"``.
The STEP reader and Gmsh run in
separate processes so that their OpenCASCADE libraries can coexist.

Placement, material priorities and boundaries
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

To discover the names in an unfamiliar file, run

.. code-block:: python

   for part in g.STEPGeometry.inspect("assembly.step"):
       print(part["name"], part["bounds_m"], part["marker"])

Inspection reads only the STEP assembly. Each record includes approximate
bounds in the original CAD frame, the occurrence path, its 3 by 4 placement
matrix (translation in millimetres), the source of the name and its
confidence. Check the assignments against the CAD model before meshing.

* Call ``region.add(g.STEPGeometry(...))`` once for each assembly or
  placement. Each instance can use a different file, placement and
  assignment table. Keep one cache directory and, in 2D, one global
  section coordinate for the mesh. The assembled solids are fragmented
  together so their shared faces conform. Repeated placements have
  separate entries in the STEP preview report.
* The reader normalizes STEP file units to millimetres. Set
  ``rotate_deg=(rx, ry, rz)`` for rotations around the CAD origin in
  ``rotate_order="xyz"`` order. Any permutation of these axes is valid.
  Set ``rotate_about="bbox"`` for the global assembly bounding-box centre.
  Apply the final translation with ``origin`` in global metres. All
  included shapes must fit inside the DG region.
* Use the STEPtoVoxel assignment CSV, including excluded rows, or a dictionary
  mapping **every** unique component name to a material ID or ``None``.
  Names use the toolbox's identifier normalization. Parts identified only
  through a file-order guess are rejected. The highest CSV priority wins
  at a volume overlap. Dictionary entries are applied in insertion order.
  STEP parts overlay native DG solids, which can supply a background layer.
* Complete scalar material entries in the CSV supply missing material
  definitions. Explicit definitions in the model take precedence. For a
  dictionary, declare the material or surface law yourself unless the name
  is built in. Free space fills unassigned regions.
* ``pec``, ``pmc`` and declared opaque impedance walls exclude the metal
  interior. The default preserves thickness. To collapse a plate onto one
  planar extremal face, pass for example
  ``sheet_faces={"PATCH": "z-", "GROUND": "z+"}``. The face is selected
  after rotation. Check that the intended electrical contact remains.
  A sheet can still produce very short edges near a feed. Compare the
  reported time steps as well as element counts.
* Keep port, source and receiver markers excluded in the assignments.
  Their bounds, bounding-box centres and identifiable normal axes are
  available in the report. Add the drive, termination and measurements
  explicitly.

Sections and repeated runs
^^^^^^^^^^^^^^^^^^^^^^^^^^

For a planar model, set one upper extent to infinity. Set ``section`` to
the global cut coordinate in metres along that axis. The solver extrudes
the resulting cross section uniformly along the invariant axis. Avoid
tangential cuts and coincident part boundaries. Omit ``section`` in 3D.

Use ``cache_dir`` to share identical meshes among jobs. The cache key
includes the STEP bytes, resolved assignments, placement, mesh controls,
refinement targets, meshing code and installed CAD package versions.
The solver recomputes its operators and time step after a cache hit.
Each archive contains numeric and string arrays plus the Gmsh file.
Leave ``cache_dir`` unset to disable the cache. Keep the STEP declaration
when changing mesh sizing or using adaptive refinement.

Soil and surface geometry
=========================

.. _dgtd-terrain:

Building soil, surface water and grass
--------------------------------------

A ground model has two parts. The **geometry** describes where the surface
and buried objects are. The **material law** describes how the electric
field responds in each part. The same shape filled with wetter soil can
produce a different travel time and a weaker echo because the material
stores and dissipates more electrical energy.

For a first model, start with a flat ``Box`` and one measured material.
Use a variable soil when the question involves changes in moisture,
surface texture or clutter. A random realization is a synthetic scenario.
A measured site needs measured parameters and a comparison against data.

Choosing soil materials
^^^^^^^^^^^^^^^^^^^^^^^

Use ``SoilPeplinski`` to assign a range of water fractions to a
``FractalBox``.

The material selection can also use ``MaterialList`` for a supplied
collection of media, ``MaterialRange`` for a range of bulk properties
or ``MaterialCrim`` for a mixture with a dispersive component. Use a
single material ID and ``n_materials=1`` to vary only the surface.

The generator builds a smooth spatial pattern from random numbers by
weighting the Fourier components with a power law. The exponent
``frac_dim`` changes the balance of large and small features. The positive
weights change how stretched these features are in each direction.
Neighbouring elements usually have similar moisture. Each triangle or
tetrahedron samples this pattern at its centre and gets one bulk law.
The bin boundaries follow the elements. The soil surface itself is fitted
by Gmsh.

Shape the surface
^^^^^^^^^^^^^^^^^

Use ``AddSurfaceRoughness``, ``AddSurfaceWater`` and ``AddGrass`` on the
same face of a ``FractalBox``.

* Roughness uses a separate random height pattern on one complete box
  face. The limits give absolute coordinates in metres. In 3D a
  triangulated surface joins the height samples. In 2D they form a
  broken line.
* The water level is an absolute coordinate within the roughness limits.
  Water fills depressions up to this level. Exposed high points remain dry.
* Each blade is a flat tapered inclusion extending into the soil. In 3D
  its horizontal orientation is chosen from the grass seed. The grass
  limits give absolute tip coordinates. With a flat surface at 10 cm,
  tips at 12.7 to 15.2 cm give blades 2.7 to 5.2 cm tall. Sites where
  the ground exceeds the maximum tip height are excluded. The roots
  extend up to one quarter of the blade height below it. In 2D each
  blade extends along the invariant axis. The built-in grass and water
  materials each have a Debye relaxation. Grass requires the positive
  side of the box.
* Keep the seeds and ``terrain_intervals`` fixed when refining the DG
  mesh. The default is eight roughness intervals per active direction
  and twice as many intervals in the moisture pattern. A new seed changes
  the arrangement. The DGTD and Yee generators use independent sampling,
  so matching seeds across solvers do not imply identical ground.
* Thin blades and small slivers left by water can control the stable time
  step and mesh cost. Inspect the geometry before a long simulation.
  In a subgrid, keep heterogeneous terrain clear of the coupling shell.
  See :ref:`dgtd-layers` for flat layers crossing that shell.

Illumination of a layered model
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

On CPU, CUDA and Metal, an axial ``PlaneWave`` can cross several parallel
layers normal to the propagation direction. For example, with ``axis="x"``,
use planes of constant x. Both sides of the total-field box must
agree on the same one-dimensional profile. A buried target or an irregular
surface can be entirely inside the box. Keep injection faces outside PML.
For an oblique wave use a single isotropic background and specify its
``material_id``.

The waveform specifies the incoming electric amplitude at the upstream
end. The first and last media extend away from the box. For lossy,
dispersive or layered illumination the solver evaluates the complex
impedance and propagation constant of each material, including its
electric poles. A reflection recursion accounts for multiple echoes.
An exponentially windowed inverse transform produces electric and
magnetic time histories at the mesh cuts. These are interpolated at each
field stage with the local first-arrival delay. This stores two histories
per distinct projected depth. A gated source must span at least one
waveform interval. Reduce the time step to check convergence for short
pulses. Incident-flux, scattering-width and RCS normalizations require
a uniform lossless reference medium.

Distinguishing objects made of one material
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Give a bulk solid a ``tag``, for example
``g.Box(p1=lo, p2=hi, material_id="sand", tag="sample")``.
Use names distinct from the material and wall IDs. In 3D the physical
volume name identifies the object, and the ``materials`` mapping gives its
material. In 2D the ``tri_tag`` and ``tri_tag_names`` datasets distinguish
objects that share a ``tri_group``. The preview also includes ``TagID``.
Use tags on filled volumes with one bulk material. Use the physical
surface groups to distinguish walls.

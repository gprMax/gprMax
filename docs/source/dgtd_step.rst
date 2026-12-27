.. _dgtd-step:

Meshing a STEP assembly in DGTD
===============================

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

A first preview
---------------

From the repository root, run one of the following commands.

.. code-block:: bash

   python examples/dgtd/step_assembly/dgtd_step.py --output patch
   python examples/dgtd/step_assembly/dgtd_step.py --sheets --output thin
   python examples/dgtd/step_assembly/dgtd_step.py --coupled --mode TE --output section

The example uses ``PROBE_FED.stp`` and ``materials.csv`` from
``gprMax/toolboxes/STEPtoVoxel/examples/patch_antenna``. Its materials are
illustrative. To build the complete antenna in a standalone air box use

.. code-block:: python

   from pathlib import Path
   import gprMax as g

   folder = Path("gprMax/toolboxes/STEPtoVoxel/examples/patch_antenna")
   scene = g.Scene()
   scene.add(g.TimeWindow(iterations=2))
   region = g.DGTDDomain((0.020, 0.020, 0.020), (0.044, 0.044, 0.028))
   region.add(g.STEPGeometry(
       folder / "PROBE_FED.stp", folder / "materials.csv",
       origin=(0.032, 0.032, 0.024), cache_dir=".mesh-cache",
   ))
   region.add(g.DGTDMesh(max_frequency=12e9, max_size=0.002, geometry_order=2))
   region.add(g.DGTDSolver(field_order=2, time_integrator="rk4"))
   scene.add(region)
   g.run(scenes=[scene], outputfile=Path("patch"), geometry_only=True)

Open ``patch.dgtd.vtkhdf`` in ParaView to check the placement in metres.
``patch.dgtd.msh`` contains the named physical groups and placed coordinates
in millimetres. To reuse this fixed mesh with ``GmshGeometry`` use
``length_scale=1e-3`` and leave its origin at zero. Supply the material
definitions separately and use the same exterior boundary conditions.

Inspect ``patch.dgtd.step.json`` before a long run. It records the part IDs,
material priorities, bounds, marker positions, CAD area or volume by
material, element count and smallest Gmsh Jacobian determinant in SI units.
``min_det_jac_element`` is a Gmsh tag. ``limiting_cell_index`` indexes the
solver's element array from zero. These can identify different cells.
``integration_dt_s`` is the selected fine step. In a subgrid, multiply
``substeps_per_half_step`` by two to obtain the fine steps per Yee period.
Time-domain output includes ``step_assembly`` (JSON) and ``step_cache_hit``
on the ``/dgtd`` group.

Placement, material priorities and boundaries
---------------------------------------------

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
  available in the report. For the example, ``port1`` is centred at
  (32, 34, 21.457) mm. Add the drive, termination and measurements
  explicitly. A geometry preview alone cannot establish antenna impedance
  or radiation performance.

Sections and repeated runs
--------------------------

For a planar model use a single infinite upper extent and set ``section``
to the global cut coordinate in metres along that axis. For instance, use
z = 0.023746 m in this example to cut the substrate and coax. The patch
and ground are outside that plane. The solver assumes the resulting cross
section extends uniformly along z. Avoid tangential cuts and coincident
part boundaries. Omit ``section`` in 3D.

Use ``cache_dir`` to share identical meshes among jobs. The cache key
includes the STEP bytes, resolved assignments, placement, mesh controls,
refinement targets, meshing code and installed CAD package versions.
The solver recomputes its operators and time step after a cache hit.
Each archive contains numeric and string arrays plus the Gmsh file.
Leave ``cache_dir`` unset to disable the cache. Keep the STEP declaration
when changing mesh sizing or using adaptive refinement.

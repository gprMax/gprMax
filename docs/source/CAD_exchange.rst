*************************
STEP, BRep and STL files
*************************

Reading an assembly
===================

A STEP drawing stores geometry in a hierarchy of occurrences. The reader
applies each occurrence's placement once, converts lengths to metres
and returns a ``cad.Assembly``. The same reader supplies the command-line
voxelizer and both solvers.

The repository includes a probe-fed patch with six material components
and a reference face named ``port1``. From the repository root, inspect
the names and assign the materials in the accompanying CSV file.

.. code-block:: python

   from pathlib import Path
   from gprMax import cad

   folder = Path("examples/cad/patch_antenna")
   model = cad.read_step(folder / "PROBE_FED.stp")
   for row in model.inspect():
       print(row["name"], row["bounds_m"], row["marker"])
   antenna = model.assigned(folder / "materials.csv")

Each row gives the current bounds in metres. The STEP metadata records
the occurrence path, product name, name source and confidence. The
translation column of ``occurrence_transform_mm`` uses millimetres and
describes the original file placement. Use ``bounds_m`` to inspect
the position after further transformations.

For a different drawing, start with the command-line inspector.
Here ``fixture.step`` stands for your own filename.

.. code-block:: console

   python -m gprMax.cad inspect fixture.step
   python -m gprMax.cad prepare fixture.step materials.csv

The inspector lists solids, surfaces, curves and points. For each part,
``lower`` gives the lower corner of its bounding box and ``size`` gives
the three side lengths in metres. Use these values to check the placement
of the model and its markers before voxelization.

The second command writes a proposed assignment table. Check the
component names, edit the material fields and retain a row for every
excluded part. Give the path to ``cad.read_step`` with ``materials=``
to read and assign in one call. The table can also drive a
:doc:`voxel conversion <CAD_voxelization>`.

Assigning materials
===================

An alternative is a dictionary with an entry for every occurrence.
This example places the two conducting sheets on the faces nearest
the substrate. Use the physical metal thickness instead by omitting
``sheet_faces``.

.. code-block:: python

   materials = {
       "SUB": "substrate", "DIE": "coax_dielectric",
       "GROUND": "pec", "PATCH": "pec", "OUTER": "pec", "INNER": "pec",
       "port1": None,
   }
   sheets = model.assigned(materials, sheet_faces={"PATCH": "z-", "GROUND": "z+"})

The highest CSV priority wins at an overlap. For equal priorities the
first occurrence in the drawing wins. For a dictionary, the later entry
wins. A value of ``None`` excludes an occurrence. When using a dictionary,
declare each custom material in the simulation. A CSV file can provide
the four scalar properties of a missing material. An explicit scene
definition takes precedence over those properties.

``sheet_faces`` selects a planar extremal face in the current coordinates.
To select the face in the original frame, assign first and rotate the
result. To select it relative to the global axes after rotation, rotate
the assembly first and call ``assigned`` on the rotated copy. Check
electrical contact at the edges of collapsed metal layers.

Names and reference geometry
=============================

Repeated names acquire distinct identifiers. Use the identifiers printed
by ``inspect``. When names are incomplete, check the occurrence paths,
bounds and name confidence against the drawing. The fitted assembly
import rejects a name inferred solely from representation order.

A source, receiver or port marker records a position, line or reference
face. Keep these markers excluded from material assignments and define
the excitation and monitors explicitly. ``model["port1"].bounds`` gives
the reference face bounds in metres. All markers follow
:doc:`assembly transformations <CAD_placement>`.

Writing and reading files
==========================

The following files use the same placed geometry. Choose fresh output
paths. STEP preserves the assembly names. A BRep file stores one exact
OpenCASCADE shape in millimetres. STL represents a faceted surface.
State the STL unit when sharing the file, since STL does not encode it.

.. code-block:: python

   from gprMax import cad

   block = cad.Box((-0.004, -0.003, 0), (0.004, 0.003, 0.002))
   assembly = cad.Assembly().add(block, name="base")
   assembly.write_step("fixture.step")
   block.write_brep("base.brep")
   block.write_stl("base.stl", unit="mm")

   imported = cad.read_step("fixture.step", materials={"base": "pec"})
   exact = cad.read_brep("base.brep")
   faceted = cad.read_stl("base.stl", unit="mm")

The exporters leave simulation settings and electromagnetic material
definitions in the Python model or assignment table. Use a closed,
manifold STL when a solid is required. The supported STL units are
``"m"``, ``"mm"`` and ``"um"``.

Geometry from a CST project
===========================

The CST toolbox reads the modelling history and uses the CAD library
to build the active shapes. ``read_geometry`` lets you inspect them
without starting an electromagnetic simulation.

.. code-block:: python

   from gprMax.toolboxes.cst import read_geometry

   project = read_geometry("antenna.cst")
   model = project.as_assembly()
   print(model.inspect())
   cells = model.voxelize(0.0005)

The assembly contains the active solids after the CST overlap rules have
been applied. Its material IDs are CST names. Check ``project.material_issues``
and assign the materials for the target solver. For a direct CST run and
the supported history commands, see :doc:`inc_CST`.

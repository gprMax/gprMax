************
CAD examples
************

Download any of the first ten Python scripts and run it in a directory
where you can write files. Each script runs from top to bottom. It
builds the model, checks the geometry and saves a PNG next to the script. For example, run

.. code-block:: console

   python boolean_operations.py

Install ``gprMax[cad]`` as described in :doc:`CAD`. The previews use
Matplotlib and, if available, PyVista for lighting. All coordinates are
in metres. The scripts define ``mm = 1e-3`` to express dimensions in
millimetres. The probe-fed patch also needs the linked STEP file and CSV.

For examples that continue through the field solve, see the
:ref:`bent-wire loop <dgtd-bent-loop>` and the
:ref:`microstrip-fed SIW slot <dgtd-siw-slot>`.
Each has a downloadable Python script, a CAD view and DGTD results.

.. contents:: Models
   :local:
   :depth: 1

Combining and cutting solids
============================

Fuse a cylindrical boss to a plate, then drill through both solids. The
secondary slot is the intersection of a box with the plate. The volume check
accounts for the overlap between the boss and the plate.

.. figure:: ../../examples/cad/boolean_operations/boolean_operations.png
   :width: 75%
   :alt: A raised boss, a through bore and a slot in one conducting plate.

:download:`Download boolean_operations.py <../../examples/cad/boolean_operations/boolean_operations.py>`

.. literalinclude:: ../../examples/cad/boolean_operations/boolean_operations.py
   :language: python

Extruding a planar sketch
=========================

Draw the contour in local coordinates. A second closed sketch cuts a slot
from the first profile. Extruding this face preserves the slot along the
full thickness.

.. figure:: ../../examples/cad/sketch_and_extrude/sketch_and_extrude.png
   :width: 75%
   :alt: Two semicircles and two straight edges form the profile of a slotted lug.

:download:`Download sketch_and_extrude.py <../../examples/cad/sketch_and_extrude/sketch_and_extrude.py>`

.. literalinclude:: ../../examples/cad/sketch_and_extrude/sketch_and_extrude.py
   :language: python

Parametric flange
=================

Rotate one drill around the global z axis to place a circular pattern of
through holes. Change ``count`` near the top of the script to vary the
pattern. The analytical volume check assumes that the holes remain disjoint.

.. figure:: ../../examples/cad/parametric_flange/parametric_flange.png
   :width: 75%
   :alt: Eight holes share a 36 mm bolt circle around a 20 mm aperture.

:download:`Download parametric_flange.py <../../examples/cad/parametric_flange/parametric_flange.py>`

.. literalinclude:: ../../examples/cad/parametric_flange/parametric_flange.py
   :language: python

Hollow rectangular waveguide
============================

Extend the cutting box slightly past both ends of the outer conductor. The
code checks the wall volume analytically. The channel is empty so a solver
can fill it with the background medium.

.. figure:: ../../examples/cad/hollow_waveguide/hollow_waveguide.png
   :width: 75%
   :alt: The 22.86 × 10.16 mm air channel passes through both end faces.

:download:`Download hollow_waveguide.py <../../examples/cad/hollow_waveguide/hollow_waveguide.py>`

.. literalinclude:: ../../examples/cad/hollow_waveguide/hollow_waveguide.py
   :language: python

Waveguide elbow
===============

Make a rectangular profile with an inner contour in the xz plane. Revolve it
about the global z axis. The volume should equal the metal area of the
profile times the length of the circular centreline.

.. figure:: ../../examples/cad/curved_waveguide/curved_waveguide.png
   :width: 75%
   :alt: A rectangular annulus follows a 90° bend with a 28 mm centreline radius.

:download:`Download curved_waveguide.py <../../examples/cad/curved_waveguide/curved_waveguide.py>`

.. literalinclude:: ../../examples/cad/curved_waveguide/curved_waveguide.py
   :language: python

Coaxial connector
=================

Use the inner radius of each sleeve to fit it around the preceding part. The
dielectric extends beyond the outer conductor and the centre pin protrudes
beyond both sleeves. The name ``ptfe`` is a material identifier for a solver
scene.

.. figure:: ../../examples/cad/coaxial_connector/coaxial_connector.png
   :width: 75%
   :alt: Concentric cylinders distinguish the pin, dielectric and outer conductor.

:download:`Download coaxial_connector.py <../../examples/cad/coaxial_connector/coaxial_connector.py>`

.. literalinclude:: ../../examples/cad/coaxial_connector/coaxial_connector.py
   :language: python

Helical antenna
===============

A circular profile lies in a local working plane normal to the starting
tangent. Sweep that disk along a spline through the helix coordinates. The
script compares the CAD volume with the circular area times the analytic
helix length. No excitation is applied.

.. figure:: ../../examples/cad/helical_antenna/helical_antenna.png
   :width: 75%
   :alt: A 1.6 mm round wire follows a four-turn helix with a 10 mm pitch.

:download:`Download helical_antenna.py <../../examples/cad/helical_antenna/helical_antenna.py>`

.. literalinclude:: ../../examples/cad/helical_antenna/helical_antenna.py
   :language: python

Pyramidal horn
==============

Loft two rectangular sections and remove a second loft for the air channel.
The thickness is measured in the transverse directions. The cutting loft
extends beyond both ends along the original taper. The result has open end
faces and one connected conducting wall.

.. figure:: ../../examples/cad/horn_antenna/horn_antenna.png
   :width: 75%
   :alt: The clear aperture expands from 22 × 10 mm to 52 × 34 mm over 50 mm.

:download:`Download horn_antenna.py <../../examples/cad/horn_antenna/horn_antenna.py>`

.. literalinclude:: ../../examples/cad/horn_antenna/horn_antenna.py
   :language: python

Four-element patch array
========================

Translate one finite-thickness conducting patch to four centres at a 22 mm
pitch. The origin lies at the centre of the upper substrate face. Each
conductor and the substrate retain a separate name. Define the dielectric
``board`` in a scene before solving. The example only builds the layout.

.. figure:: ../../examples/cad/microstrip_patch_array/microstrip_patch_array.png
   :width: 75%
   :alt: Four 14 × 12 mm patches share a substrate and a ground plane.

:download:`Download microstrip_patch_array.py <../../examples/cad/microstrip_patch_array/microstrip_patch_array.py>`

.. literalinclude:: ../../examples/cad/microstrip_patch_array/microstrip_patch_array.py
   :language: python

STEP round trip
===============

Write an assembly to a temporary STEP file, read the two names back and
assign materials. Apply the same rotation to both parts, then translate them
in global coordinates. The script checks the placed geometry and voxelizes
it directly. The temporary STEP file is removed when the example finishes.

.. figure:: ../../examples/cad/step_import_export/step_import_export.png
   :width: 75%
   :alt: Two named components retain a shared pivot under rotation and translation.

:download:`Download step_import_export.py <../../examples/cad/step_import_export/step_import_export.py>`

.. literalinclude:: ../../examples/cad/step_import_export/step_import_export.py
   :language: python

Probe-fed patch from a STEP drawing
===================================

The :doc:`voxelization example <CAD_voxelization>` starts with a complete
antenna assembly. Run the Python example once to create the HDF5 geometry
and the JSON material database. The second command reads those files
through the text interface. Run these commands from the repository root.
For individual downloads, omit the directory prefix.

.. code-block:: console

   python examples/cad/patch_antenna/patch_antenna_geometry.py
   python -m gprMax examples/cad/patch_antenna/patch_antenna_geometry.in --geometry-only

.. figure:: ../../examples/cad/patch_antenna/probe_fed_70um_views.png
   :width: 95%
   :alt: Material components of the probe-fed patch seen from above and below.

   The 70 µm conversion shown from the radiating side and from the coaxial feed.

Save these three files in the same directory.

* :download:`patch_antenna_geometry.py <../../examples/cad/patch_antenna/patch_antenna_geometry.py>`
* :download:`PROBE_FED.stp <../../examples/cad/patch_antenna/PROBE_FED.stp>`
* :download:`materials.csv <../../examples/cad/patch_antenna/materials.csv>`

To repeat the inspection with text input, download
:download:`patch_antenna_geometry.in <../../examples/cad/patch_antenna/patch_antenna_geometry.in>`.
To reproduce the figures, run
:download:`plot_patch_geometry.py <../../examples/cad/patch_antenna/plot_patch_geometry.py>`
with PyVista installed. The material properties are illustrative.
Check them against the physical antenna before running a field calculation.

.. literalinclude:: ../../examples/cad/patch_antenna/patch_antenna_geometry.py
   :language: python

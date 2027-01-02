Probe-fed patch antenna
=======================

``PROBE_FED.stp`` contains a patch, substrate, ground plane, coaxial feed
and a reference face named ``port1``. This example checks the placement of
the antenna and the grid representation of its feed. It builds geometry
only. The reference face marks the port and does not excite the model.

Install ``gprMax[cad]`` and run the Python script from the repository
root. For an individual download, keep ``patch_antenna_geometry.py``,
``PROBE_FED.stp`` and ``materials.csv`` in one folder and run the
script there.

.. code-block:: console

    python examples/cad/patch_antenna/patch_antenna_geometry.py

The script converts the assembly to 70 µm cells, adds ten cells of space
on each side and imports the result into an FDTD domain. The import reads
the lower corner from ``output/geometry.h5``. The antenna and port therefore
keep their original CAD coordinates. The script prints the exact centre of
``port1`` and the nearest plane on the Yee grid.

To inspect the same result with the text interface, run

.. code-block:: console

    python -m gprMax examples/cad/patch_antenna/patch_antenna_geometry.in --geometry-only

Keep ``output/materials.json`` beside ``output/geometry.h5``. The material
values in ``materials.csv`` illustrate the conversion. Check them against
the actual substrate, coaxial fill and conductors before running a field
calculation. Repeating the conversion preserves edits to the database if
the material keys have stayed the same.

With PyVista installed, the conversion also produces ``geometry.vti`` and
``reference_geometry_cad.vtp`` in ``output/``. Open the reference file
with either the VTI file or ``probe_fed_70um_gprmax_geometry.vtkhdf`` in
ParaView. Both use the same world coordinates. To reproduce the figures, run

.. code-block:: console

    python examples/cad/patch_antenna/plot_patch_geometry.py

.. image:: probe_fed_70um_views.png
   :alt: Top and feed sides of the voxelized patch.

.. image:: probe_fed_gprmax_reference_overlay.png
   :alt: The port reference superimposed on the imported Yee grid.

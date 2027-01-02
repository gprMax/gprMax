Voxelizing a STEP assembly
==========================

Install the optional CAD tools with ``python -m pip install "gprMax[cad]"``.
From a directory containing a STEP file, inspect its components, prepare
a material table and convert the model to 0.25 mm cells.

.. code-block:: console

    python -m gprMax.cad inspect fixture.step
    python -m gprMax.cad prepare fixture.step materials.csv

Review the material names, priorities and any parts to exclude. Then run

.. code-block:: console

    python -m gprMax.cad voxelize fixture.step materials.csv output --resolution 0.00025

The resulting ``geometry.h5`` stores the lower corner of the grid in
metres. ``GeometryObjectsRead`` uses this position when you omit ``p1``.
Keep ``materials.json`` with the geometry and check its electromagnetic
properties before using it in a simulation.

See the `voxelization guide <../../../docs/source/CAD_voxelization.rst>`_
for the Python interface, rotations, sampling and file formats. The
`probe-fed patch <../../../examples/cad/patch_antenna/README.rst>`_
includes a STEP drawing, a material table and a runnable example.

The converter incorporates work from Mahdee Abir's
`STEP-to-gprMax <https://github.com/mahdeeabir1710/STEP-to-gprMax>`_
project at the University of Edinburgh. The
`original MIT notice <../third_party/STEP-to-gprMax-LICENSE.txt>`_
applies to that contribution. The slicing method also draws on
Christian Pederkoff's `stl-to-voxel <https://github.com/cpederkoff/stl-to-voxel>`_.

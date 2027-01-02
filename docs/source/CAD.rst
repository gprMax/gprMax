**************
CAD user guide
**************

gprMax has a lightweight geometry library for everyday models. You can
build a layered soil profile, for example, with a few boxes and cylinders
from the standard installation.

For more complex designs, the optional ``gprMax.cad`` package uses
OpenCASCADE. You can sketch a profile, sweep it around a bend, cut holes
in a plate or import an antenna assembly from STEP. You can inspect and
edit the geometry and export it without running a simulation.

Both solvers accept the same CAD model. FDTD samples the geometry on
the Yee grid. DGTD fits a mesh to its boundaries.

Installing the CAD tools
========================

For a source checkout, run the following command at the repository root.

.. code-block:: console

   python -m pip install -e ".[cad]"

For a package installation, use ``python -m pip install "gprMax[cad]"``.
For DGTD meshing as well, select ``[cad,dgtd]``. The ``[cst]`` extra
includes both dependencies.

A first part
============

This example drills a 4 mm hole through the centre of a 2 mm plate.
The cutting cylinder extends 1 mm past each face. The plate straddles
all three coordinate planes. Coordinates and lengths are in metres,
and angles are in degrees.

.. code-block:: python

   from gprMax import cad

   plate = cad.Box((-0.015, -0.010, -0.001), (0.015, 0.010, 0.001),
                   material_id="pec")
   drill = cad.Cylinder((0, 0, -0.002), (0, 0, 0.002), radius=0.002)
   part = plate.subtract(drill)
   print(part.bounds)
   print(part.volume * 1e9, "mm³")
   part.show().figure.savefig("plate.png")
   part.write_step("plate.step")

The volume is approximately 1174.87 mm³. The hole is empty, so the
surrounding medium fills it in a simulation. Choose an unused name when
writing a CAD file.

Where to start
==============

* For a new design, begin with :doc:`CAD_modelling` and :doc:`CAD_placement`.
* For an existing drawing, see :doc:`CAD_exchange`. The STEP reader
  preserves the locations of the components, including negative coordinates.
* To simulate a design, see :doc:`CAD_solvers`. To save a reusable
  cell array for FDTD, see :doc:`CAD_voxelization`.
* Download the scripts in :doc:`CAD_examples` or look up the arguments
  in :doc:`CAD_API_reference`.

.. toctree::
   :maxdepth: 2

   CAD_modelling
   CAD_placement
   CAD_exchange
   CAD_voxelization
   CAD_solvers
   CAD_examples
   CAD_API_reference

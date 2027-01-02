******************
Walls and symmetry
******************

Choose a wall law for each surface that truncates the electromagnetic
domain. For an open exterior, see :doc:`DGTD_PML`. A surface shared with
a Yee grid follows the :ref:`coupling rules <dgtd-subgrid-box>`.

Perfect conductors
==================

Use ``material_id="pec"`` to set the tangential electric field to zero or
``material_id="pmc"`` to set the tangential magnetic field to zero.
A solid with either ID excludes its interior from the field mesh.
A ``Plate`` with a wall ID imposes the law on both sides. For an interior
current sheet, use a :ref:`tagged plate <dgtd-args-sheet>`.

For a Gmsh import, map physical surface names through ``boundaries``.
Check the wall labels and the outer faces in a :ref:`mesh preview
<dgtd-first-mesh>` before solving.

Impedance walls
===============

Declare a ``SurfaceImpedance``, then use its ID as the wall material.
Choose the fit band to include the source spectrum. The
:doc:`impedance_surfaces` guide explains the available laws and the
:ref:`planar guide <dgtd-impedance2d>` covers edge conditions in 2D.
See :ref:`dgtd-args-material` for bulk conductivity.

Symmetry planes
===============

A symmetry cut needs the same field parity in the geometry and the drive.
For the :ref:`volume-fed dipole <dgtd-line-validation>`, an electric
symmetry plane at the centre of the gap halves the voltage at unchanged
current. The half model uses 25 Ω for a 50 Ω full dipole.

.. code-block:: python

   domain.add(g.SymmetryBoundary(face="z0", type="pec"))
   domain.add(g.PMLThickness(thickness_m=(0.012, 0.012, 0, 0.012, 0.012, 0.012)))

The zero in the third position keeps the symmetry face free of PML.
For a reduced NTFF surface see :ref:`dgtd-ntff-symmetry`.
For the flux equations see :ref:`dgtd-interior-flux`.

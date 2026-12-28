Matched ports at a dielectric contact
=====================================

Use gprMax with Gmsh and h5py. Run from the directory containing
``examples/``. The `model <matched_contact.py>`_ uses the same geometry
for both solvers and changes the position of the input plane.

.. code-block:: console

   python -m examples.features.eigenmode_ports.matched_contact.matched_contact --output matched_contact

The input port touches a dielectric in a parallel-plate guide. Compare a
cut with 3 mm of air behind it to one at the exterior boundary. Both
should see the step from relative permittivity 4 to air 24 mm downstream.
The output port lies on the exterior face in both cases. The two
matched ports provide their own terminations. The domain has no PML.
At 1.5 GHz the expected reflection magnitude is 1/3 and the reflected
and transmitted powers should sum to one. Both ports use automatic
anchors and tracking. The band contains only 1.5 GHz, so there is
no interval for the default midpoint refinement to subdivide.
The reference runs gave reflection magnitudes of 0.331842 for FDTD
and 0.333332 for DGTD at both cuts. The power sum was 0.997021 for
FDTD and above 0.999997 for DGTD. The script prints the comparison and
writes four HDF5 files to ``matched_contact/``.

The `FDTD hash input <matched_contact.in>`_ reproduces the 3 mm case.
Use double precision to compare it with the Python run. The Python
script also runs the exterior cut and both DGTD cases.

The HDF5 filenames end in ``_3mm`` and ``_0mm``. Compare these two rows
within one solver first. Moving the air behind a matched input should
leave the measured reflection unchanged. The mode points into the
dielectric in both configurations.

Read ``eigenmode_ports/port1/S`` for reflection and
``eigenmode_ports/port2/S`` for transmission. The script checks
``power_wave_valid_S`` on both ports before reporting a power balance.
Try replacing the dielectric with air and check that reflection drops
toward zero. The printed analytical row assumes the original material.

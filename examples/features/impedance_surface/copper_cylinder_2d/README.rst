A-scan above a buried copper cylinder
======================================

Launch a 1 GHz Ricker pulse in air and record the response 100 mm away.
The transmitter and receiver sit 40 mm above conductive soil. The copper
cylinder has a 20 mm radius, with its axis 75 mm below the interface.
The model is invariant along z. The copper fit covers 0.1–3 GHz.

Run the two polarizations
-------------------------

Run from the directory containing ``examples/``. Both solves use the
CPU by default. Append ``--gpu 0`` or ``--metal`` to the solver commands
to select an accelerator.

.. code-block:: console

   python examples/features/impedance_surface/copper_cylinder_2d/copper_cylinder_2d.py --mode TM
   python examples/features/impedance_surface/copper_cylinder_2d/copper_cylinder_2d.py --mode TE
   python examples/features/impedance_surface/copper_cylinder_2d/plot_results.py

Open ``results/copper_cylinder_2d/traces.png``. For TM, the electric dipole
excites the axial electric field in ``copper_TM.h5`` at ``rxs/rx1/Ez``.
For TE, the magnetic dipole excites the axial magnetic field in
``copper_TE.h5`` at ``rxs/rx1/Hz``.

.. image:: figures/traces.png
   :alt: Axial electric and magnetic A-scans over the same buried copper cylinder

Interpret the arrivals
----------------------

Both traces include the direct wave, ground reflection and scattered
field. Compare arrival times and pulse shapes across polarizations.
The field units and source types differ, so peak amplitudes cannot be
compared directly. The 2.5 mm Yee grid approximates the circular surface
with steps. Refine the grid to check how much that changes the echo.

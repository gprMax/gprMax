3. Feed a pyramidal horn and plot its far field
===============================================

A matched port drives the fundamental TE10-like mode of a rectangular
feed. A closed near-to-far-field surface in air surrounds the radiator.
Inspect the port profile before the more expensive 3D run.

Open ``horn_antenna.vtkhdf`` after the geometry preview. The matched
plane is at the back edge of the metal feed, x = 12 mm. The main grid's
PML ends at x = 8 mm, leaving a 4 mm air gap. The auxiliary guide carries
the launch behind the plane on its own grid.

With gprMax installed, run these commands from the directory containing
``examples/``. The files are written beside the scripts in this folder.

.. code-block:: console

   python -m examples.features.eigenmode_ports.example_3_antenna_and_farfield.horn_antenna --geometry-only
   python -m examples.features.eigenmode_ports.example_3_antenna_and_farfield.horn_antenna
   python -m examples.features.eigenmode_ports.example_3_antenna_and_farfield.plot_results

The plotter reads ``horn_antenna_sparameters.csv`` and ``horn_antenna.h5``.
Use ``horn_sparameters.png`` to check input reflection across 8–12 GHz.
The 101 uniform bins and four extra half-GHz points include all nine
frequencies used for the far field.

With ``matched=True`` and ``anchors="auto"``, the port tracks the mode
automatically. Midpoint refinement added 15 solves to the 10 initial
anchors in the reference run. Two low-frequency guards fell below
cutoff, leaving 23 propagating anchors for the source. All 105 measured
frequencies passed both validity checks, with S11 of −16.92 dB at 10 GHz.

At 10 GHz, compare the main lobe of ``horn_farfield_3d.png`` with the
two cuts in ``horn_principal_planes.png``. A small reflection tells you
how much power enters the device. The pattern tells you where it radiates.

If you change the horn, keep the integration surface closed and in
homogeneous air, clear of the absorbing layers.

3. Feed a pyramidal horn and plot its far field
===============================================

A matched port drives the fundamental TE10-like mode of a rectangular
feed. A closed near-to-far-field surface in air surrounds the radiator.
Inspect the port profile before the more expensive 3D run.

With gprMax installed, run these commands from the directory containing
``examples/``. The files are written beside the scripts in this folder.

.. code-block:: console

   python -m examples.features.eigenmode_ports.example_3_antenna_and_farfield.horn_antenna --geometry-only
   python -m examples.features.eigenmode_ports.example_3_antenna_and_farfield.horn_antenna
   python -m examples.features.eigenmode_ports.example_3_antenna_and_farfield.plot_results

The plotter reads ``horn_antenna_sparameters.csv`` and ``horn_antenna.h5``.
Use ``horn_sparameters.png`` to check input reflection across 8–12 GHz.
In the reference run refinement expanded 10 initial anchors to 25.
Two low-frequency guards fell below cutoff, leaving 23 propagating
anchors for the source. All 105 measurement frequencies passed the
power-wave checks, with S11 of −16.92 dB at 10 GHz.

At 10 GHz, compare the main lobe of ``horn_farfield_3d.png`` with the
two cuts in ``horn_principal_planes.png``. A small reflection tells you
how much power enters the device. The pattern tells you where it radiates.

If you change the horn, keep the integration surface closed and in
homogeneous air, clear of the absorbing layers.

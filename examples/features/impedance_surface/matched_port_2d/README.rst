Measure loss between two matched ports
======================================

Launch a broadband pulse into an 80 mm air-filled guide. The walls start
at port 1 and end at port 2. Set ``matched=True`` on each port. gprMax
continues the device-side cross-section into two auxiliary guides, sets
up their absorbing terminations and launches the pulse in the first one.
Only air occupies the 12 mm between each port and the main grid's PML.

Run the comparison
------------------

With gprMax installed, run these commands from the directory containing
``examples/``. They solve four TM models on the CPU and write
``results/matched_port_2d/traces.png``.

.. code-block:: console

   python examples/features/impedance_surface/matched_port_2d/matched_port_2d.py
   python examples/features/impedance_surface/matched_port_2d/plot_results.py

.. image:: figures/traces.png
   :alt: Matched ports at the ends of the walls, with transmission and reflection from 18 to 26 GHz

Read the results
----------------

The plots show the fundamental mode at 17 frequencies from 18 to 26 GHz.
The table gives the insertion loss :math:`-20\log_{10}|S_{21}|` at 22 GHz
and the largest reflection :math:`20\log_{10}|S_{11}|` across the band
for the 1,200-step double-precision TM runs.

===================  =========  ====================  ==============
Wall                 Loss (dB)  Peak reflection (dB)  Port 1 anchors
===================  =========  ====================  ==============
PMC                  ≈ 0        −119.03               8
5 Ω                  0.2384     −82.67                19
10,000 S/m (Foster)  0.1402     −81.43                16
Copper               0.0018     −81.38                16
===================  =========  ====================  ==============

The perfect magnetic conductor (PMC) uses infinite surface resistance.
Its transmission differs from 0 dB by less than 0.00001 dB. The small
ripples in the reflection plot are sensitive to the time window and
anchor spacing. A PMC wall also changes the field pattern. Use the
finite-conductivity cases to compare losses in similar modes.

Inspect the model
-----------------

The port directions point into the device, ``+`` at x = 20 mm and
``-`` at x = 100 mm. Both windows cover the 16 mm opening plus 4 mm
inside each 5 mm thick wall. This keeps the lossy surfaces inside the
window's artificial PEC rim. The walls stop clear of all four PMLs.

The automatic pulse uses a 5 GHz transition on each side of the band.
Each port starts with eight automatic anchors. The default tracker checks
the interpolated fields at interval midpoints and adds anchors where
needed. The table shows the final count at port 1.

The 10,000 S/m model fits 12–36 GHz with a maximum relative impedance
error of 0.111%. This covers the pulse transitions and the outer anchors
at 13.91 and 30.11 GHz. At this time step the highest anchor evaluates
the fitted impedance at 30.61 GHz after the bilinear frequency mapping.
If you change the pulse or grid, check both the physical and mapped
anchor frequencies against the fit band.

In each HDF5 file, ``eigenmode_ports/port1/S`` holds reflection and
``eigenmode_ports/port2/S`` holds transmission for the port 1 drive.
The plotter checks both ``coefficient_valid_S`` and ``power_wave_valid_S``
and omits nonfinite values. Compare ``mode_tracking/requested_frequencies``
and ``mode_tracking/adaptive_frequencies`` under either port. The probe
halfway down the guide records ``rxs/rx1/Ez`` in TM and ``rxs/rx1/Hz`` in TE.

Other runs
----------

Pass ``--mode TE`` to both commands for the other polarization. The
plotter saves ``TE_traces.png``. To solve only one wall model, add
``--wall pmc``, ``--wall resistive``, ``--wall foster`` or ``--wall copper``
to the solver command. The plotter reads all files for the selected
polarization in its input directory. Use a separate directory when
comparing backends or simulation lengths.

.. code-block:: console

   python examples/features/impedance_surface/matched_port_2d/matched_port_2d.py --mode TE --wall foster --output-dir te_foster
   python examples/features/impedance_surface/matched_port_2d/plot_results.py te_foster --mode TE

Add ``--gpu 0`` or ``--metal`` to a solver command for CUDA or Apple Metal.

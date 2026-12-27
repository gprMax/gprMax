Drive a matched 2D guide
========================

Launch the fundamental mode at 22 GHz with
``EigenmodePort(..., matched=True)``. The port at x = 24 mm extends
the cross-section into an auxiliary guide. Keep the walls uniform across
the port plane. The receiver 12 mm downstream measures the arriving wave.

Run and plot
------------

Run from the directory containing ``examples/``. The first model uses
infinite surface resistance for a perfect magnetic conductor (PMC).
The second fits a four-pole Foster model for a conductor with conductivity
10,000 S/m. Append ``--gpu 0`` or ``--metal`` to either solver command to
select an accelerator.

.. code-block:: console

   python examples/features/impedance_surface/matched_port_2d/matched_port_2d.py --mode TM --wall pmc
   python examples/features/impedance_surface/matched_port_2d/matched_port_2d.py --mode TE --wall foster
   python examples/features/impedance_surface/matched_port_2d/plot_results.py

The plotter reads ``TM_pmc.h5`` and ``TE_foster.h5`` in
``results/matched_port_2d/`` and writes ``traces.png`` there.

.. image:: figures/traces.png
   :alt: Beginning of each 22 GHz receiver waveform with the measured port reflection

Check the port response
-----------------------

The plot shows the first 0.45 ns of ``rxs/rx1/Ez`` for TM and
``rxs/rx1/Hz`` for TE. The title reports S11 from the entire record.
A small magnitude means little of the launched mode returns to the feed.
The script checks ``coefficient_valid_S`` and ``power_wave_valid_S`` before
interpreting ``eigenmode_ports/port1/S`` as a power-wave ratio.
In the 1,200-step double-precision runs, the TM case with PMC walls
gave −74.25 dB and the TE case with Foster walls gave −74.24 dB.
Each port solves a single frequency, so automatic mode tracking has
no interval to refine.

For a constant 5 Ω resistance, run either polarization with
``--wall resistive``. Keep the polarization fixed when comparing walls.
The file name combines the mode and wall, for example ``TM_resistive.h5``.

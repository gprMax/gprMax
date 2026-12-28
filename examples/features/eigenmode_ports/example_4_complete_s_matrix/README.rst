4. Assemble the S matrix of a shielded microstrip
=================================================

A 2 mm gap interrupts a 4 mm strip on a 2 mm substrate with relative
permittivity 4. The PEC ground, side walls and lid form a 12 mm wide
shield. Both matched ports face the gap from the ends of the line at
x = 16 and 80 mm. The strip, substrate and shield stop exactly at these
planes. On the main grid, 8 mm of air separates each end from the PML.

With ``matched=True``, gprMax builds and couples a terminated guide at each
port. ``EigenmodeStudy`` reuses the geometry and modal solutions for two
broadband launches. It drives the dominant mode first at port 1 and then
at port 2 to obtain the two columns of the 2 × 2 matrix.

With gprMax installed, run these commands from the directory containing
``examples/``. The files are written beside the scripts in this folder.

.. code-block:: console

   python -m examples.features.eigenmode_ports.example_4_complete_s_matrix.complete_s_matrix
   python -m examples.features.eigenmode_ports.example_4_complete_s_matrix.plot_results

Open ``complete_s_matrix.png``. Compare S21 and S12 in both magnitude
and phase over 4–8 GHz. Reciprocity predicts agreement within numerical
error. With ``anchors="auto"`` and automatic tracking, each port started
with 15 anchors. Midpoint refinement added five. All 101 frequencies
passed the power-wave checks in both directions. At 6 GHz, S11 and S22
were −0.23 dB and S21 and S12 were −12.79 dB in the CPU run.

In ``complete_s_matrix_study.h5``, ``S`` is indexed by frequency,
destination and source. Use ``channel_ports``, ``channel_modes`` and
``power_wave_valid_S`` to select the corresponding valid entries.
Check power conservation by summing the squared magnitudes down
each column. Both sums stayed within 0.000032 of one across the band.

If the first case finished and the second was interrupted, rerun the
model with ``--restart 2`` and the same output stem. The Python model
defines both cases. ``modal_cases.csv`` accompanies the hash input.
For a preview, use the Python model with ``--geometry-only``. It omits
the study for that run. The hash input includes ``#study`` and needs a
field solve.

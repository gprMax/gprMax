4. Assemble the S matrix of a gapped microstrip
===============================================

A 2 mm gap interrupts a microstrip on a 2 mm substrate with relative
permittivity 4. ``EigenmodeStudy`` reuses the geometry and modal solutions
for two launches, driving the dominant mode first at port 1 and then
at port 2. Each launch fills one column of the 2 × 2 matrix.

With gprMax installed, run these commands from the directory containing
``examples/``. The files are written beside the scripts in this folder.

.. code-block:: console

   python -m examples.features.eigenmode_ports.example_4_complete_s_matrix.complete_s_matrix
   python -m examples.features.eigenmode_ports.example_4_complete_s_matrix.plot_results

Open ``complete_s_matrix.png``. Compare S21 and S12 in both magnitude
and phase over 4–8 GHz. Reciprocity predicts agreement within numerical
error. The CPU run used 18 anchors per port after refinement. All 101
frequency points passed the power-wave checks in both directions.
At 6 GHz, S11 and S22 were −0.91 dB and S21 and S12 were −9.88 dB.

In ``complete_s_matrix_study.h5``, ``S`` is indexed by frequency,
destination and source. Use ``channel_ports``, ``channel_modes`` and
``power_wave_valid_S`` to select the corresponding valid entries.

If the first case finished and the second was interrupted, rerun the
model with ``--restart 2`` and the same output stem. The Python model
defines both cases. ``modal_cases.csv`` accompanies the hash input.
For a preview, use the Python model with ``--geometry-only``. It omits
the study for that run. The hash input includes ``#study`` and needs a
field solve.

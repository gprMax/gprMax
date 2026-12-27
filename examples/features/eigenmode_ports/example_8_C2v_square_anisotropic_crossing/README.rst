Example 8: square anisotropic guide with automatic branch crossing
==================================================================

A 16 × 16 mm square PEC bore is filled with diag(2.25, 1, 1). Its anisotropic
material reduces the sampled symmetry to C2v. The two branches exchange raw eigenvalue
ranks near 14.416 GHz. The refined reference anchor at 14.45 GHz lies just
above the crossing. It assigns mode 3 to TE02 (Ex) and mode 4 to TE10 (Ey).
Tracking preserves these labels at both ports through the crossing.

Both ports use the default automatic tracking with ``modes=(3, 4)``,
explicit frequency anchors and ``plot_fields=True``. The source uses the automatic pulse,
and both longitudinal terminations use sixteen-cell PMLs. PEC walls are
built after the anisotropic fill to preserve shared wall samples. The probe
is off the bore centre at x = 10 mm, y = 6 mm so it sees both polarizations;
TE02 has an Ex node at the centre.

With gprMax installed, run from the directory containing ``examples/``.

.. code-block:: console

   python -m examples.features.eigenmode_ports.example_8_C2v_square_anisotropic_crossing.auto_mode_crossing --geometry-only --output crossing_preview
   python -m examples.features.eigenmode_ports.example_8_C2v_square_anisotropic_crossing.auto_mode_crossing --mode 3 --output crossing_3
   python -m examples.features.eigenmode_ports.example_8_C2v_square_anisotropic_crossing.plot_results --mode 3 --input crossing_3
   python -m examples.features.eigenmode_ports.example_8_C2v_square_anisotropic_crossing.auto_mode_crossing --mode 4 --output crossing_4
   python -m examples.features.eigenmode_ports.example_8_C2v_square_anisotropic_crossing.plot_results --mode 4 --input crossing_4

Geometry-only figures show stable tracked profiles while dispersion curves
cross. Full runs measure modal reflection and transmission over 13.1–15.8 GHz.
The plotter shows co- and cross-channel S11/S21 and the interior probe's Ex/Ey
traces, and marks the crossing inferred from the retained anchors. The matching
``--output`` and ``--input`` stems put ``crossing_3_results.png`` and
``crossing_4_results.png`` in your working directory, keeping the recorded
plots below intact.

Recorded simulation plots
-------------------------

.. image:: square_crossing_mode3_results.png
   :width: 100%
   :alt: Mode 3 reflection, transmission, and interior Ex polarization.

.. image:: square_crossing_mode4_results.png
   :width: 100%
   :alt: Mode 4 reflection, transmission, and interior Ey polarization.

Both launches retained all 55 power-wave bins. Peak co-channel S11 was
−66.64 dB for mode 3 and −92.66 dB for mode 4. See ``recorded_results.json``
for source hashes, commands, validity checks and measurements.

Example 8: square anisotropic guide with automatic branch crossing
==================================================================

A 16 × 16 mm square PEC bore is filled with diag(2.25, 1, 1). Its anisotropic
material reduces the sampled symmetry to C2v. The two branches exchange
raw eigenvalue ranks near 14.416 GHz. The initial automatic anchors
include the band centre at 14.45 GHz, just above the crossing. At that
reference the tracker assigns mode 3 to TE02 (Ex) and mode 4 to TE10 (Ey).
Tracking preserves these labels at both ports through the crossing.

Both matched ports use ``modes=(3, 4)``, ``anchors="auto"`` and
``plot_fields=True``. Tracking and midpoint refinement use their defaults.
The automatic pulse has a 0.3 GHz transition to keep its lower spectral
guard above TE02 cutoff. This transition setting requires the Python API.

The anisotropic fill and PEC walls span z = 28–80 mm. Each matched port
sits directly on an end face. Air separates the guide from the
eight-cell domain PMLs by 20 mm on the input side and 8 mm on the
output side. Building the PEC walls last preserves shared wall samples.
The probe sits at x = 10 mm, y = 6 mm so it sees both polarizations.
TE02 has an Ex node at the bore centre.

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

Each port started with six automatic anchors and added twenty during
refinement. Both launches retained all 55 power-wave bins. Peak co-channel
S11 was −65.93 dB for mode 3 and −89.37 dB for mode 4. See ``recorded_results.json``
for source hashes, commands, validity checks and measurements.

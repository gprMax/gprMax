6. Separate evanescent coefficients from power waves
====================================================

An air-filled guide has a 6 × 4 mm bore and a TE10 cutoff of
``c / (2 × 0.006 m)``, about 24.983 GHz. The two ports are 12 mm apart.
Dense frequency anchors near cutoff resolve the rapid change in
propagation constant and modal impedance.

With gprMax installed, run these commands from the directory containing
``examples/``. The files are written beside the scripts in this folder.

.. code-block:: console

   python -m examples.features.eigenmode_ports.example_6_near_cutoff.near_cutoff --geometry-only
   python -m examples.features.eigenmode_ports.example_6_near_cutoff.near_cutoff
   python -m examples.features.eigenmode_ports.example_6_near_cutoff.plot_results

Open ``near_cutoff_sparameters.png`` and compare the computed S21
with the analytical propagation factor. Below cutoff the field decays
along the guide. Above cutoff it propagates with a frequency-dependent
phase. The first seven of the 100 requested frequencies lie below the
analytical cutoff. In the CPU run, midpoint refinement added 17 frequencies
to the 38 initial mode solves on each port. The extra solves improve the
interpolation between anchors. They leave the 100 CSV frequencies unchanged.

In ``near_cutoff_sparameters.csv``, compare ``coefficient_valid`` and
``power_wave_valid``. The CPU run retained all 100 transmission coefficients,
with 93 valid power waves starting at 24.992 GHz. A valid coefficient can
describe evanescent decay.
Only interpret its squared magnitude as a power ratio where the
power-wave mask is true. A masked value does not imply zero reflection.

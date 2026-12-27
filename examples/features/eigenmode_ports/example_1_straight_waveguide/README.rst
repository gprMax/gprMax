1. Launch a pulse in a straight dielectric guide
================================================

A 20 mm slab with relative permittivity 9 guides a 2D TM pulse along x.
Port 1 launches mode 1. Both ports measure modes 1 and 2 at 21 frequencies
between 4 and 6 GHz.

With gprMax installed, run these commands from the directory containing
``examples/``. The files are written beside the scripts in this folder.

.. code-block:: console

   python -m examples.features.eigenmode_ports.example_1_straight_waveguide.straight_waveguide --geometry-only
   python -m examples.features.eigenmode_ports.example_1_straight_waveguide.straight_waveguide
   python -m examples.features.eigenmode_ports.example_1_straight_waveguide.plot_results

Before time stepping, open ``straight_waveguide_Port1_Mode1.png`` and
``straight_waveguide_Port1_Mode2.png``. Compare the symmetry of the fields
about the slab centre. Each side has 25 mm of air for the fields to decay.
If a profile is strong at an artificial aperture edge, widen the aperture
and check convergence before treating that mode as guided.
The default run flags mode 2 near the low end of this band.

In the reference run each port started with 10 anchors. Midpoint
refinement added 27 more. Inspect ``requested_frequencies`` and
``adaptive_frequencies`` under ``eigenmode_ports/port1/mode_tracking``
in ``straight_waveguide.h5``. The output still has 21 frequency bins.

After plotting, follow the pulse in ``straight_waveguide_field_propagation.png``.
In ``straight_waveguide_sparameters.csv``, select ``frequency_hz=5000000000``
and ``power_wave_valid=1``. For destination port 2, mode 1, expect
``S_magnitude_db`` close to 0 dB. Mode 2 and both reflections should be
much weaker. See ``straight_waveguide_sparameters.png`` for the whole band.

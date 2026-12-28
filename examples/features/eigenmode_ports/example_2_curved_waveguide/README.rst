2. Measure mode conversion at a bend
====================================

A 20 mm dielectric slab turns through 90 degrees with a 15 mm centreline
radius. The two matched ports sit at the slab ends. Port 1 at x = 20 mm
launches a broadband pulse in mode 1 along +x. Port 2 at y = 165 mm
faces the bend along −y. Both ports monitor two modes over 4–8 GHz.

With ``matched=True``, gprMax continues each end into a separate guide
with its own absorber and sets up the launch in the guide at port 1.
Each aperture includes 35 mm of air on either side of the core.
On the main grid, 15 mm of air separates each slab end from the PML.

With gprMax installed, run these commands from the directory containing
``examples/``. The files are written beside the scripts in this folder.

.. code-block:: console

   python -m examples.features.eigenmode_ports.example_2_curved_waveguide.curved_waveguide --geometry-only
   python -m examples.features.eigenmode_ports.example_2_curved_waveguide.curved_waveguide
   python -m examples.features.eigenmode_ports.example_2_curved_waveguide.plot_results

In ``curved_waveguide_field_propagation.png``, follow the wave from port 1
(orange) to port 2 (green). Look for radiation leaving the curved section
of the slab near 1.9 ns. In
``curved_waveguide_sparameters.png``, compare both transmitted modes.
At 5 GHz the CPU run gave −6.05 dB into mode 1 and −2.92 dB into mode 2.
The bend transfers more power into mode 2 at this frequency.

To check the numbers, select ``destination_port=2``, ``coefficient_valid=1``
and ``power_wave_valid=1`` in ``curved_waveguide_sparameters.csv``.
With ``anchors="auto"`` and automatic tracking, each port started with
15 anchors. Midpoint refinement added 41. Confinement warnings applied
only to guard frequencies below 3.85 GHz. Both modes passed the power-wave
checks at all 81 measurement frequencies.

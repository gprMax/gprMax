2. Measure mode conversion at a bend
====================================

A 20 mm dielectric slab turns through 90 degrees with a 15 mm centreline
radius. The input launches mode 1 along x. Port 2 spans the outgoing
guide normal to y. Both ports monitor the first two modes over 4–8 GHz.

With gprMax installed, run these commands from the directory containing
``examples/``. The files are written beside the scripts in this folder.

.. code-block:: console

   python -m examples.features.eigenmode_ports.example_2_curved_waveguide.curved_waveguide --geometry-only
   python -m examples.features.eigenmode_ports.example_2_curved_waveguide.curved_waveguide
   python -m examples.features.eigenmode_ports.example_2_curved_waveguide.plot_results

In ``curved_waveguide_field_propagation.png``, follow the wave around
the corner and look for radiation leaving the core. In
``curved_waveguide_sparameters.png``, compare both transmitted modes.
At 5 GHz the CPU run gave about −6.0 dB into mode 1 and −2.9 dB into mode 2.
The bend transfers more power into mode 2 at this frequency.

To check the numbers, select ``destination_port=2`` with
``power_wave_valid=1`` in ``curved_waveguide_sparameters.csv``. Near the
low end of the band you may see a confinement warning for mode 2.
Check the modal profiles and repeat with a wider aperture before using
those bins quantitatively.

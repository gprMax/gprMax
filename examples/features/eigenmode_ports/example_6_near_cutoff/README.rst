6. Separate evanescent coefficients from power waves
====================================================

An air-filled guide has a 6 × 4 mm bore and a TE10 cutoff of
``c / (2 × 0.006 m)``, about 24.983 GHz. The two matched ports are 12 mm
apart. Each uses ``anchors="auto"`` and tracks TE10 across the spectrum
of the pulse.

With gprMax installed, run these commands from the directory containing
``examples/``. The files are written beside the scripts in this folder.

.. code-block:: console

   python -m examples.features.eigenmode_ports.example_6_near_cutoff.near_cutoff --geometry-only
   python -m examples.features.eigenmode_ports.example_6_near_cutoff.near_cutoff
   python -m examples.features.eigenmode_ports.example_6_near_cutoff.plot_results

Open ``near_cutoff.vtkhdf`` from the geometry preview. The metal walls
begin at port 1 (x = 4 mm) and end at port 2 (x = 16 mm). The main grid
has PML only on the two x faces. The air gaps behind the matched planes
are 1.6 mm and 9.6 mm, respectively.

Open ``near_cutoff_sparameters.png`` and compare the computed S21
with the analytical propagation factor. Below cutoff the field decays
along the guide. Above cutoff it propagates with a frequency-dependent
phase. The first seven of the 100 requested frequencies lie below the
analytical cutoff. In the CPU run, midpoint refinement added 44 solves
to each port's nine initial anchors. Of the resulting 53 anchors, 48
were propagating. The extra solves leave the 100 CSV frequencies unchanged.
The lower panel reads ``near_cutoff.h5`` and shows where the tracker
added solves around cutoff.

In ``near_cutoff_sparameters.csv``, compare ``coefficient_valid`` and
``power_wave_valid``. The CPU run retained all 100 transmission coefficients,
with 93 valid power waves starting at 24.992 GHz. A valid coefficient can
describe evanescent decay. Interpret its squared magnitude as a power ratio
only where the power-wave mask is true. A masked value does not imply zero
reflection.

The masks describe which quantities can be interpreted. Check accuracy
separately. An ideal matched uniform guide has zero reflection. The CPU
run gave S11 of −6.01 dB at the first propagating bin, just 9.7 MHz above
cutoff, and below −42 dB from 26 GHz onward. Increase the recording time
and the auxiliary PML thickness to check the near-cutoff reflection.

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
analytical cutoff. Both the CPU and CUDA runs used nine initial anchors
per port. The largest residual between anchors was about 2e-6, below
the 3e-4 threshold, so neither port needed an extra solve. The lower
panel reads ``near_cutoff.h5`` and shows the DFT samples near cutoff.

The source retains the reactive field below cutoff. Setting those
spectral samples to zero leaves the incident DFT sensitive to leakage
from the finite record. In the 4 ns run with 12 auxiliary PML cells,
S21 increased monotonically across the seven evanescent bins. Its
magnitude and phase were within 0.21 dB and 0.59 degrees of the analytical
TE10 values.

In ``near_cutoff_sparameters.csv``, compare ``coefficient_valid`` and
``power_wave_valid``. The CPU run retained all 100 transmission coefficients,
with 93 valid power waves starting at 24.992 GHz. A valid coefficient can
describe evanescent decay. Interpret its squared magnitude as a power ratio
only where the power-wave mask is true. A masked value does not imply zero
reflection.

The masks describe which quantities can be interpreted. Check accuracy
separately. An ideal matched uniform guide has zero reflection. The CPU
run gave S11 of −6.24 dB at the first propagating bin, just 9.7 MHz above
cutoff, and below −46 dB from 26 GHz onward. Increase the recording time
and the auxiliary PML thickness to check the near-cutoff reflection.

Check the first propagating bin
-------------------------------

Repeat with ``TimeWindow(time=16e-9)``. For a thicker absorber, set
``matched={"length_cells": 58, "pml_cells": 40}`` on both ports.
This keeps the 18 cells outside each auxiliary PML and the same source
clearance. The main grid and measurement planes stay fixed.

.. list-table:: S11 at 24.992 GHz on a GeForce RTX 4070 Laptop GPU in single precision
   :header-rows: 1

   * - Auxiliary PML
     - 4 ns
     - 16 ns
   * - 12 cells
     - −6.24 dB
     - −6.03 dB
   * - 40 cells
     - −13.35 dB
     - −16.35 dB

All four runs used the same nine candidate anchors and had 93 valid
power-wave bins. Near cutoff the group velocity is low. The sensitivity
to both settings shows why this first bin needs a convergence study.

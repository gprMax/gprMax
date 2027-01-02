5. Steer four waveguide apertures
=================================

Four matched feeds radiate along +x. Adjacent apertures are 18 mm apart
along y and their drives differ by −108 degrees. The phase step stays
fixed as frequency changes, so the peak of the beam moves.

In ``phased_array.vtkhdf``, check that all four guides start at their
matched planes at x = 18 mm. A 10 mm air gap separates the guide ends
from the main grid's PML. Each port has its own auxiliary guide.

Each matched port uses ``anchors="auto"``. Automatic tracking follows
the fundamental mode as frequency changes. In the reference run each
port started with 10 anchors and added 15 during midpoint refinement.
Two guards below cutoff left 23 propagating anchors for the launch.

With gprMax installed, run these commands from the directory containing
``examples/``. The files are written beside the scripts in this folder.

.. code-block:: console

   python -m examples.features.eigenmode_ports.example_5_phased_array.phased_array --geometry-only
   python -m examples.features.eigenmode_ports.example_5_phased_array.phased_array
   python -m examples.features.eigenmode_ports.example_5_phased_array.plot_results

The plotter combines ``phased_array_active_sparameters.csv`` with the
far fields in ``phased_array.h5``. Open
``phased_array_active_s_and_beam_squint.png``. Compare the main-lobe
angle in the xy plane at 8, 10 and 12 GHz. The simulated beam peaked
at 36°, 28° and 23°, respectively. The guide patterns and mutual coupling
can shift the peak away from the ideal array-factor prediction.

All four ports passed both validity checks at all 13 measurement
frequencies. At 10 GHz the active reflection magnitudes were −5.93,
−8.80, −9.44 and −13.18 dB at ports 1 through 4. Each includes waves
from the other three drives. Changing the phase progression can change
the reflection as well as the beam direction.

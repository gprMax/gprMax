5. Steer four waveguide apertures
=================================

Four matched feeds radiate along +x. Adjacent apertures are 18 mm apart
along y and their drives differ by −108 degrees. The phase step stays
fixed as frequency changes, so the peak of the beam moves.

With gprMax installed, run these commands from the directory containing
``examples/``. The files are written beside the scripts in this folder.

.. code-block:: console

   python -m examples.features.eigenmode_ports.example_5_phased_array.phased_array --geometry-only
   python -m examples.features.eigenmode_ports.example_5_phased_array.phased_array
   python -m examples.features.eigenmode_ports.example_5_phased_array.plot_results

The plotter combines ``phased_array_active_sparameters.csv`` with the
far fields in ``phased_array.h5``. Open
``phased_array_active_s_and_beam_squint.png``. Compare the main-lobe
angle in the xy plane at 8, 10 and 12 GHz. The guide patterns and mutual
coupling can shift the peak away from the ideal array-factor prediction.

The active reflection at each feed includes waves from the other three
simultaneous drives. Changing the phase progression can change the
reflection as well as the beam direction.

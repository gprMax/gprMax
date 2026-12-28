Example 3: PEC cylindrical tracked modes
========================================

With gprMax installed, run from the directory containing ``examples/``.

.. code-block:: console

   python -m examples.features.eigenmode_tracking.example_3_C4v_cylindrical_PEC.tracked_modes

This geometry-only run uses a 20 mm diameter cylindrical bore. By default
it exports 16 modes at five frequencies from 39 to 41 GHz on a 0.25 mm
mesh. It saves native E/H fields, plots of both field families at 40 GHz
and the real and imaginary parts of the effective index.

The tracker detected C4v symmetry on the sampled Yee grid.

Use ``--modes`` to change the number of channels, ``--spacing-mm`` to refine
the mesh and ``--output`` to select a fresh result directory.

The bore is vacuum-filled and bounded by PEC walls.

Recorded geometry-only gallery
------------------------------

.. image:: gallery/pec_cylindrical_dispersion.png
   :width: 100%
   :alt: Tracked modal dispersion.

.. image:: gallery/pec_cylindrical_E_modes.png
   :width: 100%
   :alt: Electric fields for every tracked channel.

.. image:: gallery/pec_cylindrical_H_modes.png
   :width: 100%
   :alt: Magnetic fields for every tracked channel.

See ``gallery/manifest.json`` for source hashes, run settings, numerical
validity and confinement diagnostics.

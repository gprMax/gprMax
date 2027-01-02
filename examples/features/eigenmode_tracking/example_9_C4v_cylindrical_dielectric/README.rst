Example 9: Dielectric cylindrical tracked modes
===============================================

With gprMax installed, run from the directory containing ``examples/``.

.. code-block:: console

   python -m examples.features.eigenmode_tracking.example_9_C4v_cylindrical_dielectric.tracked_modes

This geometry-only run uses a 20 mm diameter cylindrical core. By default
it exports 16 modes at five frequencies from 39 to 41 GHz on a 0.25 mm
mesh. It saves native E/H fields, plots of both field families at 40 GHz
and the real and imaginary parts of the effective index.

The tracker detected C4v symmetry on the sampled Yee grid.

Use ``--modes`` to change the number of channels, ``--spacing-mm`` to refine
the mesh and ``--output`` to select a fresh result directory.

The dielectric core has εr = 4 and is surrounded by air. Its finite port
aperture has an artificial PEC rim. Use ``--verification full`` to compare
profiles in larger windows.

Recorded geometry-only gallery
------------------------------

.. image:: gallery/dielectric_cylindrical_dispersion.png
   :width: 100%
   :alt: Tracked modal dispersion.

.. image:: gallery/dielectric_cylindrical_E_modes.png
   :width: 100%
   :alt: Electric fields for every tracked channel.

.. image:: gallery/dielectric_cylindrical_H_modes.png
   :width: 100%
   :alt: Magnetic fields for every tracked channel.

See ``gallery/manifest.json`` for source hashes, run settings, numerical
validity and confinement diagnostics.

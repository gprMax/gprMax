Example 7: Dielectric rectangular tracked modes
===============================================

With gprMax installed, run from the directory containing ``examples/``.

.. code-block:: console

   python -m examples.features.eigenmode_tracking.example_7_C2v_rectangular_dielectric.tracked_modes

This geometry-only run uses a 20 × 10 mm rectangular core. By default it
exports 16 modes at five frequencies from 39 to 41 GHz on a 0.25 mm mesh.
It saves native E/H fields, plots of both field families at 40 GHz and the
real and imaginary parts of the effective index.

The rectangular geometry has C2v symmetry. The recorded run found no
persistent degeneracy that needed symmetry resolution in this band.

Use ``--modes`` to change the number of channels, ``--spacing-mm`` to refine
the mesh and ``--output`` to select a fresh result directory.

The dielectric core has εr = 4 and is surrounded by air. Its finite port
aperture has an artificial PEC rim. Use ``--verification full`` to compare
profiles in larger windows.

Recorded geometry-only gallery
------------------------------

.. image:: gallery/dielectric_rectangular_dispersion.png
   :width: 100%
   :alt: Tracked modal dispersion.

.. image:: gallery/dielectric_rectangular_E_modes.png
   :width: 100%
   :alt: Electric fields for every tracked channel.

.. image:: gallery/dielectric_rectangular_H_modes.png
   :width: 100%
   :alt: Magnetic fields for every tracked channel.

See ``gallery/manifest.json`` for source hashes, run settings, numerical
validity and confinement diagnostics.

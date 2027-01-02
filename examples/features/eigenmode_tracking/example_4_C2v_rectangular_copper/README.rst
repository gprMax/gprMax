Example 4: Copper rectangular tracked modes
===========================================

With gprMax installed, run from the directory containing ``examples/``.

.. code-block:: console

   python -m examples.features.eigenmode_tracking.example_4_C2v_rectangular_copper.tracked_modes

This geometry-only run uses a 20 × 10 mm rectangular bore. By default it
exports 16 modes at five frequencies from 39 to 41 GHz on a 0.25 mm mesh.
It saves native E/H fields, plots of both field families at 40 GHz and the
real and imaginary parts of the effective index.

The rectangular geometry has C2v symmetry. The recorded run found no
persistent degeneracy that needed symmetry resolution in this band.

Use ``--modes`` to change the number of channels, ``--spacing-mm`` to refine
the mesh and ``--output`` to select a fresh result directory.

The bore is vacuum-filled. Copper uses the conductivity-based surface-
impedance preset with a 16-pole ADE fit over 1–120 GHz. The tracker flagged
all 16 modes at all five anchors for artificial-edge participation. Use
``--verification full`` to compare larger apertures. Check mesh sensitivity
separately with ``--spacing-mm`` because automatic mesh refinement is
unavailable for surface-impedance walls.

Recorded geometry-only gallery
------------------------------

.. image:: gallery/copper_rectangular_dispersion.png
   :width: 100%
   :alt: Tracked modal dispersion.

.. image:: gallery/copper_rectangular_E_modes.png
   :width: 100%
   :alt: Electric fields for every tracked channel.

.. image:: gallery/copper_rectangular_H_modes.png
   :width: 100%
   :alt: Magnetic fields for every tracked channel.

See ``gallery/manifest.json`` for source hashes, run settings, numerical
validity and confinement diagnostics.

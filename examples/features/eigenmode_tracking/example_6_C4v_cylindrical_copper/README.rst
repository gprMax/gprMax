Example 6: Copper cylindrical tracked modes
===========================================

With gprMax installed, run from the directory containing ``examples/``.

.. code-block:: console

   python -m examples.features.eigenmode_tracking.example_6_C4v_cylindrical_copper.tracked_modes

This geometry-only run uses a 20 mm diameter cylindrical bore. By default
it exports 16 modes at five frequencies from 39 to 41 GHz on a 0.25 mm
mesh. It saves native E/H fields, plots of both field families at 40 GHz
and the real and imaginary parts of the effective index.

The tracker detected C4v symmetry on the sampled Yee grid.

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

.. image:: gallery/copper_cylindrical_dispersion.png
   :width: 100%
   :alt: Tracked modal dispersion.

.. image:: gallery/copper_cylindrical_E_modes.png
   :width: 100%
   :alt: Electric fields for every tracked channel.

.. image:: gallery/copper_cylindrical_H_modes.png
   :width: 100%
   :alt: Magnetic fields for every tracked channel.

See ``gallery/manifest.json`` for source hashes, run settings, numerical
validity and confinement diagnostics.

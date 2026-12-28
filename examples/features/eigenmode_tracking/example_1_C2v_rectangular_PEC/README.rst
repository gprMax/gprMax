Example 1: PEC rectangular tracked modes
========================================

With gprMax installed, run from the directory containing ``examples/``.

.. code-block:: console

   python -m examples.features.eigenmode_tracking.example_1_C2v_rectangular_PEC.tracked_modes

This geometry-only run uses a 20 × 10 mm rectangular bore. By default it
exports 16 modes at five frequencies from 39 to 41 GHz on a 0.25 mm mesh.
It saves native E/H fields, plots of both field families at 40 GHz and the
real and imaginary parts of the effective index.

The tracker detected C2v symmetry on the sampled Yee grid.
The last degenerate group spans modes 15–18. The tracker keeps modes
17 and 18 internally to complete the group. The field plots and exported
profiles show the 16 requested channels.

Use ``--modes`` to change the number of channels, ``--spacing-mm`` to refine
the mesh and ``--output`` to select a fresh result directory.

The bore is vacuum-filled and bounded by PEC walls.

Recorded geometry-only gallery
------------------------------

.. image:: gallery/pec_rectangular_dispersion.png
   :width: 100%
   :alt: Tracked modal dispersion.

.. image:: gallery/pec_rectangular_E_modes.png
   :width: 100%
   :alt: Electric fields for every tracked channel.

.. image:: gallery/pec_rectangular_H_modes.png
   :width: 100%
   :alt: Magnetic fields for every tracked channel.

See ``gallery/manifest.json`` for source hashes, run settings, numerical
validity and confinement diagnostics.

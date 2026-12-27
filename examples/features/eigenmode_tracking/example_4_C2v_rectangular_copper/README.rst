Example 4: COPPER rectangular tracked modes
===========================================

With gprMax installed, run from the directory containing ``examples/``.

.. code-block:: console

   python -m examples.features.eigenmode_tracking.example_4_C2v_rectangular_copper.tracked_modes

The script performs a geometry-only run, tracks at least sixteen modes, and
writes native E/H fields, electric and magnetic galleries, and real and imaginary
parts of the effective index. The rectangular geometry has C2v symmetry. The
tracker found no degenerate groups requiring symmetry resolution in this
band. No excitation or time stepping is used. The default spacing is 0.25 mm. Use ``--spacing-mm``
for mesh refinement, ``--modes`` for the requested channel count, or
``--output`` for a fresh result directory. Internal partners can complete a
persistent degenerate group.

The bore is vacuum-filled. Copper uses the conductivity-based surface-
impedance preset with a 16-pole ADE fit over 1–120 GHz. The tracker flagged
all 16 modes at all five anchors for artificial-edge participation. Increase
the aperture and compare the fields to check confinement.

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

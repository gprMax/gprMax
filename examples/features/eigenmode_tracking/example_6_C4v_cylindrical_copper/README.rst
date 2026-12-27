Example 6: COPPER cylindrical tracked modes
===========================================

With gprMax installed, run from the directory containing ``examples/``.

.. code-block:: console

   python -m examples.features.eigenmode_tracking.example_6_C4v_cylindrical_copper.tracked_modes

The script performs a geometry-only run, tracks at least sixteen modes, and
writes native E/H fields, electric and magnetic galleries, and real and imaginary
parts of the effective index. It automatically detects C4v on the square Yee mesh. No excitation
or time stepping is used. The default spacing is 0.25 mm. Use ``--spacing-mm``
for mesh refinement, ``--modes`` for the requested channel count, or
``--output`` for a fresh result directory. Internal partners can complete a
persistent degenerate group.

The bore is vacuum-filled. Copper uses the conductivity-based surface-
impedance preset with a 16-pole ADE fit over 1–120 GHz. The tracker flagged
all 16 modes at all five anchors for artificial-edge participation. Increase
the aperture and compare the fields to check confinement.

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

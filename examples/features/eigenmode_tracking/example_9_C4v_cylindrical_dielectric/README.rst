Example 9: DIELECTRIC cylindrical tracked modes
===============================================

With gprMax installed, run from the directory containing ``examples/``.

.. code-block:: console

   python -m examples.features.eigenmode_tracking.example_9_C4v_cylindrical_dielectric.tracked_modes

The script performs a geometry-only run, tracks at least sixteen modes, and
writes native E/H fields, electric and magnetic galleries, and real and imaginary
parts of the effective index. It automatically detects C4v on the square Yee mesh. No excitation
or time stepping is used. The default spacing is 0.25 mm. Use ``--spacing-mm``
for mesh refinement, ``--modes`` for the requested channel count, or
``--output`` for a fresh result directory. Internal partners can complete a
persistent degenerate group.

The dielectric core has εr = 4 and is surrounded by air. Its finite port
aperture has an artificial PEC rim; inspect convergence when enlarging it.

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

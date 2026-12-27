*********************************
Tracked modes and field galleries
*********************************

Use :doc:`eigenmode_tracking` to select the mode family and set up
the frequency anchors. Here the field plots identify which physical
channel each tracked index follows.

.. contents:: On this page
   :local:
   :depth: 1

.. _tracking-symmetry-examples:

Simulation examples
=====================

Start with the worked simulation below to follow the complete process:
configure tracking at the source and receiving ports, inspect the modal
bank, excite a tracked channel, run the simulation, and check the modal
measurements. Afterwards, use the :ref:`common-mode galleries
<tracking-common-mode-galleries>` to explore familiar field patterns and
crossing behaviour. Independent analytical checks are in
:ref:`eigenmode_tracking_validation_catalog`.

.. _eigenmode-example-7:

Worked simulation: the circular TE11 pair
-------------------------------------------

The complete model is
``examples/features/eigenmode_ports/example_7_auto_degenerate_te11``.
It constructs a straight circular PEC guide with a source port, a receiving
port, and a matched feed. Both ports request the two TE11 channels
and use the default automatic tracking. The tracker detects their persistent pair
and selects reproducible default global x/y polarizations. A single shared
polarization direction can rotate those axes. Requesting only ``modes=(1,)``
still solves its missing partner internally.

1. **Configure the guide and ports.** Define the 20–24 GHz eigenmode band,
   place matching source and receiving apertures, and keep the default
   ``tracking="auto"``. Use the same mode request and polarization convention at
   each end. Explicit anchors cover the band and pulse spectral guards.
   The bore uses ``averaging="y"`` to preserve shared PEC wall samples; see
   :ref:`eigenmode-pec-wall-sampling`.
2. **Inspect a geometry-only run.** Check the dispersion and E/H profiles
   before excitation. The TE11 channels should have coincident propagation
   curves and stable orthogonal orientations. Inspect ``mode_tracking``
   diagnostics for numerical validity and unresolved intervals. Resolve
   aperture or sampling problems before continuing.
3. **Choose the launched channel.** ``EigenmodeExcitation(port=1, mode=1,
   waveform="auto")`` launches the first tracked polarization. Changing
   ``mode`` to 2 launches its partner. Port 1 uses a ``matched`` dictionary
   to configure its guide. The receiving end continues into the domain PML.
4. **Run the full simulation.** Omit the geometry-only option and use the
   same port definitions. Repeat with the second launched mode to measure
   the other polarization.
5. **Check the modal measurements.** Plot co- and cross-polarized S11/S21 and
   the receiver traces. Interpret scattering results only where the output
   power-wave validity masks accept them. Confirm that channel identities
   remain consistent at both ports, then refine anchors, mesh, aperture, or
   terminations as needed for the intended accuracy.

Run these commands from the repository root in that order:

.. code-block:: console

   python examples/features/eigenmode_ports/example_7_auto_degenerate_te11/auto_degenerate_te11.py --geometry-only
   python examples/features/eigenmode_ports/example_7_auto_degenerate_te11/auto_degenerate_te11.py --mode 1
   python examples/features/eigenmode_ports/example_7_auto_degenerate_te11/plot_results.py --mode 1
   python examples/features/eigenmode_ports/example_7_auto_degenerate_te11/auto_degenerate_te11.py --mode 2
   python examples/features/eigenmode_ports/example_7_auto_degenerate_te11/plot_results.py --mode 2

``plot_fields=True`` writes modal-profile figures in geometry-only and full
runs. The result plotter produces the modal S-parameter and receiver-trace
figures after each full run. To repeat this closed-guide example with a
finer-mesh comparison, set ``verification="full"`` on both ports. In the double-precision CPU runs, the tracker added
six anchors to the seven requested frequencies. Peak co-polarized S11
was −74.46 dB for either launch. The largest co-polarized S21 magnitude
deviation from 0 dB was 0.0000207 dB. Both launches retain valid power-wave masks, finite
scattering data, and no unresolved tracking intervals.

:download:`Complete simulation model <../../examples/features/eigenmode_ports/example_7_auto_degenerate_te11/auto_degenerate_te11.py>`
and :download:`simulation result plotter <../../examples/features/eigenmode_ports/example_7_auto_degenerate_te11/plot_results.py>`.

.. figure:: ../../examples/features/eigenmode_ports/example_7_auto_degenerate_te11/auto_degenerate_te11_mode1_results.png
   :width: 95%
   :alt: Circular TE11 mode 1 reflection, transmission, and receiver polarization.

   Launching the first automatically oriented TE11 channel.

.. figure:: ../../examples/features/eigenmode_ports/example_7_auto_degenerate_te11/auto_degenerate_te11_mode2_results.png
   :width: 95%
   :alt: Circular TE11 mode 2 reflection, transmission, and receiver polarization.

   Launching its orthogonal partner. User polarization mixing requires a
   certified C4v E pair with significant, well-conditioned rank-two electric moments.

:download:`Recorded measurements and source hashes
<../../examples/features/eigenmode_ports/example_7_auto_degenerate_te11/recorded_results.json>`.

.. _eigenmode-example-8:

Worked simulation: branch crossing in a square anisotropic guide
----------------------------------------------------------------

Example 8 under ``eigenmode_ports`` uses a 16 × 16 mm square PEC bore filled
with ``diag(2.25, 1, 1)``. Both ports request ``modes=(3, 4)`` with default
tracking. Their propagation curves cross at approximately 14.416 GHz.
Adaptive refinement inserted the reference anchor at 14.45 GHz, just above
the crossing. The tracker labels TE02 (Ex) as mode 3 and TE10 (Ey) as mode 4
at that anchor and follows the fields as the raw eigenvalue ranks exchange.
If you change the anchor bank, check the reference index and probe traces
before assigning a physical polarization to a channel number.

Follow the same full process as the circular-pair example: inspect the
geometry-only dispersion and modal fields, choose one tracked channel to
launch, run the simulation, and inspect co- and cross-channel scattering
with valid power-wave masks. Explicit anchors cover the 13.1–15.8 GHz band
and its guards. Walls are built after the anisotropic fill to preserve the
modal/FDTD boundary agreement, and sixteen-cell PMLs terminate both ends.
An off-centre receiver samples both Ex and Ey; the TE02 field is zero at
the bore centre.

.. code-block:: console

   python examples/features/eigenmode_ports/example_8_C2v_square_anisotropic_crossing/auto_mode_crossing.py --geometry-only
   python examples/features/eigenmode_ports/example_8_C2v_square_anisotropic_crossing/auto_mode_crossing.py --mode 3
   python examples/features/eigenmode_ports/example_8_C2v_square_anisotropic_crossing/plot_results.py --mode 3
   python examples/features/eigenmode_ports/example_8_C2v_square_anisotropic_crossing/auto_mode_crossing.py --mode 4
   python examples/features/eigenmode_ports/example_8_C2v_square_anisotropic_crossing/plot_results.py --mode 4

The result plots mark the tracked crossing and show the launched channel's
reflection and transmission alongside the interior probe polarization.
This demonstrates automatic tracking during a driven simulation; the later
crossing galleries inspect undriven modal banks.

:download:`Complete square-guide simulation <../../examples/features/eigenmode_ports/example_8_C2v_square_anisotropic_crossing/auto_mode_crossing.py>`
and :download:`result plotter <../../examples/features/eigenmode_ports/example_8_C2v_square_anisotropic_crossing/plot_results.py>`.

.. figure:: ../../examples/features/eigenmode_ports/example_8_C2v_square_anisotropic_crossing/square_crossing_mode3_results.png
   :width: 95%
   :alt: Mode 3 retains Ex polarization through the crossing while reflection and cross-channel transmission remain small.

   Mode 3 launches TE02 with Ex polarization. The dotted line marks the crossing
   inferred from retained anchors. The receiver is at x = 10 mm, y = 6 mm.

.. figure:: ../../examples/features/eigenmode_ports/example_8_C2v_square_anisotropic_crossing/square_crossing_mode4_results.png
   :width: 95%
   :alt: Mode 4 retains Ey polarization through the crossing while reflection and cross-channel transmission remain small.

   Mode 4 launches TE10 with Ey polarization. Both full runs retain valid power-wave
   masks over the measurement band and have no unresolved tracking intervals.

In the double-precision CPU runs, peak co-channel S11 was −66.64 dB for
mode 3 and −92.66 dB for mode 4. The largest co-channel S21 magnitude
deviation from 0 dB was 0.0000912 dB. These results concern the
represented mesh and port sampling; they do not establish convergence to
an exact continuum boundary. :download:`Recorded measurements
<../../examples/features/eigenmode_ports/example_8_C2v_square_anisotropic_crossing/recorded_results.json>`.

.. _tracked-mode-gallery:
.. _eigenmode_tracking_examples:
.. _tracking-common-mode-galleries:

Common-mode galleries
=======================

After following the simulation workflow, browse these galleries to recognize
tracked modes in common guides. Their scripts live under
``examples/features/eigenmode_tracking`` and perform geometry-only runs.
They export native E/H fields and modal dispersion; they do not excite a
port or produce scattering measurements. Gallery numbers match the numbered
script folders, which are separate from the driven ``eigenmode_ports``
tutorials above.

Choose a geometry and material
--------------------------------

.. list-table:: Common-mode galleries
   :header-rows: 1

   * - Gallery
     - Guide
     - Material
   * - :ref:`1 <eigenmode_tracking_example_1_C2v_rectangular_PEC>`
     - C2v rectangular, 20 × 10 mm
     - PEC
   * - :ref:`2 <eigenmode_tracking_example_2_C4v_square_PEC>`
     - C4v square, 20 × 20 mm
     - PEC
   * - :ref:`3 <eigenmode_tracking_example_3_C4v_cylindrical_PEC>`
     - Cylindrical, radius 10 mm
     - PEC
   * - :ref:`4 <eigenmode_tracking_example_4_C2v_rectangular_copper>`
     - C2v rectangular, 20 × 10 mm
     - Copper
   * - :ref:`5 <eigenmode_tracking_example_5_C4v_square_copper>`
     - C4v square, 20 × 20 mm
     - Copper
   * - :ref:`6 <eigenmode_tracking_example_6_C4v_cylindrical_copper>`
     - Cylindrical, radius 10 mm
     - Copper
   * - :ref:`7 <eigenmode_tracking_example_7_C2v_rectangular_dielectric>`
     - Rectangular core, 20 × 10 mm
     - εr = 4 in air
   * - :ref:`8 <eigenmode_tracking_example_8_C4v_square_dielectric>`
     - Square core, 20 × 20 mm
     - εr = 4 in air
   * - :ref:`9 <eigenmode_tracking_example_9_C4v_cylindrical_dielectric>`
     - Cylindrical core, radius 10 mm
     - εr = 4 in air

Each common-guide gallery shows sixteen channels over 39–41 GHz, with
real/imaginary effective-index curves and E/H fields at the middle anchor.
Colour gives field magnitude normalized per mode; arrows show transverse
fields at a common phase. The default spacing is 0.25 mm. Copper uses the
conductivity surface-impedance preset with an ADE fit over 1–120 GHz.
Dielectric apertures have distant artificial PEC rims, and cylindrical
boundaries are staircased. Detected symmetry labels describe that sampled
problem.

The eleven galleries use default automatic tracking. All twelve exported
modal banks passed the numerical and reference checks with no unresolved
tracking intervals. In each copper example, the tracker flagged all 80
mode and frequency combinations as ``unbound_suspect`` because the field
reached the artificial edge. Increase the window and compare the results
before interpreting these modes. The gallery manifests preserve the flags. Numerical validity alone does not
establish aperture convergence or an exact continuum modal identity.

To regenerate a gallery, run its script from the repository root, for example::

   python examples/features/eigenmode_tracking/example_1_C2v_rectangular_PEC/tracked_modes.py

``--spacing-mm`` changes the mesh, ``--modes`` changes the requested channel
count, ``--verification full`` adds convergence checks, and ``--output``
selects a fresh result directory. Recorded galleries are separate from new
outputs. Analytical field and propagation-constant comparisons remain in
:ref:`eigenmode_tracking_validation_catalog`.

Recorded common modes
-----------------------

.. _eigenmode_tracking_example_1_C2v_rectangular_PEC:

Gallery 1: PEC rectangular tracked modes
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. figure:: ../../examples/features/eigenmode_tracking/example_1_C2v_rectangular_PEC/gallery/pec_rectangular_dispersion.png
   :width: 100%
   :alt: Tracked modal dispersion.

.. figure:: ../../examples/features/eigenmode_tracking/example_1_C2v_rectangular_PEC/gallery/pec_rectangular_E_modes.png
   :width: 100%
   :alt: Electric fields for every tracked channel.

.. figure:: ../../examples/features/eigenmode_tracking/example_1_C2v_rectangular_PEC/gallery/pec_rectangular_H_modes.png
   :width: 100%
   :alt: Magnetic fields for every tracked channel.

:download:`Executable script <../../examples/features/eigenmode_tracking/example_1_C2v_rectangular_PEC/tracked_modes.py>`

:download:`Recorded run metadata <../../examples/features/eigenmode_tracking/example_1_C2v_rectangular_PEC/gallery/manifest.json>`

.. _eigenmode_tracking_example_2_C4v_square_PEC:

Gallery 2: PEC square tracked modes
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. figure:: ../../examples/features/eigenmode_tracking/example_2_C4v_square_PEC/gallery/pec_square_dispersion.png
   :width: 100%
   :alt: Tracked modal dispersion.

.. figure:: ../../examples/features/eigenmode_tracking/example_2_C4v_square_PEC/gallery/pec_square_E_modes.png
   :width: 100%
   :alt: Electric fields for every tracked channel.

.. figure:: ../../examples/features/eigenmode_tracking/example_2_C4v_square_PEC/gallery/pec_square_H_modes.png
   :width: 100%
   :alt: Magnetic fields for every tracked channel.

:download:`Executable script <../../examples/features/eigenmode_tracking/example_2_C4v_square_PEC/tracked_modes.py>`

:download:`Recorded run metadata <../../examples/features/eigenmode_tracking/example_2_C4v_square_PEC/gallery/manifest.json>`

.. _eigenmode_tracking_example_3_C4v_cylindrical_PEC:

Gallery 3: PEC cylindrical tracked modes
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. figure:: ../../examples/features/eigenmode_tracking/example_3_C4v_cylindrical_PEC/gallery/pec_cylindrical_dispersion.png
   :width: 100%
   :alt: Tracked modal dispersion.

.. figure:: ../../examples/features/eigenmode_tracking/example_3_C4v_cylindrical_PEC/gallery/pec_cylindrical_E_modes.png
   :width: 100%
   :alt: Electric fields for every tracked channel.

.. figure:: ../../examples/features/eigenmode_tracking/example_3_C4v_cylindrical_PEC/gallery/pec_cylindrical_H_modes.png
   :width: 100%
   :alt: Magnetic fields for every tracked channel.

:download:`Executable script <../../examples/features/eigenmode_tracking/example_3_C4v_cylindrical_PEC/tracked_modes.py>`

:download:`Recorded run metadata <../../examples/features/eigenmode_tracking/example_3_C4v_cylindrical_PEC/gallery/manifest.json>`

.. _eigenmode_tracking_example_4_C2v_rectangular_copper:

Gallery 4: COPPER rectangular tracked modes
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. figure:: ../../examples/features/eigenmode_tracking/example_4_C2v_rectangular_copper/gallery/copper_rectangular_dispersion.png
   :width: 100%
   :alt: Tracked modal dispersion.

.. figure:: ../../examples/features/eigenmode_tracking/example_4_C2v_rectangular_copper/gallery/copper_rectangular_E_modes.png
   :width: 100%
   :alt: Electric fields for every tracked channel.

.. figure:: ../../examples/features/eigenmode_tracking/example_4_C2v_rectangular_copper/gallery/copper_rectangular_H_modes.png
   :width: 100%
   :alt: Magnetic fields for every tracked channel.

:download:`Executable script <../../examples/features/eigenmode_tracking/example_4_C2v_rectangular_copper/tracked_modes.py>`

:download:`Recorded run metadata <../../examples/features/eigenmode_tracking/example_4_C2v_rectangular_copper/gallery/manifest.json>`

.. _eigenmode_tracking_example_5_C4v_square_copper:

Gallery 5: COPPER square tracked modes
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. figure:: ../../examples/features/eigenmode_tracking/example_5_C4v_square_copper/gallery/copper_square_dispersion.png
   :width: 100%
   :alt: Tracked modal dispersion.

.. figure:: ../../examples/features/eigenmode_tracking/example_5_C4v_square_copper/gallery/copper_square_E_modes.png
   :width: 100%
   :alt: Electric fields for every tracked channel.

.. figure:: ../../examples/features/eigenmode_tracking/example_5_C4v_square_copper/gallery/copper_square_H_modes.png
   :width: 100%
   :alt: Magnetic fields for every tracked channel.

:download:`Executable script <../../examples/features/eigenmode_tracking/example_5_C4v_square_copper/tracked_modes.py>`

:download:`Recorded run metadata <../../examples/features/eigenmode_tracking/example_5_C4v_square_copper/gallery/manifest.json>`

.. _eigenmode_tracking_example_6_C4v_cylindrical_copper:

Gallery 6: COPPER cylindrical tracked modes
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. figure:: ../../examples/features/eigenmode_tracking/example_6_C4v_cylindrical_copper/gallery/copper_cylindrical_dispersion.png
   :width: 100%
   :alt: Tracked modal dispersion.

.. figure:: ../../examples/features/eigenmode_tracking/example_6_C4v_cylindrical_copper/gallery/copper_cylindrical_E_modes.png
   :width: 100%
   :alt: Electric fields for every tracked channel.

.. figure:: ../../examples/features/eigenmode_tracking/example_6_C4v_cylindrical_copper/gallery/copper_cylindrical_H_modes.png
   :width: 100%
   :alt: Magnetic fields for every tracked channel.

:download:`Executable script <../../examples/features/eigenmode_tracking/example_6_C4v_cylindrical_copper/tracked_modes.py>`

:download:`Recorded run metadata <../../examples/features/eigenmode_tracking/example_6_C4v_cylindrical_copper/gallery/manifest.json>`

.. _eigenmode_tracking_example_7_C2v_rectangular_dielectric:

Gallery 7: DIELECTRIC rectangular tracked modes
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. figure:: ../../examples/features/eigenmode_tracking/example_7_C2v_rectangular_dielectric/gallery/dielectric_rectangular_dispersion.png
   :width: 100%
   :alt: Tracked modal dispersion.

.. figure:: ../../examples/features/eigenmode_tracking/example_7_C2v_rectangular_dielectric/gallery/dielectric_rectangular_E_modes.png
   :width: 100%
   :alt: Electric fields for every tracked channel.

.. figure:: ../../examples/features/eigenmode_tracking/example_7_C2v_rectangular_dielectric/gallery/dielectric_rectangular_H_modes.png
   :width: 100%
   :alt: Magnetic fields for every tracked channel.

:download:`Executable script <../../examples/features/eigenmode_tracking/example_7_C2v_rectangular_dielectric/tracked_modes.py>`

:download:`Recorded run metadata <../../examples/features/eigenmode_tracking/example_7_C2v_rectangular_dielectric/gallery/manifest.json>`

.. _eigenmode_tracking_example_8_C4v_square_dielectric:

Gallery 8: DIELECTRIC square tracked modes
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. figure:: ../../examples/features/eigenmode_tracking/example_8_C4v_square_dielectric/gallery/dielectric_square_dispersion.png
   :width: 100%
   :alt: Tracked modal dispersion.

.. figure:: ../../examples/features/eigenmode_tracking/example_8_C4v_square_dielectric/gallery/dielectric_square_E_modes.png
   :width: 100%
   :alt: Electric fields for every tracked channel.

.. figure:: ../../examples/features/eigenmode_tracking/example_8_C4v_square_dielectric/gallery/dielectric_square_H_modes.png
   :width: 100%
   :alt: Magnetic fields for every tracked channel.

:download:`Executable script <../../examples/features/eigenmode_tracking/example_8_C4v_square_dielectric/tracked_modes.py>`

:download:`Recorded run metadata <../../examples/features/eigenmode_tracking/example_8_C4v_square_dielectric/gallery/manifest.json>`

.. _eigenmode_tracking_example_9_C4v_cylindrical_dielectric:

Gallery 9: DIELECTRIC cylindrical tracked modes
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. figure:: ../../examples/features/eigenmode_tracking/example_9_C4v_cylindrical_dielectric/gallery/dielectric_cylindrical_dispersion.png
   :width: 100%
   :alt: Tracked modal dispersion.

.. figure:: ../../examples/features/eigenmode_tracking/example_9_C4v_cylindrical_dielectric/gallery/dielectric_cylindrical_E_modes.png
   :width: 100%
   :alt: Electric fields for every tracked channel.

.. figure:: ../../examples/features/eigenmode_tracking/example_9_C4v_cylindrical_dielectric/gallery/dielectric_cylindrical_H_modes.png
   :width: 100%
   :alt: Magnetic fields for every tracked channel.

:download:`Executable script <../../examples/features/eigenmode_tracking/example_9_C4v_cylindrical_dielectric/tracked_modes.py>`

:download:`Recorded run metadata <../../examples/features/eigenmode_tracking/example_9_C4v_cylindrical_dielectric/gallery/manifest.json>`

.. _tracking-crossing-examples:

Crossing-mode galleries
-------------------------

Gallery 10 follows two polarized branches crossing in frequency in an
anisotropic rectangular PEC bore. Gallery 11 shows two persistent square-
guide doublets crossing as axial permittivity changes at fixed 20 GHz.
These focused cases use two and eight channels. Gallery 11 combines
geometry-only native port snapshots with an undriven material-parameter
FDFD sweep and analytical comparisons. At the exact numerical coincidence,
all four input modes are deliberately mixed, and tracking recovers the two
persistent pairs.

In the regenerated 64- and 96-cell parameter sweeps, the maximum relative
propagation-constant error is below 0.000157, the minimum analytical profile
subspace overlap exceeds 0.9999999, and the maximum Maxwell residual is
below 2.2e-12. The recorded sweep includes the deliberately mixed exact
crossing at each mesh's numerical coincidence.

Regenerate them with::

   python examples/features/eigenmode_tracking/example_10_anisotropic_frequency_crossing/tracked_modes.py
   python examples/features/eigenmode_tracking/example_11_C4v_square_persistent_pair_crossing/tracked_modes.py

.. _eigenmode_tracking_example_10_anisotropic_frequency_crossing:

Gallery 10: Two polarized branches crossing in frequency
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. figure:: ../../examples/features/eigenmode_tracking/example_10_anisotropic_frequency_crossing/gallery/frequency_crossing_dispersion.png
   :width: 100%
   :alt: Phase-index branches crossing in the anisotropic guide.

.. figure:: ../../examples/features/eigenmode_tracking/example_10_anisotropic_frequency_crossing/gallery/frequency_crossing_E_modes.png
   :width: 100%
   :alt: Electric fields of the two polarized branches.

.. figure:: ../../examples/features/eigenmode_tracking/example_10_anisotropic_frequency_crossing/gallery/frequency_crossing_H_modes.png
   :width: 100%
   :alt: Magnetic fields of the two polarized branches.

:download:`Executable script <../../examples/features/eigenmode_tracking/example_10_anisotropic_frequency_crossing/tracked_modes.py>`

:download:`Recorded run metadata <../../examples/features/eigenmode_tracking/example_10_anisotropic_frequency_crossing/gallery/manifest.json>`

.. _eigenmode_tracking_example_11_C4v_square_persistent_pair_crossing:

Gallery 11: Persistent doublets crossing in a square guide
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. figure:: ../../examples/features/eigenmode_tracking/example_11_C4v_square_persistent_pair_crossing/gallery/propagation_constants.png
   :width: 100%
   :alt: propagation constants.png

.. figure:: ../../examples/features/eigenmode_tracking/example_11_C4v_square_persistent_pair_crossing/gallery/modal_profiles.png
   :width: 100%
   :alt: modal profiles.png

.. figure:: ../../examples/features/eigenmode_tracking/example_11_C4v_square_persistent_pair_crossing/gallery/before_crossing_E_modes.png
   :width: 100%
   :alt: before crossing E modes.png

.. figure:: ../../examples/features/eigenmode_tracking/example_11_C4v_square_persistent_pair_crossing/gallery/after_crossing_E_modes.png
   :width: 100%
   :alt: after crossing E modes.png

:download:`Executable script <../../examples/features/eigenmode_tracking/example_11_C4v_square_persistent_pair_crossing/tracked_modes.py>`

:download:`Recorded run metadata <../../examples/features/eigenmode_tracking/example_11_C4v_square_persistent_pair_crossing/gallery/manifest.json>`

.. figure:: ../../examples/features/eigenmode_tracking/example_11_C4v_square_persistent_pair_crossing/gallery/before_crossing_H_modes.png
   :width: 100%
   :alt: Magnetic fields before the crossing.

.. figure:: ../../examples/features/eigenmode_tracking/example_11_C4v_square_persistent_pair_crossing/gallery/after_crossing_H_modes.png
   :width: 100%
   :alt: Magnetic fields after the crossing.

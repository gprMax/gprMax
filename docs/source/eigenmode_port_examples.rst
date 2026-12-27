****************************
Worked eigenmode port models
****************************

Use the first model in :doc:`eigenmode_port` to check the setup before
trying the cases here. See :doc:`eigenmode_measurements` for the
normalization and validity checks used when reading the results.

.. contents:: On this page
   :local:
   :depth: 1

Simulation examples
===================

Run these commands from the repository root with gprMax installed in the
active environment. Every model defines ``build_scene()`` without running on
import. Its ``main()`` writes beside the script by default, so the adjacent
no-argument ``plot_results.py`` can find the output. ``--output PATH`` changes
the output stem; update plotting paths if using it. Scripts that expose
``--gpu N`` use it to select a CUDA device; Examples 7 and 8 run on the CPU.
Other backends can be selected through ``gprMax.run``.
The FDFD setup runs on the host before device time stepping. The CPU
results below use single precision for Examples 1–6 and double precision
for Examples 7 and 8. All eight use automatic tracking. They illustrate
the sampled models. Refine the grid and time window for quantitative work.

Example 1: a straight waveguide
-------------------------------

Start with the uniform 2D TM dielectric slab. Both ports monitor its two
guided modes, while port 1 excites mode 1. The 25 mm free-space margins around
the 20 mm core include its evanescent tails. The guide continues through the
x-directed domain PML. Receivers and snapshots illustrate propagation but
are not used for the modal S-parameter calculation.

``Snapshot(..., fileext=".h5")`` requests the HDF5 field arrays consumed by
the plotter. Set the extension explicitly in the Python API; the snapshot
default is VTK-HDF.

:download:`Complete Python model <../../examples/features/eigenmode_ports/example_1_straight_waveguide/straight_waveguide.py>`

Use the three commands in the first two-port workflow above.

Inspect confinement and symmetry in the modal figures, then check that the
waveform fits the time window. ``straight_waveguide_sparameters.png`` should
show mode-1 S21 near 0 dB. In the reference run, mode-1 S11 peaked at
−90.4 dB and the S21 magnitude stayed within 0.00016 dB of 0 dB.
``straight_waveguide_field_propagation.png`` follows twelve ``Ez`` snapshots
through right-PML absorption. Residual ripple depends on grid dispersion,
finite recording time, discretization, and boundary reflections.

.. figure:: ../../images_shared/straight_waveguide_sparameters.png
   :alt: Straight-guide S-parameters showing mode-1 transmission near zero decibels and much smaller reflection and mode conversion.
   :width: 85%

   Example 1: mode 1 transmits through the uniform guide; reflected and
   converted components are much smaller on the plotted scale.

.. figure:: ../../images_shared/straight_waveguide_field_propagation.png
   :alt: Twelve Ez field snapshots showing a pulse travelling from the first port toward the right-hand PML.
   :width: 100%

   The launched ``Ez`` pulse crosses the 2D guide and exits through the
   right-hand PML.

Try ``mode=2`` in the excitation, or refine the mesh and compare S11/S21.
Temporarily requesting ``modes=(1, 2, 3, 4)`` exposes artificial aperture box
modes in this geometry. Inspect their boundary interaction and sensitivity to
aperture size before including additional modes in an analysis.

Example 2: a curved waveguide
-----------------------------

Two cylindrical sectors form a tight 90-degree bend. This example measures
4--8 GHz with 81 DFT bins. Port 2 has equal y coordinates and points in the
negative y direction, into the bend; it monitors the same two guided modes.

:download:`Complete Python model <../../examples/features/eigenmode_ports/example_2_curved_waveguide/curved_waveguide.py>`

.. code-block:: console

   python examples/features/eigenmode_ports/example_2_curved_waveguide/curved_waveguide.py --geometry-only
   python examples/features/eigenmode_ports/example_2_curved_waveguide/curved_waveguide.py
   python examples/features/eigenmode_ports/example_2_curved_waveguide/plot_results.py

``curved_waveguide_sparameters.png`` shows reflection and conversion into the
second output mode. Its largest transmission magnitude was −2.63 dB.
``curved_waveguide_field_propagation.png`` follows the pulse around the bend. Compare with the straight guide over their shared
4--6 GHz range. Increase the bend radius and inspect how reflection and modal
conversion change. If modal profiles exchange character with frequency,
investigate tracking rather than assuming the integer mode label is stable.

.. _eigenmode-horn-example:

Example 3: a pyramidal horn antenna
-----------------------------------

The hollow rectangular feed expands through nine staircased PEC sections.
An internal port with ``matched=True`` launches the fundamental TE10-like
mode over 8–12 GHz.

:download:`Complete Python model <../../examples/features/eigenmode_ports/example_3_antenna_and_farfield/horn_antenna.py>`

The 101-point band has 40 MHz spacing. ``frequencies`` adds four off-grid
half-GHz bins after deduplication, giving 105 modal frequencies. The NTFF
transform uses just nine of those bins. ``anchors="auto"`` selects solve frequencies for the TE10-like field,
including the significant pulse spectrum. A below-cutoff
guard anchor may warn and remain only in the monitor reference bank; it is
excluded from one-watt source synthesis.

.. code-block:: console

   python examples/features/eigenmode_ports/example_3_antenna_and_farfield/horn_antenna.py --geometry-only
   python examples/features/eigenmode_ports/example_3_antenna_and_farfield/horn_antenna.py
   python examples/features/eigenmode_ports/example_3_antenna_and_farfield/plot_results.py

Inspect the feed polarization and geometry before the 3D run. The plotter
writes ``horn_sparameters.png``, ``horn_farfield_3d.png``, and
``horn_principal_planes.png``. The main beam should point along +x. The xz
cut is the E-plane and xy is the H-plane for the launched polarization.
At 10 GHz the run gave S11 of −16.92 dB, directivity of 14.04 dBi and
peak realized gain of 13.95 dBi along +x.

For antenna gain, enclose the antenna and feed aperture with the NTFF
surface. Keep its faces in the homogeneous background and clear of metal
and PML. KSIR requires all six physical faces. Use a rectangular transform
window and include each physical port, including passive ports, in
``NTFFAntennaPorts``.

Directivity describes the radiation pattern; gain includes radiation
efficiency, and realized gain also includes feed mismatch. The closed surface
is possible because the region behind the physical feed is homogeneous air.
Refine the mesh and vary the NTFF surface, feed length, auxiliary PML, and
time window before using the values quantitatively.

.. figure:: ../../images_shared/horn_principal_planes.png
   :alt: Simulated horn E-plane and H-plane radiation cuts at ten gigahertz, comparing directivity, gain, and realized gain.
   :width: 100%

   Example 3: the horn's principal-plane patterns at 10 GHz. The main beam
   points along +x, at zero degrees in both cuts.

Example 4: the complete dominant-mode S matrix
----------------------------------------------

A microstrip with a central 2 mm series gap provides nontrivial reflection
and transmission. One dominant quasi-TEM mode is monitored at each port.
``build_scene()`` returns both the scene and its two-case ``EigenmodeStudy``.
The cases change the same excitation object between ports 1 and 2.

:download:`Complete Python model <../../examples/features/eigenmode_ports/example_4_complete_s_matrix/complete_s_matrix.py>`

.. code-block:: console

   python examples/features/eigenmode_ports/example_4_complete_s_matrix/complete_s_matrix.py --geometry-only
   python examples/features/eigenmode_ports/example_4_complete_s_matrix/complete_s_matrix.py
   python examples/features/eigenmode_ports/example_4_complete_s_matrix/plot_results.py

The aggregate ``complete_s_matrix_study.h5`` contains the 2 by 2 matrix at
101 frequencies from 4 to 8 GHz. The second FDTD case reuses the first build's
geometry and modal basis. The solver retains all measured incident waves,
including those at nominally passive channels, and solves ``B = S A``.
Incomplete or ill-conditioned incident bases invalidate the affected matrix
bins while retaining the measured matrices and diagnostics.

``complete_s_matrix.png`` plots magnitude and phase for all four entries.
All 101 frequencies passed the power-wave checks. The stored complex
values agreed exactly for both S21 and S12 and for S11 and S22 on this
symmetric grid. To resume an interrupted study, pass
``--restart 2`` with the same output stem and an existing compatible aggregate.

Example 5: a phased array and active S-parameters
-------------------------------------------------

Four open apertures with matched feeds lie 18 mm apart along y. All four
channels are driven in one run, with equal amplitudes and a constant -108
degree progressive phase. Each port uses a single 10 GHz modal anchor: this
example demonstrates array excitation with a fixed reference profile rather
than a converged broadband modal interpolation study.

:download:`Complete Python model <../../examples/features/eigenmode_ports/example_5_phased_array/phased_array.py>`

.. code-block:: console

   python examples/features/eigenmode_ports/example_5_phased_array/phased_array.py --geometry-only
   python examples/features/eigenmode_ports/example_5_phased_array/phased_array.py
   python examples/features/eigenmode_ports/example_5_phased_array/plot_results.py

Ten uniform modal bins plus exact 9, 10, and 11 GHz values produce thirteen
output frequencies. NTFF uses the five integer-GHz bins and stores the dense
one-degree xy-plane cut. Total radiated power for directivity and gain comes
from an internal full-sphere quadrature, even though only the cut is saved.

``phased_array_active_sparameters.csv`` and HDF5 ``active_S`` describe this
coherent array state. Active reflection at channel q is its outgoing wave
divided by its measured incident wave, so it depends on all drive weights.
It is not an independent column of the S matrix. Use separate study cases to
recover the matrix.

The array-factor target is approximately 30 degrees from +x toward +y at
10 GHz. On the one-degree angular grid the simulated beam peaked at
35°, 32°, 28°, 25° and 23° for 8, 9, 10, 11 and 12 GHz, respectively.
A fixed phase increment produces beam squint. Aperture patterns, mutual
coupling and the grid can also shift the simulated peak. Try true delays through ``delay_s`` and compare the
frequency dependence. Keep each delayed pulse within the recording window.

Example 6: near and below cutoff
--------------------------------

The 6 mm wide air-filled rectangular guide has analytical TE10 cutoff near
24.9827 GHz. Seven of its 100 requested DFT points lie below cutoff.
Explicit anchors sample every below-cutoff bin, the first nine propagating
bins, and more widely spaced points thereafter. Additional candidates cover
the automatic pulse's transition spectrum.

:download:`Complete Python model <../../examples/features/eigenmode_ports/example_6_near_cutoff/near_cutoff.py>`

.. code-block:: console

   python examples/features/eigenmode_ports/example_6_near_cutoff/near_cutoff.py --geometry-only
   python examples/features/eigenmode_ports/example_6_near_cutoff/near_cutoff.py
   python examples/features/eigenmode_ports/example_6_near_cutoff/plot_results.py

``near_cutoff_sparameters.png`` compares coefficient-valid S11/S21 and the
analytical uniform-guide attenuation and phase. Shading identifies the
below-cutoff region. There, ``coefficient_valid_S`` may be true while
``power_wave_valid_S`` is false. The decaying field coefficient is useful,
but its squared magnitude is not transported real power. At exact cutoff
the forward/backward basis coalesces: inspect conditioning, move the DFT grid,
and refine the anchor sampling to check sensitivity.

.. figure:: ../../images_shared/near_cutoff_sparameters.png
   :alt: Near-cutoff S-parameter magnitude and unwrapped phase, with below-cutoff frequencies shaded and an analytical TE10 comparison.
   :width: 85%

   Example 6: the shaded frequencies lie below TE10 cutoff. The plotted
   generalized coefficient can describe a decaying field there, but not a
   transported real-power ratio.

Example 7: automatic circular TE11 tracking
-------------------------------------------

The default tracker detects the TE11 pair at both ports. Inspect the
geometry-only fields, then excite mode 1 (x) or mode 2 (y) and
plot the co- and cross-polarized reflection and transmission. The source
has a matched feed and the receiving end continues into a PML.
See :ref:`eigenmode-example-7` for the complete workflow and both polarization
results.

.. code-block:: console

   python examples/features/eigenmode_ports/example_7_auto_degenerate_te11/auto_degenerate_te11.py --geometry-only
   python examples/features/eigenmode_ports/example_7_auto_degenerate_te11/auto_degenerate_te11.py --mode 1
   python examples/features/eigenmode_ports/example_7_auto_degenerate_te11/plot_results.py --mode 1

:download:`Complete Python model <../../examples/features/eigenmode_ports/example_7_auto_degenerate_te11/auto_degenerate_te11.py>`
and :download:`equivalent hash input <../../examples/features/eigenmode_ports/example_7_auto_degenerate_te11/auto_degenerate_te11.in>`.

The two profiles below come from the geometry-only run. Both modes use
the same anchor frequencies and have orthogonal electric polarizations.

.. figure:: ../../images_shared/te11_mode1.png
   :alt: Automatically detected TE11 mode 1 with electric field along x.
   :width: 100%

   TE11 mode 1 has global x electric polarization.

.. figure:: ../../images_shared/te11_mode2.png
   :alt: Automatically detected TE11 mode 2 with electric field along y.
   :width: 100%

   TE11 mode 2 has global y electric polarization.

Example 8: automatic crossing in a square anisotropic bore
----------------------------------------------------------

A square PEC guide filled with ``diag(2.25, 1, 1)`` has TE10 and TE02
branches whose raw eigenvalue ranks exchange. Both ports automatically
track channels 3 and 4 through that crossing. Inspect the modal fields,
launch either channel, then check modal S11/S21 and the off-centre probe's
polarization. See :ref:`eigenmode-example-8` for both launched-mode runs
and the tracking diagnostics.

.. code-block:: console

   python examples/features/eigenmode_ports/example_8_C2v_square_anisotropic_crossing/auto_mode_crossing.py --geometry-only
   python examples/features/eigenmode_ports/example_8_C2v_square_anisotropic_crossing/auto_mode_crossing.py --mode 3
   python examples/features/eigenmode_ports/example_8_C2v_square_anisotropic_crossing/plot_results.py --mode 3

:download:`Complete Python model <../../examples/features/eigenmode_ports/example_8_C2v_square_anisotropic_crossing/auto_mode_crossing.py>`.

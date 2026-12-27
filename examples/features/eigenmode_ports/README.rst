=======================
Eigenmode port examples
=======================

To compare matched FDTD and DGTD ports, run
``python examples/features/eigenmode_ports/matched_contact.py`` from the
repository root with the DGTD dependencies installed. The input port
touches a dielectric in a parallel-plate guide. The script compares an
internal cut with air behind it and an exterior cut with no rear cells.
The step back to air 24 mm downstream gives a known reflection. Results
are saved under ``matched_contact`` or the folder specified by ``--output``.
At 1.5 GHz the internal and exterior runs agreed to six decimal places
for the reflection magnitude. FDTD gave 0.331842 and DGTD gave 0.333334,
compared with the analytical result of one third.

The eight numbered examples in ``docs/source/eigenmode_port.rst`` use
automatic tracking, the default on eigenmode ports.

``example_1_straight_waveguide``
    Start here. Inspect the two physical guided modes, calculate multimode S11
    and S21, and learn how artificial PEC-boundary modes can appear.

``example_2_curved_waveguide``
    Repeat the workflow for a tight bend and observe reflection and conversion
    from the launched mode into other monitored modes.

``example_3_antenna_and_farfield``
    Feed a pyramidal horn through a rectangular-waveguide eigenmode port and
    matched termination. Calculate S11 and antenna patterns using a closed NTFF
    surface.

``example_4_complete_s_matrix``
    Drive the dominant quasi-TEM mode at each end of a gapped microstrip in one
    study, assemble its complete 2 by 2 S matrix without rebuilding, and
    compare the magnitude and phase of ``S21`` and ``S12`` for reciprocity.

``example_5_phased_array``
    Drive four waveguide antenna elements with a progressive phase and plot
    both driven-port active S-parameters and a dense xy-plane far-field cut
    that demonstrates beam squint.

``example_6_near_cutoff``
    Resolve TE10 immediately above and below cutoff with dense, branch-aware
    anchor points and distinguish coefficient validity from power-wave
    validity.

``example_7_auto_degenerate_te11``
    Inspect the automatically detected TE11 pair in a circular guide.
    Compare co- and cross-polarized S11 and S21 for x and y launches.

``example_8_C2v_square_anisotropic_crossing``
    Follow two modes through a crossing and verify that each retains its
    polarization when the eigenvalue order changes.

Example 7 uses ``verification="fast"`` and ``plot_fields=True`` for quick
inspection. Its geometry-only run shows dispersion and modal fields before
running a driven simulation. Separate geometry-only galleries and crossing
examples are under ``examples/features/eigenmode_tracking``.

Run every command below from the repository root. Each model exposes a
``build_scene()`` function and uses ``gprMax.run`` directly. Output defaults
to the script directory so the no-argument plotter can find it. Pass
``--geometry-only`` to inspect the modal fields and pulse, or ``--output PATH``
to change the output stem. Examples 1–6 accept ``--gpu N`` for CUDA.
Examples 7 and 8 run on the CPU in double precision. Example 4 defines
its study cases in Python and accepts ``--restart N``.

Eigenmode outputs use ``reference_basis_valid``,
``power_basis_valid``, ``coefficient_valid``, ``power_wave_valid``, and the
corresponding S/active-S/study masks to distinguish reference eligibility,
conditioned modal coefficients, and physical power waves.

Example 1
=========

.. code-block:: console

    python examples/features/eigenmode_ports/example_1_straight_waveguide/straight_waveguide.py --geometry-only
    python examples/features/eigenmode_ports/example_1_straight_waveguide/straight_waveguide.py
    python examples/features/eigenmode_ports/example_1_straight_waveguide/plot_results.py

Example 2
=========

.. code-block:: console

    python examples/features/eigenmode_ports/example_2_curved_waveguide/curved_waveguide.py --geometry-only
    python examples/features/eigenmode_ports/example_2_curved_waveguide/curved_waveguide.py
    python examples/features/eigenmode_ports/example_2_curved_waveguide/plot_results.py

Example 3
=========

The 3D horn is more expensive than Examples 1 and 2.

.. code-block:: console

    python examples/features/eigenmode_ports/example_3_antenna_and_farfield/horn_antenna.py --geometry-only
    python examples/features/eigenmode_ports/example_3_antenna_and_farfield/horn_antenna.py
    python examples/features/eigenmode_ports/example_3_antenna_and_farfield/plot_results.py

Example 4
=========

.. code-block:: console

    python examples/features/eigenmode_ports/example_4_complete_s_matrix/complete_s_matrix.py
    python examples/features/eigenmode_ports/example_4_complete_s_matrix/plot_results.py

Example 5
=========

.. code-block:: console

    python examples/features/eigenmode_ports/example_5_phased_array/phased_array.py --geometry-only
    python examples/features/eigenmode_ports/example_5_phased_array/phased_array.py
    python examples/features/eigenmode_ports/example_5_phased_array/plot_results.py

Example 6
=========

.. code-block:: console

    python examples/features/eigenmode_ports/example_6_near_cutoff/near_cutoff.py --geometry-only
    python examples/features/eigenmode_ports/example_6_near_cutoff/near_cutoff.py
    python examples/features/eigenmode_ports/example_6_near_cutoff/plot_results.py

Example 7
=========

The tracker discovers the circular TE11 pair without a ``degenerate`` setting.
The omitted ``mode_polarizations`` setting defaults the pair to global x/y
directions. Set ``mode_polarizations="y"`` for y and −x instead.
If ``modes`` is changed to ``(1,)``, the partner is still solved internally for
subspace transport but is not added as a public monitor channel. Two ports on
the straight guide expose co- and cross-polarized S11 and S21.

The air bore is carved after the PEC volume. With ``averaging="y"``, PEC wins
at electric-field samples shared with the remaining wall. With
``averaging="n"``, air wins at the samples the bore writes, including shared
wall samples it touches. Both settings work because the mode solver reads
the same final assignments as FDTD, but they can change the effective bore
size and cutoff. Explicit frequency anchors resolve the modal impedance
between 20 and 24 GHz. The matched feed and the output use 16-cell PMLs.
The equivalent hash input, ``auto_degenerate_te11.in``, launches mode 1.
In the double-precision CPU runs, both launches gave a peak co-polarized
S11 of −74.46 dB. All 41 frequency bins passed the power-wave checks.

.. code-block:: console

    python examples/features/eigenmode_ports/example_7_auto_degenerate_te11/auto_degenerate_te11.py --geometry-only
    python examples/features/eigenmode_ports/example_7_auto_degenerate_te11/auto_degenerate_te11.py --mode 1
    python examples/features/eigenmode_ports/example_7_auto_degenerate_te11/plot_results.py --mode 1
    python examples/features/eigenmode_ports/example_7_auto_degenerate_te11/auto_degenerate_te11.py --mode 2
    python examples/features/eigenmode_ports/example_7_auto_degenerate_te11/plot_results.py --mode 2

Example 8: square anisotropic branch crossing
=============================================

The guide has a square 16 × 16 mm bore. Both ports use automatic tracking of
channels 3 (TE02, Ex) and 4 (TE10, Ey). Their raw ranks exchange near
14.416 GHz on this mesh. Inspect the geometry, then launch each mode
and plot S11/S21 and the interior receiver polarization. The
`Example 8 guide <example_8_C2v_square_anisotropic_crossing/README.rst>`_
includes the commands and recorded plots.

Geometry-only mode tracking
===========================

The first nine `mode tracking examples <../eigenmode_tracking/README.rst>`_ cover
rectangular, square, and cylindrical PEC/copper guides and open dielectric
cores with native E/H galleries. Cases 10 and 11 explore crossings in
frequency and permittivity. All eleven run without time stepping.

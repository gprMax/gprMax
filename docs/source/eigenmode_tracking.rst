.. _eigenmode-tracking:
.. _eigenmode-mode-tracking:

************************
Eigenmode tracking guide
************************

Use automatic tracking for broadband ports in structures with degenerate
modes, anisotropic materials or open transverse boundaries. A mode can
change rank at a crossing, and a degenerate pair can rotate between solves.
In an open guide, even a consistently tracked field may reach the
artificial edge of the port. Tracking follows the
fields across frequency. Verification tests their sensitivity to the mesh
and aperture. For port placement and excitation, see :doc:`eigenmode_port`.
For the field comparisons and residuals, see :doc:`eigenmode_tracking_theory`.

.. contents:: On this page
   :local:
   :depth: 2

First run with two tracked modes
================================

Start with two modes whose identities are easy to check. In a 40 mm
wide air guide the two lowest TM modes propagate from 9 to 10 GHz.
One has a single transverse lobe and the other has two. The third
cuts on near 11.25 GHz. This closed guide gives a baseline before
tackling a crossing or a degenerate pair.

Run this complete FDTD script with gprMax installed. It monitors two
modes at each port and excites only the first at port 1. The frequency
band selects the output samples. The tracker can solve at additional
frequencies to follow the shapes between samples.

.. code-block:: python

   from math import inf
   import gprMax as g
   import h5py
   import numpy as np

   s = g.Scene()
   s.add(g.Domain(p1=(0.160, 0.040, inf)))
   s.add(g.DomainMode("TM"))
   s.add(g.Discretisation(p1=(0.001,) * 3))
   s.add(g.PMLThickness(thickness=(10, 0, 0, 10, 0, 0)))
   s.add(g.TimeWindow(time=5e-9))
   s.add(g.EigenmodeBand(id="band", fmin=9e9, fmax=10e9, points=11))
   for port, x, direction in [(1, 0.040, "+"), (2, 0.120, "-")]:
       s.add(g.EigenmodePort(
           port=port, p1=(x, 0, 0), p2=(x, 0.040, inf),
           direction=direction, modes=(1, 2), tracking="auto", anchors="auto",
           plot_fields=False,
       ))
   s.add(g.EigenmodeExcitation(port=1, mode=1, waveform="auto"))
   g.run(scenes=[s], outputfile="tracked", hide_progress_bars=True)

   with h5py.File("tracked.h5", "r") as out:
       for name in ("port1", "port2"):
           track = out["eigenmode_ports/" + name + "/mode_tracking"]
           valid = track["numerical_valid"][:]
           overlap = track["tracking_overlaps"][:]
           print(name, "anchors and modes", valid.shape)
           print("All numerical checks passed", valid.all())
           print("Lowest overlap by mode", np.min(overlap, axis=0))
           print("Unresolved intervals", len(track["unresolved_interval_modes"]))

**Read the diagnostics in this order.**

#. Inspect ``numerical_valid``. Its rows correspond to solved frequencies
   and its columns to tracked modes. A failed solve needs attention even
   if adjacent fields look alike.
#. Inspect ``tracking_overlaps`` by column. Values close to one indicate
   similar successive fields. High overlap alone cannot establish mesh
   convergence or predict transmitted power.
#. Check ``unresolved_interval_modes``. If it has entries, inspect
   ``unresolved_interval_lower_frequency`` and
   ``unresolved_interval_upper_frequency`` before interpreting that part
   of the band. Compare the field plots and inspect nearby cutoffs.

A CPU run produced 16 solved frequencies for 11 requested output bins,
two valid columns, minimum overlaps above 0.998 and no unresolved
intervals at either port. The anchor count can change with refinement.

**Try one change.** Set ``plot_fields=True`` on both ports and check the
one- and two-lobe patterns. To test resolution, halve the cell size
and double the two nonzero PML counts so the absorber stays 10 mm deep.
Compare the effective indices at common frequencies. Stable labels
and converged propagation constants answer different questions.

Tracking a degenerate pair in a circular guide
==============================================

In the circular guide of :ref:`eigenmode-example-7`, the two fundamental
TE11 modes have the same propagation constant. One channel should launch
an x-polarized wave and the other a y-polarized wave. Give the source and
receiving ports the same mode and tracking settings. This fragment uses the
geometry and frequency band of the runnable example below.

.. code-block:: python

   anchors = (16.9e9, 20e9, 21e9, 22e9, 23e9, 24e9, 27.1e9)
   feed = {"length_cells": 32, "pml_cells": 16, "source_clearance_cells": 4}
   for port, z, direction in ((1, 0.024, "+"), (2, 0.064, "-")):
       scene.add(gprMax.EigenmodePort(
           port=port, p1=(0.001, 0.001, z), p2=(0.015, 0.015, z),
           direction=direction, modes=(1, 2), anchors=anchors,
           verification="fast", plot_fields=True, matched=feed if port == 1 else False,
       ))

Run the example from the repository root to inspect the fields before
time stepping.

.. code-block:: console

   python examples/features/eigenmode_ports/example_7_auto_degenerate_te11/auto_degenerate_te11.py --geometry-only

Look at both field plots. The two branches share a dispersion curve, but
their transverse electric fields should retain distinct x and y orientations
at both ports. Selecting mode 1 in ``EigenmodeExcitation`` then drives the
first polarization. This closed-guide example uses the default
``verification="fast"``. It checks the solved fields on the original
cross-section without additional verification solves.

Set ``verification="full"`` for an open guide or when you need to test
mesh convergence. It requests a finer transverse mesh and, for an open guide, two larger
windows. Automatic mesh refinement of an SIBC wall is unavailable. Refine
the model mesh in a separate run to test that wall. Leave enough space outside the
aperture and clear of PML for both comparisons. A change in field shape or
propagation constant as the window grows can reveal a box mode or a
physical mode whose field extends beyond the original aperture.

Tracking input arguments
========================

Pass these arguments to ``gprMax.EigenmodePort``. The aperture, propagation
direction, and port identifier are configured as in :doc:`eigenmode_port`.
The first table covers channel selection and basis construction; the next
table lists every ``EigenmodeTrackingConfig`` control.

.. list-table:: Port arguments used by tracking
   :header-rows: 1
   :widths: 23 18 59
   :class: api-parameters

   * - Argument
     - Default
     - Use
   * - ``modes``
     - Required
     - Public channel indices, or a positive integer count. With automatic tracking these labels refer to the anchor nearest the band center, then follow the matched fields. Internal partners do not add public channels.
   * - ``anchors``
     - ``"auto"``
     - Initial solve frequencies in Hz. One positive frequency fixes the basis. With an increasing sequence or automatic selection, the tracker can insert solves to resolve ambiguous assignments or interpolation errors.
   * - ``tracking``
     - ``"auto"``
     - Follow fields through rank changes, detect degenerate groups and refine ambiguous intervals. Use ``"legacy"`` for solver ordering and manual groups. A ``degenerate`` declaration with no tracking option retains legacy behaviour.
   * - ``verification``
     - ``"fast"``
     - With automatic tracking, ``"full"`` requests finer-grid and open-window comparisons where available; ``"fast"`` checks residuals and edge fields without those extra solves.
   * - ``tracking_config``
     - ``None``
     - An ``EigenmodeTrackingConfig`` instance or mapping overriding the numerical controls in the next table. Omitted fields keep their defaults.
   * - ``mode_polarizations``
     - ``None``
     - Optional single transverse axis or real three-vector. Its orthogonal partner is inferred using the positive port normal. Applied after subgroup resolution with automatic tracking, or to declared pairs with legacy tracking. Shared direction pairs in either tracker and legacy mode/group mappings are deprecated and will be removed in gprMax 5.0.
   * - ``degenerate``
     - ``None``
     - Legacy groups such as ``(1, 2)`` or ``((1, 2), (3, 4))``. Members must be requested in ``modes``. Automatic tracking detects groups and ignores this argument.
   * - ``plot_fields``
     - ``None``
     - ``True`` writes dispersion and modal-field plots in all runs; ``False`` suppresses them; ``None`` writes them in geometry-only runs.

Use the Python API to prescribe polarization vectors. Keep the same basis
convention at both ports when comparing channel coefficients.

Advanced thresholds and limits
------------------------------

Most users can leave these settings at their defaults. Inspect the fields and
geometry before relaxing a threshold to suppress a warning. Pass
``tracking_config=gprMax.EigenmodeTrackingConfig(...)`` or a mapping to
override the defaults below. Omitted fields keep their defaults. Thresholds are dimensionless. Integer controls count candidates, refinement
steps or additional solves. Automatic tracking uses the full configuration.
Legacy degenerate groups also use the mixed-mode residual tolerance.
Thresholds must be finite and in ``(0, 1]``; ``extra_candidates`` and
``max_depth`` are nonnegative integers, and ``max_solves`` is a positive integer.

.. list-table:: EigenmodeTrackingConfig
   :class: api-parameters
   :header-rows: 1
   :widths: 25 15 60

   * - Parameter
     - Default
     - Meaning
   * - ``residual_tolerance``
     - ``1e-7``
     - Common maximum relative residual for input eigenpairs, mixed reduced vectors, and available reconstructed-field checks. Eigenvalue-gap, propagation, and power checks also apply.
   * - ``beta_drift_tolerance``
     - ``1e-3``
     - Maximum normalized propagation-constant drift in mesh/window verification.
   * - ``verification_overlap``
     - ``0.999``
     - Minimum squared field overlap, or smallest squared principal subspace overlap, in verification comparisons.
   * - ``edge_fraction_max``
     - ``1e-3``
     - Maximum fraction of the squared E/H field norm in the outer edge strip (10% of each transverse extent, at least one cell) used as confinement evidence at artificial boundaries.
   * - ``tracking_overlap``
     - ``0.8``
     - Minimum squared field/subspace overlap for a candidate match. This is distinct from the stricter verification overlap.
   * - ``assignment_margin``
     - ``0.02``
     - Minimum total-cost advantage over an alternative one-to-one assignment for an individual-mode match.
   * - ``subspace_margin``
     - ``0.02``
     - Minimum separation of the squared projection scores of the last selected and first excluded members when extracting a subgroup from a larger cluster.
   * - ``unmatched_cost``
     - ``0.65``
     - Cost of leaving an individual mode unmatched rather than forcing a poor match.
   * - ``cluster_gap``
     - ``1e-5``
     - Relative eigenvalue gap for candidate clusters. It does not relax the stricter ``1e-8`` degeneracy condition for mixing fields.
   * - ``extra_candidates``
     - ``4``
     - Additional internal eigenpairs requested per solve, subject to solver size, to find competing branches or missing partners.
   * - ``midpoint_refinement``
     - ``True``
     - Subdivide wide automatic anchor intervals in the measurement band and refine intervals that fail the midpoint test. When false, skip the initial subdivision and only warn about interpolation errors. Ambiguous matches can still trigger solves.
   * - ``midpoint_tolerance``
     - ``3e-4``
     - Maxwell residual threshold for intervals overlapping the measurement band. Intervals wholly outside the band use ten times this threshold. Only channels eligible for excitation at both ends enter the test.
   * - ``max_depth``
     - ``8``
     - Maximum adaptive refinement steps for resolving identity or interpolation; ``0`` disables these extra frequency solves.
   * - ``min_relative_step``
     - ``1e-5``
     - Stop refining an interval when its width divided by its midpoint frequency reaches this threshold.
   * - ``max_solves``
     - ``200``
     - Budget for additional adaptive and verification solves per port. Required primary anchors are retained independently of this budget.

To check interpolation without adding solves for high residuals, pass the
following configuration to the port.

.. code-block:: python

   tracking_config = gprMax.EigenmodeTrackingConfig(midpoint_refinement=False)
   # Pass tracking_config=tracking_config to EigenmodePort.

Set ``midpoint_tolerance`` to override the threshold for both warnings and
refinement.

Compared with released 4.0.1, the general residual default increases from
``1e-8`` to ``1e-7``. Mixed-mode acceptance now uses this setting instead of
the previous fixed ``1e-9`` limit, including legacy degenerate groups. Set
``residual_tolerance=1e-9`` to retain that mixed-mode limit; this also tightens
the other residual checks. See :doc:`eigenmode_tracking_theory` for the
additional reconstructed Maxwell-residual checks.

The equivalent hash options use the field names directly, without a
``tracking_config`` prefix:

.. code-block:: none

   #eigenmode_port: 1 0.02 0.005 0 0.02 0.075 inf + 1,2 auto y midpoint_refinement=false

Following a channel across the band
===================================

At an **anchor** the port solves for a set of **candidate** modes. A
**branch** connects fields belonging to the same channel across anchors.
Choosing ``anchors="auto"`` sets the primary solve frequencies. Choosing
``tracking="auto"`` sets how to connect the solutions, whether the primary
frequencies were chosen automatically or supplied explicitly.

.. figure:: ../../images_shared/mode_tracking_workflow.svg
   :width: 100%
   :alt: Tracking workflow from independent solves through association and basis selection to a checked field bank.

   Association establishes continuity; basis selection supplies reproducible
   E/H fields for interpolation. Extra candidates and midpoint solves help
   resolve ambiguous matches.

The mode number you request identifies a channel at the anchor nearest
the band centre. With automatic tracking, gprMax follows that channel
towards both band edges. If two modes share a propagation constant, their
individual field plots can rotate from one solve to the next. The tracker
first follows the pair as a whole and then chooses fields for its channels.

If neighbouring anchors give competing matches, the tracker can solve
halfway between them and try again. Even a correctly matched channel can
change shape too rapidly for interpolation. By default the port solves at
the midpoint if the interpolated fields exceed the Maxwell residual limit.
Both kinds of refinement draw on the same solve budget. See
:ref:`tracking-midpoint-theory` for the residual and stopping rules.

The candidate-cluster gap and the mixing tolerance serve different purposes.
``cluster_gap`` searches for nearby branches; the stricter eigenvalue-spread
and residual checks decide whether their fields may be combined. Increasing
``cluster_gap`` alone does not enable approximate mixing of split modes.

Recognizing crossings, degeneracy and window truncation
=======================================================

When mode numbers swap: a crossing in an anisotropic guide
----------------------------------------------------------

An anisotropic dielectric can affect x- and y-polarized fields differently.
Their propagation constants can therefore cross as frequency changes, as in
:ref:`eigenmode-example-8`. The fields remain distinguishable, but their order
in the solver's list changes. For example:

.. list-table:: Why the raw solution number is not a reliable mode identity
   :class: api-parameters
   :header-rows: 1

   * - Frequency
     - First solution in the sorted list
     - Second solution in the sorted list
   * - Below a crossing
     - Mostly x-polarized
     - Mostly y-polarized
   * - Above the crossing
     - Mostly y-polarized
     - Mostly x-polarized

If the source simply took the first solution at every anchor, its polarization
would switch at the crossing. Interpolating those fields would blend two
different channels. A receiver using the same mistaken numbering could then
report an apparent change in transmission or coupling between modes.

Automatic tracking compares the **field patterns**, as well as how their
propagation constants change. In this example it connects the x-like field
below the crossing to the x-like field above it, even when its raw solution
number changes. The selected channel follows one curve *through* the crossing
instead of jumping to the other curve. Distinct modes retain their own
propagation constants; tracking does not average them together.

In the plots, follow one label across neighbouring frequencies: its field
should change consistently. A crossing in the dispersion plot is not itself
an error.

An **avoided crossing** looks different: two propagation curves approach
each other, turn apart, and leave a gap. As you follow either curve, its
field pattern can gradually change from resembling one mode family to
resembling the other. The changing pattern can be the correct solution of
the waveguide equations. Tracking follows that valid branch through the
change; forcing it to keep its original appearance can produce an invalid
field.

For example, a smooth circular dielectric guide can have an exact crossing
that becomes an avoided crossing when its boundary is represented by a
Cartesian staircase. The :ref:`TE03/HE42 validation example
<tracking-circular-avoided-crossing>` shows this effect and explains why
mixing the numerical branches back into pure analytical patterns fails the
field-equation checks. This differs from an arbitrary rotation of an exactly
degenerate pair, which can be corrected without changing the physical modes.

When polarization rotates arbitrarily: the circular TE11 pair
-------------------------------------------------------------

A circular waveguide has two TE11 modes with the same propagation constant.
One can be chosen x-polarized and the other y-polarized. Because they are
**degenerate** (they share that propagation constant), rotated combinations
are equally valid solutions.

An eigensolver might return x/y fields at one anchor and two diagonal fields
at the next. Nothing in the circular guide has rotated: the solver has simply
chosen different representatives of the same pair. Interpolating the first
returned field at each frequency would make the source polarization vary
across the pulse's band. Measured coupling into the other polarization could
then reflect this choice of fields rather than a physical effect.

Automatic tracking recognizes the pair and aligns it **as a pair**. In
:ref:`eigenmode-example-7`, it chooses x/y directions consistently at the
anchors, so a selected input polarization keeps its meaning across the band.
The pair does not need to be declared with ``degenerate``, and
``mode_polarizations`` is optional. Supply ``"y"`` when you want y/-x
directions instead of x/y, and use the same choice at both ports.

Even if you request only ``modes=(1,)``, the tracker can solve the second member
internally to align the pair. That internal partner does not add another public
input or output channel. Alignment is only allowed when the modes really can
be mixed without breaking their field equations. Two nearby modes with
different, resolved propagation constants stay separate.

When the port truncates an open guide
-------------------------------------

A coplanar waveguide has a field that extends into the surrounding air.
A finite port can cut off that field or support a mode of the artificial
box itself. Both can satisfy the discrete eigenproblem and have smooth
dispersion curves. The practical test is to change the aperture while
keeping the physical guide fixed.

With ``verification="full"``, the tracker compares the fields and propagation
constant on a finer mesh and, for open guides, on two larger windows drawn
from the model. It also measures the field near the window edges. A warning
identifies a sensitive profile. A mode with a valid solution, confident
assignment and positive forward power remains available for excitation.

For a low-frequency mode with a long tail, enlarge the aperture and leave
enough non-PML exterior geometry for the comparisons. Check the effective
index, field shape and measured scattering as the aperture grows. For an
impedance ground plane, also check how much of the lossy surface lies inside
the window. See :ref:`sibc-port-aperture` for the microstrip example.

Choosing fields within a degenerate group
=========================================

.. _eigenmode-degeneracy-explained:

What degeneracy means for a port
--------------------------------

Two modes are **degenerate** when they have the same propagation constant
at a given frequency but independent field patterns. They accumulate the
same propagation phase along a uniform guide. This does not mean that they
are duplicate results or that only one should be kept: they represent two
independent channels that the guide can carry.

The circular TE11 pair is a familiar example. An ideal circular guide has
no preferred transverse direction. One TE11 pattern can be oriented with
its overall electric polarization along y and another along x. Rotated
combinations, such as two diagonal polarizations, describe the same pair
equally well. The chosen pair of patterns is called a **basis**. Changing
the basis changes how we label and combine the channels, not the guide.

Automatic groups and legacy declarations
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Use ``tracking="auto"`` to find the group and select its fields. In a
symmetric circular guide the tracker can identify a pair whose members
transform into one another under a quarter turn. For the fundamental pair,
``mode_polarizations="y"`` assigns the first channel to y and infers the
partner direction from the positive port normal. Apply the same choice at
the receiver. See :ref:`tracking-symmetry-options` for the exact eligibility
conditions.

With ``tracking="legacy"``, declare the complete pair with
``degenerate=(1, 2)``. Supply ``mode_polarizations`` to prescribe the
directions. With no prescribed direction, interpret the pair according to
the legacy basis reported for the model.

Each requested member is a channel. Use ``EigenmodeExcitation`` to choose
which one to launch. Measuring a complete scattering matrix requires an
independent excitation for each input channel.

Near equality alone is not enough to justify mixing. For example, an
elliptical guide can split the circular pair into modes with different
propagation constants. Those modes accumulate different phases, and a
combination can change polarization as it travels. That is physical beating,
which should be represented using independent modes. gprMax accepts exact
or numerically unresolved degeneracy for mixing. It rejects resolved splitting
in a declared group and keeps split automatic branches separate; the
thresholds and alignment method are in :ref:`eigenmode-degenerate-theory`.

.. _tracking-separation-explained:

How automatic tracking separates a degenerate group
---------------------------------------------------

Suppose a square guide has two TE and two TM modes with the same
propagation constant. The solver can return mixtures of all four.
Automatic tracking compares the electric and magnetic fields along the
guide to recover the TE and TM families. Within each family it compares
how the fields vary across the guide. For example, a pattern varying
mainly along x can be distinguished from one varying mainly along y.

If several patterns still share these properties, gprMax tests whether
reflections or rotations of the sampled guide distinguish them. A pair can
have different mirror parities even when its two fields vary equally along
both axes. Symmetry can also select a different basis from the gradient
comparison. gprMax uses the gradient comparison first, then tests symmetry
within compatible groups. A failed symmetry check leaves the previous
field separation in place.

Some channels can be identified only as members of a group. The tracker
then chooses fields that vary smoothly between anchors within that group.
Use the group when comparing results across frequencies. An individual
member's orientation in this case is a convention for interpolation.
For the equations and acceptance checks, see
:ref:`tracking-independent-separation-theory`,
:ref:`tracking-symmetry-theory` and :ref:`tracking-unresolved-transport-theory`.

Physically labeled degenerate modes
-----------------------------------

The default ``mode_polarizations=None`` uses automatic basis selection.
Supply one transverse axis (``"x"``, ``"y"``, or ``"z"``) or one real
three-vector such as ``(1, 1, 0)`` to orient every eligible doublet. The first
channel follows that direction; the second follows the positive port-normal
axis crossed with it. For a z-normal port, ``"y"`` gives y/-x. This convention
is independent of propagation sign. Use the same setting at both ports.

With automatic tracking, a requested polarization requires a certified
C4v E pair in a 3D model. The transverse electric fields of its two
members, integrated across the port, must define two independent
directions. In some higher-order modes those fields cancel on integration.
Leave ``mode_polarizations=None`` to use the automatically chosen basis in
that case. With legacy tracking, declare a two-mode group before requesting
its polarization. A direction request without an eligible pair raises an
error. See :ref:`tracking-moment-orientation-theory` for the moment test.

First and second refer to the lower and higher tracked indices inside the
resolved pair, including any internally retained partner. The direction must
be finite, nonzero, real, and transverse. It is normalized; a normalized normal
component above ``1e-12`` is rejected. The inferred partner is orthogonal.

.. deprecated:: 4.0.2

   Two-direction sequences remain supported with both ``tracking="legacy"``
   and ``tracking="auto"``, preserving both requested directions and signs,
   including valid nonorthogonal pairs. Per-mode/per-group mappings require
   legacy tracking. These compatibility forms emit a visible ``FutureWarning``
   and will be removed in the next major release, **gprMax 5.0**.

Prefer one global direction for every pair: it keeps channel orientation
consistent and avoids separate mode/group settings. The second direction is
inferred as the positive port normal crossed with the first direction.
For example, migrate ``mode_polarizations=("y", "x")`` or
``mode_polarizations={1: "y", 2: "x"}`` to ``mode_polarizations="y"`` for a
z-normal port. The inferred partner is **-x**, so this migration changes the
second channel's phase by 180 degrees relative to an explicit +x reference.
Use the same convention at both ports when comparing complex S-parameters.

With legacy tracking, the compatibility forms require declared two-mode
``degenerate`` pairs. With automatic tracking, a shared direction pair is
applied inside each eligible doublet after automatic subgroup selection:

.. code-block:: python

   # Deprecated compatibility forms: each emits a warning.
   mode_polarizations=("y", "x")       # Shared explicit pair.
   mode_polarizations={1: "y", 2: "x"} # Directions for both members.
   mode_polarizations={(1, 2): "y"}    # One direction for this declared pair.

   # Preferred form for legacy and automatic tracking.
   mode_polarizations="y"             # Shared y/-x pair for a z-normal port.

In hash input, the corresponding deprecated values are
``mode_polarizations=y;x``, ``mode_polarizations=1:y;2:x``, and
``mode_polarizations=1,2:y``. Replace them with ``mode_polarizations=y``.
Explicit direction pairs must be transverse and independent, with a
condition number no greater than 10. Nonorthogonal pairs cannot be represented
by one direction; retain the explicit pair through the deprecation period
when that basis is required. Legacy mappings may orient selected declared
pairs while leaving the others to generic subspace alignment; incomplete or
overlapping mappings raise an error.

For circular TE11 propagating along z, assign the channels once:

.. code-block:: python

   scene.add(gprMax.EigenmodePort(
       port=1, p1=(0, 0, 0.02), p2=(0.05, 0.05, 0.02), direction="+",
       modes=(1, 2), anchors="auto", tracking="auto",
       mode_polarizations="y",  # The partner is automatically -x.
   ))
   scene.add(gprMax.EigenmodeExcitation(port=1, mode=1, waveform="auto"))

Here mode 1 is vertically polarized (global y); changing only ``mode=1`` to
``mode=2`` launches horizontal polarization (global -x). Reversing propagation
does not change these electric-field labels. ``anchors="auto"`` selects the
frequency anchors; it does not enable automatic mode tracking. Set
``tracking="auto"`` explicitly to discover pairs without ``degenerate``.

Equivalent hash options follow the existing anchor and plotting arguments:

.. code-block:: none

   ## One direction for every detected pair:
   #eigenmode_port: 1 0 0 0.02 0.05 0.05 0.02 + 1,2 auto tracking=auto mode_polarizations=y
   ## One diagonal direction; its orthogonal partner is inferred:
   #eigenmode_port: 1 0 0 0.02 0.05 0.05 0.02 + 1,2 auto tracking=auto mode_polarizations=1,1,0

Use one definition per port and no spaces inside hash option values. Omitting
the option corresponds to Python ``None``. Older files can still use a semicolon-separated pair. A mapping from mode
or group labels to directions requires legacy tracking. Both forms are
deprecated as described above.

Polarization describes the direction of the transverse electric field
integrated across the aperture; local arrows need not all be parallel. gprMax
aligns that direction at every retained frequency anchor. Geometry-only plots,
single-anchor and broadband sources, monitors, studies, and matched guides
all use the same aligned fields. Set ``plot_fields=True`` to also write the
standard modal pictures during a full run. Example 7 shows the two tracked
TE11 profiles.

For a legacy group without prescribed directions, inspect the fields at the
reference anchor to see what each channel launches. If an asymmetry splits
the propagation constants, excite the two modes independently. Combining
them can give a polarization that changes along the guide.

.. _tracking-symmetry-options:

Automatic symmetry detection
----------------------------

You can use ``tracking="auto"`` without knowing the symmetry group.
To prescribe a polarization, use equal transverse cell spacings and check
that a quarter turn and the mirror reflections preserve the sampled guide,
including its materials and walls. A circular outline alone cannot ensure
this. For example, moving one side of the port through active air can break
the symmetry even if the conductor stays centred. Unequal padding entirely
inside inactive metal can leave the symmetry intact.

When those tests fail, leave ``mode_polarizations=None`` to track the modes
using the field basis the solver finds. A port with lower symmetry can
still have well-tracked channels. The figures below illustrate which parts
of the window count and which symmetries the grid can represent. See
:ref:`tracking-yee-group-bound` for the grid and boundary tests.

.. _tracking-port-centres-figure:

.. figure:: ../../images_shared/mode_tracking_port_centres.*
   :width: 100%
   :alt: An off-centre closed guide excludes inactive exterior padding, while a dielectric core in active air retains the asymmetric window boundary.

   Physical and numerical centres need not coincide. The closed guide uses
   its active extent; an open structure must retain active air and its
   truncation boundary in the symmetry test.

* **C4v** includes quarter turns and reflections, as for a centered square
  on a square mesh with equal transverse spacing. A centered staircased
  circle can also have C4v symmetry.
* **C2v** includes a half turn and two perpendicular reflections. Detection
  distinguishes axis mirrors (``c2v``) and diagonal mirrors (``c2v_diagonal``).
* **C4** includes quarter turns without mirrors. Its complex singlets have
  rotation characters :math:`1,-1,i,-i`, labelled A, B, E+, and E-.
* **C2** includes a half turn without mirrors, with even A and odd B singlets.
* **Cs** includes one mirror, with even A' and odd A'' singlets. The embedding
  identifies the mirror: ``cs_u``, ``cs_v``, ``cs_diagonal``, or
  ``cs_antidiagonal``. A u-mirror reverses u; a diagonal mirror exchanges u and v.
* **C1** denotes identity only and keeps independent separation and unresolved
  continuation. ``none`` indicates that symmetry could not be certified from
  the supplied samples, or that the port is not a two-dimensional cross section.

.. _tracking-native-group-figure:

.. figure:: ../../images_shared/mode_tracking_native_symmetries.*
   :width: 100%
   :alt: Ten certified Yee-grid patterns illustrate C4v, C4, axis and diagonal C2v, C2, four Cs mirror orientations, and C1, with mirror lines and rotation arrows.

   All supported groups and mirror embeddings. Blue squares show a scalar
   material contrast on longitudinal-electric Yee nodes; transverse tensors
   are uniform. Dashed lines mark mirrors and curved arrows mark the smallest
   nonzero rotation. These are geometry examples, not mode-field plots.
   The detector certifies the illustrated group of each pattern.

A symmetry label in the results describes the complete electric and
magnetic fields. For example, a mirror can change the sign of some vector
components while preserving others. In a certified C4v E pair, a clear
net electric direction sets the default orientation. If the two integrated
electric fields cancel, mirror parity selects the partners. An explicit
direction requires usable electric moments.

A source field can combine two symmetry types. For example, symmetry can
select the sum and difference of TE20 and TE02 in a square guide, while a
source uses an individual axis-oriented pattern. The output then records
both the original symmetry basis and the source basis. See
:ref:`tracking-axis-selection` for how to interpret a label such as
``A2+B2`` and :ref:`tracking-native-singlet-orientation` for guides with
lower symmetry.

.. _tracking-hybrid-conventions:

TE/TM and HE/EH conventions
---------------------------

TE modes have zero longitudinal electric field, :math:`E_w=0`; TM modes have
zero longitudinal magnetic field, :math:`H_w=0`. Dielectric guides generally
support **hybrid modes**, with both components nonzero. We use **HE** and
**EH** for the conventional hybrid families. Their identification follows
the vector fields and dispersion of a reference waveguide; the numerical
longitudinal-content score alone does not assign an HE/EH name.

In an ideal circular dielectric guide, :math:`\mathrm{HE}_{mn}` and
:math:`\mathrm{EH}_{mn}` use azimuthal order m and radial order n. The
fundamental pair is :math:`\mathrm{HE}_{11}`. Sine/cosine angular partners
belong to the same family and share the same indices. For rectangular or
square dielectric cores, an HE-like or EH-like label refers to a stated
reference-field convention; the circular angular/radial indices do not
directly become transverse m/n indices. See the
`COMSOL vector hybrid-mode example <https://doc.comsol.com/6.4/doc/com.comsol.help.models.woptics.microstructured_optical_fiber/microstructured_optical_fiber.html>`_
and its HE/EH field comparisons.

The runtime retains stable branch labels B1, B2, and so on. These labels
identify computed channels through frequency sweeps. Field plots may add a
verified conventional name, while parity and symmetry labels describe the
computed orientation.

Analytical validation
---------------------

The :ref:`validation gallery <eigenmode_tracking_validation_catalog>` compares
modal profiles and propagation constants for PEC rectangular, square, and
cylindrical guides, an open dielectric cylinder, and persistent pairs crossing
in an anisotropic square bore. Analytical fields check the computed channels
and do not determine their runtime labels.

Interpreting the tracking results
=================================

.. _tracking-hdf5-results:

Reading the saved HDF5 results
------------------------------

Two output types share the tracking diagnostics. In a simulation's HDF5
output, port 1 is under ``/eigenmode_ports/port1``. In a native modal-field
export created by ``EigenmodeFieldOutput``, it is under ``/ports/1``.
The diagnostic names below are relative to either port group.

Start with the question you want to answer.

* **Did a mode change identity?** Inspect ``mode_tracking`` for the affected
  interval and compare the two neighbouring field plots.
* **Which polarization did the source use?** Read ``mode_separation`` for
  the field families, ``symmetry_subspaces`` for certified symmetry labels,
  and ``degenerate_groups`` for the transform that produces the final channel fields.
* **Can I use this mode for power?** Start with the anchor masks, then use
  the power-wave mask for the measured S-parameter at that frequency.
  ``mode_tracking/anchor_quality`` explains aperture or confinement warnings.

The :ref:`tracking diagnostic reference <tracking-dataset-reference>` lists the
datasets, transforms and rejection records for each stage.

Numbered diagnostic groups such as ``mode_separation/1`` identify records,
not public mode 1. Read their ``ParentModes``, ``ModeIndices``, or ``Blocks``
attributes to find the affected channels. Public mode labels are one-based;
``anchor0`` is the first anchor. Diagnostic arrays can include internally
solved partners as well as requested channels. Optional groups appear only
when the corresponding stage has records; absence by itself does not mean
that a run failed. JSON-valued attributes are read through ``group.attrs``,
not as HDF5 datasets.

The main ``mode_tracking/candidate_indices`` array maps tracked channels to
zero-based solver slots after recovery. The indices inside a
``subspace_recovery`` record instead identify the inputs to that recovery.
Neither array assigns analytical mode names.

.. list-table:: Modal fields versus driven simulation results
   :class: api-parameters
   :header-rows: 1
   :widths: 24 38 38

   * - Output
     - Saved quantities
     - Interpretation
   * - Native field export: ``/ports/1``
     - ``frequencies``, ``mode_indices``, ``neff``, optional ``operator_neff``, and ``fields/Ex`` through ``fields/Hz``.
     - Each component stores ``values`` in anchor, mode, u, v order, plus its own ``u`` and ``v`` coordinates for the staggered grid. These are modal profiles, not driven FDTD fields or S-parameters.
   * - Simulation output: ``/eigenmode_ports/port1``
     - ``frequency``, ``incident``, ``outgoing``, and ``S`` when available; solve frequencies and mode labels are in ``CandidateAnchorFrequencies`` and ``ModeIndices`` attributes, with ``anchor_complex_neff`` as a dataset.
     - Measurement frequencies differ from solve anchors. Use ``coefficient_valid`` for modal coefficients and ``power_wave_valid`` for power waves; use the corresponding ``*_S`` masks for S-parameters.

A smooth dispersion curve or an empty ``unresolved_interval_modes`` array
does not establish that every degenerate block has a unique physical basis.
Inspect ``mode_separation``, ``symmetry_subspaces``, and
``unresolved_transport`` for that question. For valid S-parameters, also
require their validity masks and finite complex values. The detailed schema
and transform conventions are in :ref:`tracking-hdf5-theory`.

Responding to tracking warnings
-------------------------------

Read the status for the affected mode and frequency, then decide whether
to change the window, the frequency sampling or the underlying solve.

.. list-table:: What the result means for your source
   :class: api-parameters
   :header-rows: 1
   :widths: 30 35 35

   * - Result
     - What happens
     - What to inspect
   * - Suspected box mode or poor confinement
     - A numerically valid, confidently tracked mode with forward power
       stays in use, with an accuracy warning. This warning alone does not
       remove anchors or change mode numbers.
     - Check whether the field reaches the artificial edge. Enlarge the
       aperture and compare fields and S-parameters.
   * - Verification could not finish
     - The result is unresolved, rather than proved good or bad. A usable
       primary profile is retained.
     - Read the reason: surrounding geometry may be unavailable, refinement
       may be unsupported, or the extra-solve budget may be exhausted.
   * - Unsure which mode connects to the next anchor
     - Each solve includes extra candidates. The tracker subdivides ambiguous intervals. If
       still unresolved, it uses the automatic-anchor fallback or raises an
       error for explicit anchors. It does not interpolate across the gap.
     - Inspect the fields on both sides of the uncertain interval and the
       anchor-selection message before trusting the broadband result.
   * - High midpoint Maxwell residual
     - The interpolated fields satisfy the discrete equations poorly at an
       interval midpoint.
     - At a refinement limit, automatic anchors keep the tracked profiles
       and warn for finite residuals. Check the final interval tolerances,
       add anchors in that interval and compare the scattering results.
   * - Failed numerical solution
     - Fields that fail the equation checks, contain nonfinite values, or
       cannot be reconstructed or aligned reliably cannot supply a profile.
     - Investigate the solve failure; enlarging a warning threshold does not
       repair unusable fields.

A mode below cutoff is another case: decay along the guide does not make it
a box mode. It may remain useful as a receiver reference, but a mode without
usable forward power cannot be injected as a travelling power wave.

The figures place the dispersion curves, ``Re(n_eff)`` and ``-Im(n_eff)``,
above the E/H fields. The first shows how the phase propagation changes with
frequency; the second shows attenuation for the passive forward convention.
Diagnostic markers distinguish questionable profiles that remain in use
from missing or unusable profiles. A nonzero attenuation curve alone is not
evidence of a box mode.

For detailed inspection, the HDF5 ``mode_tracking`` group records which
solutions were matched, equation errors, verification evidence, and unresolved
intervals. Existing anchor and power validity masks keep their meanings.
The equations and exact decision rules are in
:ref:`eigenmode-auto-tracking-theory`.

Check a tracked mode against its fields
=======================================

Compare the selected fields with the expected mode family, then check
the recorded overlap and verification evidence across the band.

.. toctree::
   :maxdepth: 1

   eigenmode_tracking_examples

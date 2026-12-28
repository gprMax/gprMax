.. _eigenmode-tracking:
.. _eigenmode-mode-tracking:

************************
Eigenmode tracking guide
************************

A mode number identifies a field pattern at a reference frequency.
Automatic tracking follows that pattern as frequency changes. Two modes
can exchange rank, and two independent polarizations can have the same
propagation constant. You can check how the tracker resolved either
case using the saved fields and diagnostics.

This guide covers **Yee FDTD ports**. Start with the two-mode run below
to inspect a driven port, or use the :ref:`undriven galleries
<tracked-mode-gallery>` to compare field patterns without time stepping.
See :doc:`eigenmode_port` for port placement and excitation and
:doc:`eigenmode_tracking_theory` for the mathematical tests.

For :ref:`native DGTD ports <dgtd-eigenmode-port>`, the finite-element
solver starts at the lowest frequency and solves at every measurement
frequency. It can add intermediate solves to follow a mode. The midpoint
interpolation test, legacy tracking and the HDF5 ``mode_tracking`` group
described here apply only to Yee ports.

.. contents:: On this page
   :local:
   :depth: 1

First run with two tracked modes
================================

Start with two modes whose identities are easy to check. In a 40 mm
wide air guide the two lowest TM modes propagate from 9 to 10 GHz.
One has a single transverse lobe and the other has two. The third
cuts on near 11.25 GHz. This closed guide gives a baseline before
tackling a crossing or a degenerate pair.

This FDTD model monitors two modes at each port and excites only the
first at port 1. The frequency band selects the output samples. The
tracker can solve at additional frequencies to follow the shapes
between samples.

The two PEC walls end at the matched planes. Each end has 30 mm of
air before the main-grid PML. Setting ``matched=True`` creates both
auxiliary terminations and places the launch in the first one.

Save the block below as ``track_two_modes.py`` or download
:download:`track_two_modes.py <../../examples/features/eigenmode_tracking/track_two_modes.py>`.
Run ``python track_two_modes.py`` in a writable directory with gprMax
installed. The tracking diagnostics are in ``tracked.h5``.

.. code-block:: python

   from math import inf
   import gprMax as g

   scene = g.Scene()
   scene.add(g.Domain(p1=(0.160, 0.064, inf)))
   scene.add(g.DomainMode("TM"))
   scene.add(g.Discretisation(p1=(0.001,) * 3))
   scene.add(g.PMLThickness(thickness=(10, 5, 0, 10, 5, 0)))
   scene.add(g.TimeWindow(time=5e-9))

   # Leave a 40 mm air gap between the two conducting walls.
   scene.add(g.Box(p1=(0.040, 0.010, 0), p2=(0.120, 0.012, inf), material_id="pec"))
   scene.add(g.Box(p1=(0.040, 0.052, 0), p2=(0.120, 0.054, inf), material_id="pec"))

   scene.add(g.EigenmodeBand(id="band", fmin=9e9, fmax=10e9, points=11))
   scene.add(g.EigenmodePort(
       port=1, p1=(0.040, 0.012, 0), p2=(0.040, 0.052, inf),
       direction="+", modes=(1, 2), tracking="auto", anchors="auto",
       matched=True, plot_fields=False,
   ))
   scene.add(g.EigenmodePort(
       port=2, p1=(0.120, 0.012, 0), p2=(0.120, 0.052, inf),
       direction="-", modes=(1, 2), tracking="auto", anchors="auto",
       matched=True, plot_fields=False,
   ))
   scene.add(g.EigenmodeExcitation(port=1, mode=1, waveform="auto"))

   g.run(scenes=[scene], outputfile="tracked")

**Check the tracked modes.** Run this block beside ``tracked.h5`` to
inspect the two modes at each port.

.. code-block:: python

   import h5py
   import numpy as np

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
To identify the frequency of a particular row, read the port's
``CandidateAnchorFrequencies`` attribute. The ``frequency`` dataset holds
the 11 measurement frequencies. See :ref:`tracking-hdf5-results` for
the full paths and :ref:`tracking-warnings` if a check fails.

**Try one change.** Set ``plot_fields=True`` on both ports and check the
one- and two-lobe patterns. To test resolution, halve the cell size
and double the nonzero PML counts to keep 10 mm of absorber along x
and 5 mm along y.
Compare the effective indices at common frequencies. Stable labels
and converged propagation constants answer different questions.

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

   The tracker first matches channels across frequencies, then chooses
   electric and magnetic fields for interpolation. Extra candidates and
   midpoint solves help resolve ambiguous matches.

The mode number you request identifies a channel at the anchor nearest
the band centre. If two anchors are equally close, the lower frequency
is the reference. With automatic tracking, gprMax follows that channel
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
``cluster_gap`` searches for nearby branches. The stricter eigenvalue-spread
and residual checks decide whether their fields may be combined. Increasing
``cluster_gap`` alone does not enable approximate mixing of split modes.

.. _eigenmode-tracking-settings:

Configure tracking and verification
===================================

The following snippets use ``import gprMax as g`` and an existing ``scene``.
Pass these arguments to ``g.EigenmodePort`` along with the
:ref:`port geometry and direction <eigenmode-aperture-settings>`.
Start with the defaults. Choose the control that corresponds to the
question you need to answer.

* **Which frequencies appear in my results?** Set the measurement
  frequencies on ``EigenmodeBand``. Use ``anchors`` on each port to
  choose where to solve for its fields.
* **Does the same mode keep its label?** Leave ``tracking="auto"`` on
  and check the overlaps and unresolved intervals.
* **Does the field depend on the mesh or the aperture?** Request
  ``verification="full"`` and check the :ref:`window and mesh
  <tracking-open-guide>` before adjusting numerical tolerances.

.. list-table:: Port arguments used by tracking
   :header-rows: 1
   :widths: 29 18 53
   :class: api-parameters

   * - Argument
     - Default
     - Use
   * - ``modes``
     - Required
     - ``modes=2`` requests modes 1 and 2. Use ``modes=(2,)`` to request only mode 2. Internal partners do not add public channels.
   * - ``anchors``
     - ``"auto"``
     - Initial solve frequencies in Hz. One positive frequency fixes the basis. With an increasing sequence or automatic selection, the tracker can insert solves to resolve ambiguous assignments or interpolation errors.
   * - ``tracking``
     - ``"auto"``
     - Follow fields through rank changes, detect degenerate groups and refine ambiguous intervals. Use ``"legacy"`` for solver ordering and manual groups. A ``degenerate`` declaration with no tracking option retains legacy behaviour.
   * - ``verification``
     - ``"fast"``
     - With automatic tracking, ``"fast"`` checks residuals and edge fields. Use ``"full"`` to request a finer mesh and, for open guides, larger windows where available.
   * - ``mode_solver``
     - ``"cpu"``
     - Choose ``"cuda"`` or ``"metal"`` for the :ref:`aperture solves <eigenmode-port-cuda>`, including adaptive and verification solves. Select the time-stepping device separately in ``g.run``.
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

Keep the same polarization convention at both ports when comparing
channel coefficients. The :ref:`polarization examples
<tracking-polarization-examples>` show Python and hash input.

.. _eigenmode-tracking-controls:

Advanced thresholds and limits
------------------------------

Most users can leave these settings at their defaults. Inspect the fields and
geometry before relaxing a threshold to suppress a warning. Pass
``tracking_config=g.EigenmodeTrackingConfig(...)`` or a mapping to
override individual defaults. Thresholds are dimensionless. Integer controls
count candidates, refinement steps or additional solves. Automatic tracking
uses the full configuration.
Legacy degenerate groups also use the mixed-mode residual tolerance.
Thresholds must be finite and in ``(0, 1]``; ``extra_candidates`` and
``max_depth`` are nonnegative integers, and ``max_solves`` is a positive integer.

.. list-table:: EigenmodeTrackingConfig
   :class: api-parameters
   :header-rows: 1
   :widths: 31 15 54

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
     - Subdivide wide automatic anchor intervals in the measurement band and refine intervals that fail the midpoint test. With automatic anchors, also bisect a tracked propagation change that brackets a measurement bin. When false, skip both automatic subdivisions and only warn about interpolation errors. Ambiguous matches can still trigger solves.
   * - ``midpoint_tolerance``
     - ``3e-4``
     - Maxwell residual threshold for intervals overlapping the measurement band. Intervals wholly outside the band use ten times this threshold. Only channels eligible for excitation at both ends enter the test.
   * - ``max_depth``
     - ``8``
     - Maximum adaptive refinement steps for resolving identity or interpolation; ``0`` disables these extra frequency solves.
   * - ``min_relative_step``
     - ``1e-5``
     - Stop refining an interval when its width divided by the larger of its midpoint frequency and 1 Hz is at or below this threshold.
   * - ``max_solves``
     - ``200``
     - Budget for additional adaptive and verification solves per port. Required primary anchors are retained independently of this budget.

To check interpolation without adding solves for high residuals, add
one argument to the first ``EigenmodePort`` call in the two-mode example.
The second port keeps its default refinement policy.

.. code-block:: diff

   +     tracking_config=g.EigenmodeTrackingConfig(midpoint_refinement=False),

Set ``midpoint_tolerance`` to override the threshold for both warnings and
refinement.

Compared with released 4.0.1, the general residual default increases from
``1e-8`` to ``1e-7``. Mixed-mode acceptance now uses this setting instead of
the previous fixed ``1e-9`` limit, including legacy degenerate groups. Set
``residual_tolerance=1e-9`` to retain that mixed-mode limit. This also tightens
the other residual checks. See :ref:`tracking-reconstructed-maxwell`
for the additional tests on mixed and interpolated fields.

In hash input, use the field names directly. The following line sets the
same refinement option on the first port.

.. code-block:: none

   #eigenmode_port: 1 0.040 0.012 0 0.040 0.052 inf + 1,2 auto n matched=true midpoint_refinement=false

Recognize crossings, degeneracy and aperture truncation
=======================================================

A crossing changes the order of the modes
-----------------------------------------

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

A repeated eigenvalue allows the polarization to rotate
-------------------------------------------------------

The two TE11 modes of a circular guide have the same propagation
constant. An eigensolver can return x and y polarizations at one
frequency and diagonal polarizations at the next. Interpolating the
first returned field at each frequency would rotate the source across
the pulse band. Apparent conversion into the second polarization could
then be a consequence of the changing basis.

In the :ref:`circular-guide simulation <eigenmode-example-7>` the tracker
aligns the pair across the band. Even when you monitor only ``modes=(1,)``
it can solve for the partner internally without reporting an extra
channel. See :ref:`eigenmode-degeneracy-explained` to choose a common
polarization convention for both ports.

.. _tracking-open-guide:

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
enough non-PML exterior geometry for the comparisons. Automatic mesh
refinement of a surface-impedance wall is unavailable. Refine that mesh
in a separate run. Check the effective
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

.. _tracking-polarization-examples:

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

   scene.add(g.EigenmodePort(
       port=1, p1=(0, 0, 0.02), p2=(0.05, 0.05, 0.02), direction="+",
       modes=(1, 2), anchors="auto", tracking="auto", matched=True,
       mode_polarizations="y",  # The partner is automatically -x.
   ))
   scene.add(g.EigenmodeExcitation(port=1, mode=1, waveform="auto"))

Here mode 1 is vertically polarized (global y); changing only ``mode=1`` to
``mode=2`` launches horizontal polarization (global -x). Reversing propagation
does not change these electric-field labels. ``anchors="auto"`` selects the
frequency anchors. The default ``tracking="auto"`` follows field patterns
and discovers pairs without ``degenerate``.

Equivalent hash options follow the existing anchor and plotting arguments:

.. code-block:: none

   ## One direction for every detected pair:
   #eigenmode_port: 1 0 0 0.02 0.05 0.05 0.02 + 1,2 auto matched=true tracking=auto mode_polarizations=y
   ## One diagonal direction; its orthogonal partner is inferred:
   #eigenmode_port: 1 0 0 0.02 0.05 0.05 0.02 + 1,2 auto matched=true tracking=auto mode_polarizations=1,1,0

Use one definition per port and no spaces inside hash option values. Omitting
the option corresponds to Python ``None``. Older files can still use a semicolon-separated pair. A mapping from mode
or group labels to directions requires legacy tracking. Both forms are
deprecated as described above.

Polarization describes the direction of the transverse electric field
integrated across the aperture; local arrows need not all be parallel. gprMax
aligns that direction at every retained frequency anchor. Geometry-only plots,
single-anchor and broadband sources, monitors, studies, and matched guides
all use the same aligned fields. Set ``plot_fields=True`` to also write the
standard modal pictures during a full run. Compare the
:ref:`two tracked TE11 profiles <eigenmode-port-circular>` in the port
guide with the :ref:`circular-guide simulation <eigenmode-example-7>`
at the end of this guide.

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

The :ref:`analytical comparisons <eigenmode_tracking_validation_catalog>`
test these field identifications independently for PEC guides, an open
dielectric cylinder and pairs crossing in an anisotropic bore.

Interpreting the tracking results
=================================

.. _tracking-hdf5-results:

Reading the saved HDF5 results
------------------------------

Two output types share the tracking diagnostics. In a simulation's HDF5
output, port 1 is under ``/eigenmode_ports/port1``. In a native modal-field
export created by ``EigenmodeFieldOutput``, it is under ``/ports/1``.
The diagnostic names below are relative to either port group.

* **Did a mode change identity?** Inspect ``mode_tracking`` for the affected
  interval and compare the two neighbouring field plots.
* **Which polarization did the source use?** Read ``mode_separation`` for
  the field families, ``symmetry_subspaces`` for certified symmetry labels,
  and ``degenerate_groups`` for the transform that produces the final channel fields.
* **Can I use this mode for power?** Start with the anchor masks, then use
  the :ref:`S-parameter power-wave mask <eigenmode-results>` at that frequency.
  ``mode_tracking/anchor_quality`` explains aperture or confinement warnings.

The :ref:`tracking diagnostic reference <tracking-dataset-reference>` lists the
datasets, transforms and rejection records for each stage.

**Find the right channel.** A group such as ``mode_separation/1`` holds
the first diagnostic record. Read its ``ParentModes``, ``ModeIndices`` or
``Blocks`` attributes to find the affected channels. Public mode labels
start at one. Anchor indices start at zero. Diagnostic arrays can include
internally solved partners as well as requested channels. Optional groups
appear only when the corresponding stage has records. Read JSON-valued
attributes through ``group.attrs``.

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
     - The measurement frequencies can differ from solve anchors. Check ``coefficient_valid`` and ``power_wave_valid`` for the waves. For ``S``, check ``coefficient_valid_S`` and ``power_wave_valid_S``.

A smooth dispersion curve or an empty ``unresolved_interval_modes`` array
does not establish that every degenerate block has a unique physical basis.
Inspect ``mode_separation``, ``symmetry_subspaces``, and
``unresolved_transport`` for that question. For valid S-parameters, also
require their validity masks and finite complex values. The detailed schema
and transform conventions are in :ref:`tracking-hdf5-theory`.

.. _tracking-warnings:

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
       and warn for finite residuals. With refinement enabled, multiple
       explicit anchors raise an error if the interval remains unresolved.
       Add anchors in that interval and compare the scattering results.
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

.. _tracking-symmetry-examples:
.. _eigenmode-tracking-examples:

Driven simulations with two polarizations
=========================================

These simulations use port examples 7 and 8. Choose the
:ref:`circular guide <eigenmode-example-7>` to follow two modes that stay
degenerate, or the :ref:`anisotropic guide <eigenmode-example-8>` to follow
two distinct branches through a crossing. To study fields without
launching a pulse, skip to the :ref:`undriven field galleries <tracked-mode-gallery>`.

Run from the directory containing ``examples/`` with this version of
gprMax installed. Inspect the geometry preview first. Each full run
then excites one channel. The matching ``--output`` and ``--input`` names
put the new files in your working directory and preserve the recorded
plots. Check the :ref:`power-wave masks <eigenmode-results>` before
interpreting the S-parameters.

.. _eigenmode-example-7:

Circular guide with a TE11 pair
-------------------------------

The 20–24 GHz model uses a circular PEC bore with ``averaging="y"``
to preserve :ref:`shared wall samples <eigenmode-pec-wall-sampling>`.
Both ports use :ref:`matched guides <virtual-waveguide>` with the
same aperture and modes. The automatic anchor selection covers the
measurement band and the spectral tails of the pulse.

The source and receiver face each other along z. Place them on the
two end faces of the PEC block. Air separates each face from the
eight-cell domain PML. Each matched port has its own absorber.

.. code-block:: python

   z1, z2 = 0.024, 0.064
   for port, z, direction in ((1, z1, "+"), (2, z2, "-")):
       scene.add(g.EigenmodePort(
           port=port, p1=(0.001, 0.001, z), p2=(0.015, 0.015, z),
           direction=direction, modes=(1, 2), anchors="auto",
           matched=True, plot_fields=True,
       ))

The default tracker selects orthogonal x and y polarizations.
Inspect the :ref:`two field profiles <eigenmode-port-circular>` and
check that the dispersion curves coincide. Set ``mode=1`` in
``EigenmodeExcitation`` to launch the x polarization, then ``mode=2``
for its partner. With ``plot_fields=True`` the full runs also save
field plots. Set ``verification="full"`` on both ports for a finer
mesh comparison.

.. code-block:: console

   python -m examples.features.eigenmode_ports.example_7_auto_degenerate_te11.auto_degenerate_te11 --geometry-only --output te11_preview
   python -m examples.features.eigenmode_ports.example_7_auto_degenerate_te11.auto_degenerate_te11 --mode 1 --output te11_x
   python -m examples.features.eigenmode_ports.example_7_auto_degenerate_te11.plot_results --mode 1 --input te11_x
   python -m examples.features.eigenmode_ports.example_7_auto_degenerate_te11.auto_degenerate_te11 --mode 2 --output te11_y
   python -m examples.features.eigenmode_ports.example_7_auto_degenerate_te11.plot_results --mode 2 --input te11_y

Compare ``te11_x_results.png`` and ``te11_y_results.png``. The receiver
and the transmitted channel should retain the launched polarization.
In the double-precision CPU runs, each port began with six automatic
anchors. Midpoint refinement added eight, bringing the total to 14.
Peak co-polarized S11 was −75.87 dB for either launch.
The largest departure of co-polarized S21 from 0 dB was 0.0000188 dB.
All 41 bins passed the power-wave checks in both runs, with no
unresolved tracking intervals.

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

Anisotropic square guide with a branch crossing
-----------------------------------------------

A 16 × 16 mm square PEC bore is filled
with ``diag(2.25, 1, 1)``. Both matched ports request ``modes=(3, 4)`` with
automatic tracking. Their propagation curves cross at approximately
14.416 GHz. The initial automatic anchors include the band centre at
14.45 GHz, just above the crossing. The tracker labels TE02 (Ex) as
mode 3 and TE10 (Ey) as mode 4 at that anchor and follows the fields
as the raw eigenvalue ranks exchange.
If you change the anchor bank, check the reference index and probe traces
before assigning a physical polarization to a channel number.

The six initial anchors cover the 13.1–15.8 GHz band and its spectral
guards. The Python model uses ``transition=0.3e9`` to keep the lower
guard above TE02 cutoff. Midpoint refinement added 20 anchors per port.
The PEC walls are built after the anisotropic fill to preserve the
same wall constraints in the modal and FDTD solves. Both the walls
and the fill end at the port planes, z = 28 mm and 80 mm. The domain
PMLs lie in air beyond those planes. An off-centre receiver samples
both Ex and Ey because TE02 has an Ex node at the centre.

.. code-block:: console

   python -m examples.features.eigenmode_ports.example_8_C2v_square_anisotropic_crossing.auto_mode_crossing --geometry-only --output crossing_preview
   python -m examples.features.eigenmode_ports.example_8_C2v_square_anisotropic_crossing.auto_mode_crossing --mode 3 --output crossing_3
   python -m examples.features.eigenmode_ports.example_8_C2v_square_anisotropic_crossing.plot_results --mode 3 --input crossing_3
   python -m examples.features.eigenmode_ports.example_8_C2v_square_anisotropic_crossing.auto_mode_crossing --mode 4 --output crossing_4
   python -m examples.features.eigenmode_ports.example_8_C2v_square_anisotropic_crossing.plot_results --mode 4 --input crossing_4

Compare ``crossing_3_results.png`` and ``crossing_4_results.png``.
The marked crossing should coincide with an exchange of rank, while
the probe polarization stays associated with the launched channel.
To inspect a crossing without a source, use the :ref:`crossing
galleries <tracking-crossing-examples>`.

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

In the double-precision CPU runs, peak co-channel S11 was −65.93 dB for
mode 3 and −89.37 dB for mode 4. The largest co-channel S21 magnitude
deviation from 0 dB was 0.0000120 dB. These results describe the
represented mesh and port sampling. Establishing convergence to an
exact continuum boundary requires a separate mesh study. :download:`Recorded measurements
<../../examples/features/eigenmode_ports/example_8_C2v_square_anisotropic_crossing/recorded_results.json>`.

.. _tracked-mode-gallery:
.. _eigenmode_tracking_examples:
.. _tracking-common-mode-galleries:

Undriven field galleries
========================

The numbered galleries under ``examples/features/eigenmode_tracking`` export
native electric and magnetic fields and effective indices in a
geometry-only run. These models have no excitation or S-parameters.
Gallery numbers refer to that directory, separately from the driven
port examples. Choose a guide below or jump to
:ref:`the two crossing studies <tracking-crossing-examples>`.

Run the commands from the directory containing a writable copy of
``examples/`` with gprMax installed. Keep the directory structure intact.
The individual scripts below import the shared
:download:`plotter <../../examples/features/eigenmode_tracking/plot_results.py>`.
Galleries 1–9 also use the
:download:`common model builder <../../examples/features/eigenmode_tracking/gallery.py>`
and Gallery 11 uses a separate
:download:`permittivity sweep <../../examples/features/eigenmode_tracking/example_11_C4v_square_persistent_pair_crossing/parameter_sweep.py>`.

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
before interpreting these modes. The gallery manifests preserve the flags.
Numerical validity alone does not establish aperture convergence or an
exact continuum modal identity.

For a quick look, solve four modes of the rectangular PEC guide
on a 0.5 mm mesh.

.. code-block:: console

   python -m examples.features.eigenmode_tracking.example_1_C2v_rectangular_PEC.tracked_modes --modes 4 --spacing-mm 0.5 --output first_modes

Compare ``pec_rectangular_E_modes.png`` and ``pec_rectangular_H_modes.png``
with ``pec_rectangular_dispersion.png`` in ``first_modes/``. To inspect the
same modes in Python, read the native fields under ``ports/1``. The rows
of ``neff`` correspond to frequency anchors and the columns to channels.

.. code-block:: python

   import h5py

   with h5py.File("first_modes/pec_rectangular.modes.h5") as results:
       port = results["ports/1"]
       print(port["mode_indices"][:])
       print(port["frequencies"][:] / 1e9)
       print(port["neff"][:, 0])

The first channel's effective index increases from about 0.986 to
0.988 between 39 and 41 GHz on this mesh. The tracker also keeps mode 5
as a partner of mode 4. This gives ``mode_tracking/candidate_indices``
five columns while ``neff`` has the four requested channels.

To reproduce the recorded resolution and mode count, omit
``--spacing-mm`` and ``--modes``. Select
a fresh ``--output`` directory for each run. Add ``--verification full``
for convergence checks. In the copper and dielectric cases the script
leaves room outside the original aperture to test windows enlarged by
25% and 50% of its width on each side. These extra solves can be costly.
Read ``confinement_counts`` and ``reason_counts`` for each case in
``manifest.json``. Copper supports the wider windows, but automatic
mesh verification is unavailable for surface-impedance rows.
Rerun with smaller ``--spacing-mm`` to check mesh sensitivity separately.
For quantitative comparisons with analytical solutions, see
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

Gallery 4: Copper rectangular tracked modes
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

Gallery 5: Copper square tracked modes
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

Gallery 6: Copper cylindrical tracked modes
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

Gallery 7: Dielectric rectangular tracked modes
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

Gallery 8: Dielectric square tracked modes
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

Gallery 9: Dielectric cylindrical tracked modes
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

To regenerate both galleries, run these commands.

.. code-block:: console

   python -m examples.features.eigenmode_tracking.example_10_anisotropic_frequency_crossing.tracked_modes
   python -m examples.features.eigenmode_tracking.example_11_C4v_square_persistent_pair_crossing.tracked_modes

.. _eigenmode_tracking_example_10_anisotropic_frequency_crossing:

Gallery 10: Two polarized branches crossing in frequency
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The 16 × 8 mm rectangular PEC bore has relative permittivity
``diag(2.25, 1, 1)``. On the default mesh, midpoint refinement added
eight anchors to the 19 prescribed frequencies. The field plots show
the 14.45 GHz reference anchor. In ``frequency_crossing.modes.h5``,
compare the first and last rows of ``ports/1/mode_tracking/candidate_indices``.
The solver slots change from ``[0, 1]`` at 12.8 GHz to ``[1, 0]`` at
16.1 GHz. At both ends, mode 1 is polarized along y and mode 2 along x.
The columns of ``ports/1/neff`` follow these polarizations through the crossing.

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
   :alt: Propagation constants of the two doublets cross as axial permittivity increases. A second panel compares errors on two meshes.

.. figure:: ../../examples/features/eigenmode_tracking/example_11_C4v_square_persistent_pair_crossing/gallery/modal_profiles.png
   :width: 100%
   :alt: Numerical and analytical longitudinal fields of the TE and TM doublets.

.. figure:: ../../examples/features/eigenmode_tracking/example_11_C4v_square_persistent_pair_crossing/gallery/before_crossing_E_modes.png
   :width: 100%
   :alt: Electric fields of eight modes at axial relative permittivity 2.3.

.. figure:: ../../examples/features/eigenmode_tracking/example_11_C4v_square_persistent_pair_crossing/gallery/after_crossing_E_modes.png
   :width: 100%
   :alt: Electric fields of eight modes at axial relative permittivity 2.7.

.. figure:: ../../examples/features/eigenmode_tracking/example_11_C4v_square_persistent_pair_crossing/gallery/before_crossing_H_modes.png
   :width: 100%
   :alt: Magnetic fields before the crossing.

.. figure:: ../../examples/features/eigenmode_tracking/example_11_C4v_square_persistent_pair_crossing/gallery/after_crossing_H_modes.png
   :width: 100%
   :alt: Magnetic fields after the crossing.

:download:`Executable script <../../examples/features/eigenmode_tracking/example_11_C4v_square_persistent_pair_crossing/tracked_modes.py>`

:download:`Recorded run metadata <../../examples/features/eigenmode_tracking/example_11_C4v_square_persistent_pair_crossing/gallery/manifest.json>`

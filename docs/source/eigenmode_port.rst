.. _eigenmode:
.. _eigenmode-port:
.. _fdfd-eigenmode-source:

****************************************
Eigenmode ports and S-parameter analysis
****************************************

An eigenmode port specifies a cross-section and the wave patterns, or
*modes*, to measure there. A *channel* is one ``(port, mode)`` pair.
Excite a channel to launch its wave towards the device. At each port
the monitor separates the fields travelling into and out of the device.
Their complex ratios give reflection, transmission and mode conversion.

This guide uses **FDTD on a Yee grid**. Start with the
:ref:`two-port model <eigenmode-first-model>`, then choose the
:ref:`port plane <eigenmode-port-placement>` and check the
:ref:`validity masks <eigenmode-results>` before interpreting power.
See :doc:`eigenmode_port_theory` for the field and power conventions and
:doc:`eigenmode_tracking` for modes that change rank or polarization.

For a port on a fitted mesh, follow the :ref:`DGTD port guide
<dgtd-eigenmode-port>`. The Python objects are shared, but the aperture
mesh, frequency sampling and termination requirements differ.

.. contents:: On this page
   :local:
   :depth: 1

.. _eigenmode-first-model:

First two-port model
====================

Launch one broadband pulse into a straight dielectric guide and measure
reflection and transmission from 4 to 6 GHz. Port 1 drives mode 1. Port 2
is a passive matched load. Both ports measure modes 1 and 2 at 21
frequencies during the same run.

Save the block below as ``two_port_waveguide.py`` or download
:download:`two_port_waveguide.py <../../examples/features/eigenmode_ports/two_port_waveguide.py>`.
Run ``python two_port_waveguide.py`` in a writable directory with gprMax
installed. This 2D TM model records the receiver traces, field snapshots
and S-parameters shown below.

.. code-block:: python

   from math import inf
   import gprMax as g

   scene = g.Scene()
   scene.add(g.DomainMode("TM"))
   scene.add(g.Domain((0.30, 0.10, inf)))
   scene.add(g.Discretisation((0.001,) * 3))
   scene.add(g.PMLThickness(thickness=(5, 5, 0, 5, 5, 0)))  # Main grid only
   scene.add(g.TimeWindow(time=5e-9))
   scene.add(g.Material(er=9, se=0, mr=1, sm=0, id="slab_core"))
   scene.add(g.Box(
       p1=(0.03, 0.04, 0), p2=(0.27, 0.06, inf), material_id="slab_core",
   ))

   scene.add(g.EigenmodeBand(id="eigenmode_band", fmin=4e9, fmax=6e9, points=21))
   scene.add(g.EigenmodePort(
       port=1, p1=(0.03, 0.005, 0), p2=(0.03, 0.095, inf),
       direction="+", modes=(1, 2), anchors="auto", matched=True,
   ))
   scene.add(g.EigenmodePort(
       port=2, p1=(0.27, 0.005, 0), p2=(0.27, 0.095, inf),
       direction="-", modes=(1, 2), anchors="auto", matched=True,
   ))
   scene.add(g.EigenmodeExcitation(port=1, mode=1, waveform="auto"))

   # Sample the pulse on the centreline and across the full main grid.
   scene.add(g.Rx(p1=(0.11, 0.05, inf)))
   scene.add(g.Rx(p1=(0.17, 0.05, inf)))
   scene.add(g.Rx(p1=(0.23, 0.05, inf)))

   for time_ps in (850, 1100, 1350, 1600, 1900, 2200, 2500, 2800, 3100, 3400, 3650, 4200):
       scene.add(g.Snapshot(
           p1=(0, 0, 0), p2=(0.30, 0.10, inf), dl=(0.001,) * 3,
           time=time_ps * 1e-12, filename=f"straight_waveguide_{time_ps}ps",
           fileext=".h5",
       ))

   g.run(scenes=[scene], outputfile="straight_waveguide")

**Read the S-parameters.** Run this block beside the output CSV.
It selects mode 1 at each port and checks the validity flags before
reporting reflection (S11) and transmission (S21).

.. code-block:: python

   import csv

   with open("straight_waveguide_sparameters.csv", newline="") as stream:
       rows = list(csv.DictReader(stream))
   for port in ("1", "2"):
       channel = [r for r in rows if r["destination_port"] == port
                  and r["destination_mode"] == "1"]
       if len(channel) != 21 or not all(
           r["coefficient_valid"] == r["power_wave_valid"] == "1" for r in channel
       ):
           raise ValueError(f"Check the validity masks for port {port}")
       db = [float(r["S_magnitude_db"]) for r in channel]
       print(f"S{port}1 ranges from {min(db):.6f} to {max(db):.6f} dB")

Place the two port planes **exactly at the dielectric discontinuities**.
The core starts at x = 30 mm and ends at x = 270 mm. Both ports face
into the slab. A five-cell perfectly matched layer (PML) surrounds all
four sides of the main grid. Air separates the core from every PML.

**Matching is automatic.** Just set ``matched=True`` on each port.
gprMax samples the cross-section on the device side of the port, builds
a separate uniform guide, couples it to the main grid and adds its own
absorber. It also places the launch plane inside the driven guide.

.. figure:: ../../images_shared/straight_waveguide_geometry.png
   :alt: A finite dielectric slab in air. The two matched ports coincide with the slab ends at x = 30 and 270 mm. A PML surrounds the main grid on all four sides.
   :width: 100%

   **Main grid.** The orange and green lines mark the matched port planes.
   The core ends 25 mm before the left and right PMLs and stays 35 mm
   from the top and bottom PMLs. The pulse travels from left to right.

.. figure:: ../../images_shared/straight_waveguide_auxiliary.png
   :alt: Two separate auxiliary grids measured from their port planes. The left grid launches the pulse 12 mm behind port 1. The right grid receives it at port 2. A PML terminates each outer end.
   :width: 100%

   **Auxiliary grids.** Distance starts at each coloured port plane and
   increases outwards. The dashed line marks the automatic launch plane.
   Each guide has 30 cells including 12 PML cells by default. These grids
   have their own storage. The air beyond the slab ends on the main grid
   stays in place.

.. figure:: ../../images_shared/straight_waveguide_field_propagation.png
   :alt: Three receiver traces and twelve Ez field snapshots show the broadband pulse crossing the guide between matched ports.
   :width: 100%

   **Field propagation.** The pulse reaches the receivers at x = 110, 170 and 230 mm in turn.
   The twelve snapshots show the full main grid. The orange and green lines
   mark the slab ends. The pulse exits into the matched guide at port 2.

.. figure:: ../../images_shared/straight_waveguide_sparameters.png
   :alt: Mode-1 transmission stays near zero decibels across 4 to 6 GHz. Below the curves, markers show initial anchors, added anchors and measurement frequencies.
   :width: 85%

   **Measured S-parameters.** Mode 1 transmits through the uniform guide. The strongest reflection
   was −94.72 dB. The two mode-2 traces range from about −168 to −143 dB.
   At these levels numerical noise can dominate. The lower panel shows
   how the 40 modal solves at port 1 relate to the 21 measured frequencies.

The port planes replace the two open ends with matched continuations.
The measured S11 therefore tests the match of the uniform guide. To
measure reflection from a physical dielectric end in air, leave that
end open and place the measurement plane inside the uniform guide.

**Read the result.** The CSV analysis reports mode-1 reflection (S11) and
transmission (S21) over the whole band. A uniform guide should transmit
nearly all the incident power. In a single-precision CPU run, S21 stayed
within 0.000061 dB of zero and S11 peaked at −94.72 dB. Small reflections
are sensitive to mesh spacing, recording time and the termination.

**Follow the pulse.** ``waveform="auto"`` creates a broadband pulse for
the band. ``anchors="auto"`` chooses frequencies at which to solve the
modal fields. Automatic tracking follows each mode as frequency changes
and refines intervals where the interpolated fields need more accuracy.
The monitor still reports the 21 frequencies set by ``EigenmodeBand``.
With ``matched=True``, the pulse starts inside the first auxiliary guide
and the transmitted wave leaves through the second. Open
``straight_waveguide.h5`` to read the three ``Ez`` traces under ``rxs``.
The twelve field files are in ``straight_waveguide_snaps/``.
To recreate the figures, save the optional
:download:`plotter <../../examples/features/eigenmode_ports/example_1_straight_waveguide/plot_results.py>`
beside the output files and run ``python plot_results.py``.

**Measure the reverse direction.** Keep both port directions fixed and
drive port 2. Use a new output name to preserve the first measurement.

.. code-block:: diff

   - scene.add(g.EigenmodeExcitation(port=1, mode=1, waveform="auto"))
   + scene.add(g.EigenmodeExcitation(port=2, mode=1, waveform="auto"))

   - g.run(scenes=[scene], outputfile="straight_waveguide")
   + g.run(scenes=[scene], outputfile="reverse")

In the CSV analysis, open ``reverse_sparameters.csv`` and change the
printed label to ``S{port}2``. This gives S12 and S22, the second
column of the mode-1 scattering matrix.

.. _eigenmode-port-placement:

Choose the port plane and solve frequencies
===========================================

Choosing the reference plane and aperture
-----------------------------------------

Place a direct port in a straight section where the cross-section continues
unchanged on both sides of the plane. A :ref:`matched port <virtual-waveguide>`
can sit at the end of the feed. On the Yee main grid, a port crossing
an impedance wall must stay on an internal plane. Other matched ports can
also sit on a domain face. Allow at least two cells across each physical
transverse direction. In a dielectric guide,
include the core and the field that extends into the cladding. If the field
reaches an artificial edge, enlarge the aperture and compare the fields,
effective index and scattering coefficients over the band.

An artificial transverse edge acts as a perfect electric conductor (PEC).
At a physical surface-impedance (SIBC) wall, include at least one opaque
voxel beyond the wall to retain its loss. Keep impedance sheets and diagonal
impedance contacts outside the FDTD modal window. Their independent field
samples on opposite sides of the edge require a different modal stencil.
In a 3D model reduced by a perfect magnetic conductor
(PMC) symmetry plane, a direct port uses the magnetic symmetry condition
where its window meets that plane. An attached :ref:`matched guide <virtual-waveguide>`
has an additional restriction at that edge.

For a PEC guide the modal solver reads the final electric-field constraints
on the Yee grid. The order in which the walls and bore are drawn and the
choice of material averaging therefore affect the sampled bore dimensions.
See :ref:`eigenmode-pec-wall-sampling` for both constructions.

Two-dimensional fields and mode names
-------------------------------------

In a 2D model, one spatial direction is invariant: geometry and fields are
assumed constant along it. Use ``float("inf")`` to span it in the domain,
geometry, and port aperture. ``DomainMode(mode="TM")`` retains electric
field along the invariant axis and magnetic field in the physical plane;
``"TE"`` retains the complementary components. This choice is defined
relative to the invariant axis, not the waveguide's propagation axis.
It is distinct from naming a 3D waveguide mode TE10 or TE11.

The modal solver uses a line cross-section in 2D and an area cross-section
in 3D. Its propagating profiles are normalized to one watt per metre in 2D
and one watt in 3D; the pulse amplitude scales those fields. A synthetic
invariant mesh spacing does not specify a physical guide width.
See :ref:`eigenmode-power` for the integrals and phase convention.

.. _eigenmode-open-guide:

Inspect a dielectric guide before time stepping
-----------------------------------------------

The :ref:`first model <eigenmode-first-model>` includes 35 mm of air on
each side of the 20 mm core so the guided fields can decay before
reaching the aperture edges. To inspect the fields, change the last
line of ``two_port_waveguide.py`` and run the script again.

.. code-block:: diff

   - g.run(scenes=[scene], outputfile="straight_waveguide")
   + g.run(scenes=[scene], outputfile="straight_waveguide", geometry_only=True)

Open ``straight_waveguide_Port1_Mode1.png`` and
``straight_waveguide_Port1_Mode2.png`` and compare the symmetry of
the fields about the centre of the slab. A strong field near an
artificial aperture edge calls for a wider window and a convergence
check. Inspect the pulse in ``straight_waveguide_EigenmodeExcitation.png``.
Remove ``geometry_only=True`` to run the time steps and write
``straight_waveguide.h5`` and the S-parameter CSV file.

**Switching this geometry to DGTD requires an aperture decision.**
The transverse endpoints touch the PML. A closed DGTD port needs
identifiable walls at both ends. An open DGTD port needs
``open_aperture=True``, full verification and space for expanded windows.
Use a physical feed with ``matched=False`` and check the
:ref:`open-aperture requirements <dgtd-open-verification>` before
switching. Adding PEC walls would change the physical problem.

Choosing frequency anchors
--------------------------

An **anchor** is a frequency at which gprMax solves for the electric and
magnetic fields of a port mode. With one anchor, the source and monitor use
a fixed field pattern across the pulse spectrum. This works well for a
narrow band in which the mode changes little. Over a wider band, multiple
anchors can give a more accurate modal reference for launching the wave and
separating incident from outgoing waves at the monitor.

Between anchors, the port interpolates the solved fields. For each channel,
those fields must form a continuous basis across frequency. For example, if
a channel represents an x-polarized mode, its field pattern can change with
frequency, but interpolating it with the orthogonal polarization at the next
anchor would launch the wrong field. Tracking establishes which solutions
belong together and aligns their phases before interpolation.

Choose a tracking method
^^^^^^^^^^^^^^^^^^^^^^^^

Keep ``tracking="auto"`` to follow a field through a change of rank or
align a degenerate pair. Set ``verification="full"`` to check the mesh
and, for open guides, the aperture. See :ref:`tracking settings
<eigenmode-tracking-settings>` for manual groups, legacy ordering and
refinement controls. The :ref:`open-guide checks <tracking-open-guide>`
explain how to test a field that reaches the aperture edge.

Choosing the solve frequencies
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``anchors="auto"`` chooses the primary solve frequencies.
Automatic anchor selection covers the band edges, centre, significant
pulse spectrum and geometrically spaced intermediate frequencies. Guard
anchors outside the output band cover the pulse tails. Passive-only setups
use the requested band alone. These cross-section solves take place during
setup. One broadband FDTD run still supplies the measured spectrum, and the
output frequency bins select where that spectrum is reported.

By default, the port first subdivides wide intervals in the measurement
band, targeting at most 10% fractional spacing. It then checks the
interpolated fields halfway between consecutive anchors and adds a solve
where the Maxwell residual exceeds its tolerance. This can increase setup
time, especially near cutoff. A list of explicit frequencies supplies
starting anchors for the same midpoint checks. One explicit frequency
still gives a fixed basis. To keep automatic mode assignment and only
warn about interpolation errors, pass
``tracking_config={"midpoint_refinement": False}``. See
:ref:`tracking limits <eigenmode-tracking-controls>` for the extra solve budget.

With automatic anchors and midpoint refinement, the tracker also bisects
intervals where a tracked mode changes between evanescent and propagating
while a measurement bin still lies inside the interval. See
:ref:`Example 6 <eigenmode-port-cutoff>`. Explicit anchors remain useful
for targeting a particular frequency. Inspect neighbouring profiles and
the :ref:`midpoint Maxwell residual
<tracking-midpoint-theory>`. The overlap tests continuity at the anchors.
The residual tests how well the interpolated fields satisfy Maxwell's
equations between them. Refine the spacing and compare the resulting
S-parameters when a small reflection matters.

Interpreting a tracking failure or cutoff
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For individual legacy modes, a neighbouring-field overlap below 0.9 raises
a warning and an overlap below 0.6 makes the match ambiguous. A known
degenerate group can be declared explicitly with ``degenerate`` under legacy
tracking. Automatic tracking detects such groups and attempts to resolve
ambiguous assignments before applying the anchor policy.

With automatic anchors, a failed guard can be discarded and the nearest
retained endpoint used for that spectral tail. An unresolved in-band match
for an individual mode may fall back to a single band-centre anchor if it
carries forward real power. The resulting fixed reference can lose accuracy
away from the centre. With multiple explicit anchors, an unresolved match
raises an error. Inspect the competing fields and revise the sampling.
A confinement warning on its own leaves the anchor policy unchanged.

At cutoff, the forward and backward waves can become difficult to separate.
Below cutoff, an evanescent field can serve as a receiving reference but
cannot supply a one-watt travelling-wave source. Split disconnected
propagating ranges into separate bands and inspect the validity masks.

Two anchor banks serve different purposes. ``anchor_mode_valid`` selects
propagating profiles for source injection and power normalization.
``anchor_mode_reference_valid`` also admits tracked evanescent patterns, so a
monitor can describe a decaying field even when it cannot treat that field
as a power-carrying wave. Interpolation stays within a contiguous branch and
never mixes propagating and evanescent references across cutoff. Every
requested mode, including passive monitored modes, must retain at least one
forward-real-power anchor. Inspect the profiles, ``RequestedAnchorPolicy``,
``ResolvedAnchorPolicy``, ``CandidateAnchorFrequencies``, and the retained
anchor masks in HDF5 to see which references were actually used.

Legacy declared degenerate groups are stricter: legitimate guard trimming or
cutoff exclusion applies to the whole group, and a failed group does not
fall back one member at a time. Resolved splitting, rank loss, or failed
in-band subspace tracking is an error. See :ref:`eigenmode-degenerate-theory`
for the tests used to make that decision.

.. _eigenmode-port-settings:

Band, port and excitation parameters
====================================

For a driven model, add these objects to the same grid as the aperture.
The snippets below use ``import gprMax``. For complete simulations, see
the :ref:`worked port models <eigenmode-port-examples>`.

* :ref:`EigenmodeBand <eigenmode-band-settings>` sets the measurement frequencies.
* :ref:`EigenmodePort <eigenmode-aperture-settings>` selects the aperture and monitored channels.
* :ref:`EigenmodeExcitation <eigenmode-drive-settings>` drives a channel.

.. _eigenmode-band-settings:

EigenmodeBand arguments
-----------------------

.. code-block:: python

   gprMax.EigenmodeBand(
       id="band", fmin=4e9, fmax=6e9, points=21,
       frequencies=(4.25e9, 4.75e9),
       transition="auto", spectral_threshold=1e-3,
   )

.. begin eigenmode_band_parameters

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 29 22 49

   * - Argument
     - Default
     - Meaning and constraints
   * - ``id``
     - Required
     - Non-empty identifier without whitespace. Exactly one band is allowed per grid.
   * - ``fmin``, ``fmax``
     - Required
     - Positive, finite frequency limits with ``fmax >= fmin``.
   * - ``points``
     - Required
     - Number of equally spaced output frequencies from ``fmin`` to ``fmax``, including both endpoints. Use one point when the limits are equal and at least two when they differ.
   * - ``frequencies``
     - No extra frequencies
     - Extra output frequencies in Hz, between ``fmin`` and ``fmax`` inclusive. Supply one number or a sequence. These are added to the frequencies selected by ``points``, then sorted from low to high; repeated values appear only once.
   * - ``transition``
     - ``"auto"``
     - Automatic pulse transition width, or a positive finite width in Hz.
   * - ``spectral_threshold``
     - ``1e-3``
     - Relative amplitude threshold for significant waveform spectral support; strictly between zero and one.

.. end eigenmode_band_parameters

For example, ``fmin=4e9``, ``fmax=6e9``, and ``points=3`` select
4, 5, and 6 GHz. Adding ``frequencies=(4.5e9, 5e9)`` gives the final list
4, 4.5, 5, and 6 GHz. The existing 5 GHz value is included only once, so the
final number of output frequencies can be larger than ``points``.

Every port measures at the same final list of output frequencies. On a
Yee grid, ``points`` and ``frequencies`` select output samples, while
``EigenmodePort.anchors`` selects the initial modal solves. A new sample
near cutoff can trigger additional :ref:`tracking checks
<tracking-midpoint-theory>`. A :ref:`DGTD port <dgtd-eigenmode-port>`
solves at every output frequency.

When ``NTFFAntennaPorts`` uses modal power, every NTFF frequency must be in
this list. NTFF may use fewer of these frequencies, so a dense S-parameter sweep
can share power data with a sparse far-field calculation.

Hash command: #eigenmode_band
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: none

   #eigenmode_band: band 4e9 6e9 21 4.25e9 4.75e9

The optional trailing values add output frequencies to the equally spaced
frequencies selected by ``fmin``, ``fmax``, and ``points``. Square brackets
denote optional arguments and are not typed into an input file.
``transition`` and ``spectral_threshold`` are Python-only controls; the hash
command uses their defaults.

.. _eigenmode-aperture-settings:

EigenmodePort arguments
-----------------------

.. code-block:: python

   gprMax.EigenmodePort(
       port=1, p1=(0.03, 0.005, 0), p2=(0.03, 0.095, float("inf")),
       direction="+", modes=(1, 2), anchors="auto", plot_fields=None,
       tracking="auto", matched=True,
   )

.. begin eigenmode_port_parameters

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 29 22 49

   * - Argument
     - Default
     - Meaning and constraints
   * - ``port``
     - Required
     - Unique positive, one-based port number within the grid.
   * - ``p1``, ``p2``
     - Required
     - Opposite physical corners of an axis-aligned aperture. Exactly one finite coordinate must match, defining its normal; the invariant 2D axis is ignored in that test.
   * - ``direction``
     - Required
     - ``"+"`` or ``"-"`` along that normal. Point both port directions into the device for the usual S convention.
   * - ``modes``
     - Required
     - An increasing sequence of unique positive mode indices, or a positive integer mode count. ``modes=2`` means modes 1 and 2; ``modes=(2,)`` means only mode 2.
   * - ``matched``
     - Omitted
     - ``True`` attaches a matched guide. Pass a dictionary such as ``{"length_cells": 40}`` to tune it. ``False`` keeps the physical feed. Omitting the option keeps the physical feed unless a legacy FDTD guide is declared separately. See :ref:`virtual-waveguide`.
   * - ``anchors``
     - ``"auto"``
     - One modal solve frequency, an increasing sequence of positive finite frequencies, or automatic candidate selection.
   * - ``mode_solver``
     - ``"cpu"``
     - Choose ``"cuda"`` or ``"metal"`` for the scalar or full-vector aperture eigensolve. This includes extra solves requested by :doc:`eigenmode_tracking`. See :ref:`eigenmode-port-cuda`.
   * - ``plot_fields``
     - ``None``
     - ``True`` forces modal-field PNGs, ``False`` suppresses them. ``None`` enables them only in geometry-only runs.
   * - ``tracking``
     - ``"auto"``
     - Match branches, select fields within degenerate groups, check confinement and refine interpolation. Use ``"legacy"`` for the previous solver ordering and anchor policy. Declaring ``degenerate`` without a tracking option selects ``"legacy"`` for compatibility. See :doc:`eigenmode_tracking`.
   * - ``verification``
     - ``"fast"``
     - With automatic tracking, ``"fast"`` checks residuals and edge fields on the original cross-section. Select ``"full"`` for an open guide or to test mesh convergence. It compares modes on a finer mesh and, for open guides, on larger windows.
   * - ``tracking_config``
     - ``None``
     - Optional :class:`gprMax.EigenmodeTrackingConfig` or mapping of thresholds and solve limits. The complete parameter table is in :doc:`eigenmode_tracking`.
   * - ``degenerate``
     - ``None``
     - Legacy tracking only: a group such as ``(1, 2)``, or disjoint groups such as ``((1, 2), (3, 4))``. All members must be in ``modes``. With ``tracking="auto"``, this argument is ignored and groups are detected from the solved spectrum.
   * - ``mode_polarizations``
     - ``None``
     - Optional single transverse axis (``"x"``, ``"y"``, ``"z"``) or finite nonzero real three-vector. The orthogonal partner is inferred from the positive port normal. Automatic tracking applies directions only to certified C4v E pairs with significant, well-conditioned rank-two electric moments. Preserve C4v symmetry in the active sampled materials and boundary constraints, including active air within the window; see :ref:`tracking-symmetry-options`. Shared direction pairs in both trackers and mode/group mappings in legacy tracking remain available with a deprecation warning until their removal in gprMax 5.0. Explicit pairs preserve both directions and signs, including valid nonorthogonal directions. See :doc:`eigenmode_tracking` for migration examples.

.. end eigenmode_port_parameters

The port normal is the axis on which the two aperture corners have the same
coordinate. Point each port into the device to use the usual scattering
convention. By default both driven and receiving ports follow field patterns
across frequencies and check the field at the aperture edges. Use
:ref:`tracking settings <eigenmode-tracking-settings>` to request additional
window comparisons or choose a polarization.

Use ``matched=False`` when the physical guide continues behind the port
through the domain PML. Use ``matched=True`` when the feed ends at the
reference plane and needs its own absorber. Each port measures
returning waves before they reach the absorber. The modal monitors supply
the S-parameters. Point receivers are optional.

Hash command: #eigenmode_port
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: none

   #eigenmode_port: 1 0.03 0.005 0 0.03 0.095 inf + 1,2 auto matched=true
   #eigenmode_port: 2 0.27 0.005 0 0.27 0.095 inf - 1,2 auto matched=true

Use ``inf`` for an invariant extent. The hash command takes explicit mode
indices. Write ``1,2`` for both modes and ``2`` for mode 2 alone. In Python,
the corresponding arguments are ``modes=(1, 2)`` and ``modes=(2,)``.
Specify ``auto`` or space-separated modal anchor frequencies. The
optional final ``y`` or ``n`` forces or suppresses the port's field plots.
Omitting it retains the geometry-only default. For example, replace
``auto`` with ``4e9 5e9 6e9 y`` to prescribe three anchors and plot the fields.
Named hash options may follow the anchor/plot tail. Specify
``matched=true`` to attach a guide with default settings. Select the
aperture solver with ``mode_solver=cpu``, ``mode_solver=cuda`` or
``mode_solver=metal``. Automatic tracking accepts
``tracking=auto`` and ``verification=full|fast``. Advanced names match
``EigenmodeTrackingConfig`` fields, for example
``residual_tolerance=1e-7``, ``edge_fraction_max=1e-3``, and
``max_solves=200``.

.. _eigenmode-drive-settings:

EigenmodeExcitation arguments
-----------------------------

.. code-block:: python

   gprMax.EigenmodeExcitation(
       port=1, mode=1, waveform="auto", amplitude=1.0,
       phase_deg=0.0, delay_s=0.0, plot_waveform=None,
   )

.. begin eigenmode_excitation_parameters

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 29 22 49

   * - Argument
     - Default
     - Meaning and constraints
   * - ``port``, ``mode``
     - Required
     - Existing port and one of its monitored modes. Each driven channel must be unique.
   * - ``waveform``
     - ``"auto"``
     - Band-adapted finite pulse, or the ID of an explicitly added ``gprMax.Waveform``. Simultaneous drives must share one base waveform.
   * - ``amplitude``
     - ``1.0``
     - Finite nonzero modal-amplitude scale. Omit the excitation to make a channel passive.
   * - ``power``
     - Not set
     - Positive finite relative incident-power scale, applying amplitude ``sqrt(power)``. Mutually exclusive with ``amplitude``; it scales the base pulse rather than specifying a constant time-domain power.
   * - ``phase_deg``
     - ``0.0``
     - Finite constant spectral phase in degrees.
   * - ``delay_s``
     - ``0.0``
     - Finite true time delay in seconds, applied as ``exp(-1j*2*pi*f*delay_s)``. Ensure the shifted pulse fits the time window.
   * - ``plot_waveform``
     - ``None``
     - Force or suppress the waveform/spectrum PNG with ``True`` or ``False``; ``None`` enables it only for geometry-only runs.

.. end eigenmode_excitation_parameters

Automatic excitation requires ``fmax > fmin`` and a time window long enough
to contain the pulse. For a single-frequency band, add an explicit waveform,
for example ``gprMax.Waveform(wave_type="contsine", amp=1, freq=5e9,
id="tone")``, and select ``waveform="tone"``. A custom broadband waveform's
exact sampled spectrum must fit the declared band's supported coverage.
Significant DC and Nyquist bins are warned about and discarded; more than
one percent of spectral power outside the allowed band is rejected. Use a
band-limited pulse rather than extending a measurement sweep over
frequencies the source cannot represent.
The automatic pulse has smooth spectral transitions outside the output band;
the anchor policy accounts for significant transition energy.

The diagnostic files are ``<output>_PortN_ModeM.png`` and
``<output>_EigenmodeExcitation.png``. Each modal anchor occupies one row with
tangential E and H vectors. With multiple drives, excitation filenames also
include ``_PortN_ModeM``. The waveform figure shows the sampled pulse, its
surrounding spectrum, the requested band, and the exact output DFT bins.

Hash command: #eigenmode_excitation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: none

   #eigenmode_excitation: 1 1 auto
   #eigenmode_excitation: 2 1 auto 0.5 90 0 y

The waveform, amplitude, phase, and delay default to ``auto``, 1, 0, and 0.
Supply preceding positional values when setting later values. The final
``y`` or ``n`` independently controls this drive's waveform/spectrum plot;
omitting it retains the geometry-only default. Repeated commands drive
distinct channels of one coherent state. The hash interface uses amplitude;
``power`` is a Python-only alternative.

Running hash input files
------------------------

Run a hash model with ``python -m gprMax model.in --geometry-only`` to inspect
it, then ``python -m gprMax model.in -outputfile results/model`` to simulate.

Grid geometry and solver support
================================

.. _eigenmode-pec-wall-sampling:

PEC wall construction and averaging
-----------------------------------

At an air/PEC boundary, the practical question is **which material wins at a
shared electric-field sample?** Electric fields are stored on the edges of
grid cells, so an air cell and a PEC cell can share a sample. If PEC wins, the
electric field at that sample is held at zero. If air wins, it can be nonzero.

The :ref:`circular guide in Example 7 <eigenmode-port-circular>` starts
with a PEC block and carves out an air bore. The order of construction
and the averaging setting determine which material sets the field at
the wall.

.. list-table:: Which material wins at the shared wall samples?
   :class: api-parameters
   :header-rows: 1
   :widths: 35 65

   * - Construction
     - Result at the boundary
   * - PEC first, then an air bore with ``averaging="y"``
     - **PEC wins** at samples shared with the remaining PEC wall. The
       bore's interior becomes air. Example 7 uses this setting.
   * - PEC first, then an air bore with ``averaging="n"``
     - **Air wins where the bore writes its samples**, including shared wall
       samples that it touches. The later object can overwrite the earlier
       PEC assignment there.
   * - Air or dielectric fill first, then PEC walls
     - **PEC wins where the walls write their samples.** The
       :ref:`anisotropic guide in Example 8 <eigenmode-port-crossing>` uses
       this order for its directional fill without averaging.

Thus, ``averaging="n"`` means direct assignment: the later object wins at the
samples it writes. With ``averaging="y"``, the remaining neighbouring PEC cells
keep their shared electric samples at zero. In hash inputs, the trailing
``y`` or ``n`` on a ``#box`` or ``#cylinder`` command selects this setting.

**The mode solver follows the winner.** It reads the final material at each
electric-field sample, exactly where FDTD stores that field. It does not
reapply the earlier PEC volume over an air sample. Both averaging settings
therefore work with both legacy and automatic tracking. The magnetic-field
reconstruction needed to maintain this agreement is described in
:doc:`eigenmode_port_theory`.

Choosing a different winner changes the wall represented on the grid. It can
change the effective bore size, cutoff frequency, and impedance, even though
FDFD and FDTD agree with each other. Neither setting makes a staircased circle
perfectly round; check mesh convergence for the intended physical geometry.
For unexpectedly large reflection in a uniform guide, also check frequency
anchor spacing, PML thickness, and recording duration.

The tracking guide shows the :ref:`two polarizations <eigenmode-example-7>`
and the :ref:`branch crossing <eigenmode-example-8>` in these models.

Direct eigenmode ports inside an HSG subgrid
--------------------------------------------

The same Python objects can be added to one ``SubGridHSG`` instead of the
main scene. Keep the band, all associated ports, waveform, and excitations
in that same grid. With ``autotranslate=True`` the port coordinates remain
global physical coordinates. The FDFD solver reads the final fine-grid
component material IDs and transverse cell sizes, and injection and monitoring
advance at every fine time step.

The entire aperture and its staggered Yee stencil must lie strictly within
the subgrid working region. No endpoint or adjacent normal magnetic plane may
touch the HSG coupling surface or enter the auxiliary/PML region. A modal
network cannot span different grids because its band and normalization are
local to the owning grid. Results appear under
``/subgrids/<subgrid ID>/eigenmode_ports/portN`` with fine ``dx_dy_dz`` and
``dt`` metadata; the CSV ends in ``_<subgrid ID>_sparameters.csv``.
Direct HSG ports and their optional matched guides support CPU, CUDA and
Metal execution without MPI. GPU auxiliary guides share their owner's
device and local time step. Their fields stay on the device during updates.
For Apple Metal, use ``subgrid=True, metal=True, gpu_precision="single"``
in ``g.run`` to run both grids and their HSG interface in native single
precision. With ``gpu_precision="double"``, the hybrid solver shares the
Yee fields with OpenMP, which handles the HSG interface.
See :doc:`input_api` for subgrid construction.

Supported configurations
------------------------

Choose the time-stepping backend for the type of feed you need.
The :ref:`aperture solver <eigenmode-port-cuda>` is a separate choice.

.. list-table:: FDTD port support for a single run
   :class: api-parameters
   :header-rows: 1
   :widths: 35 65

   * - Feed
     - Time stepping
   * - Direct main-grid port
     - CPU, CUDA, OpenCL or Metal, including 2D TE/TM. Use CPU for MPI domain decomposition.
   * - Matched 3D main-grid port
     - CPU, CUDA, OpenCL or Metal. CPU also supports MPI. See the material limits below.
   * - Matched 2D TE/TM port
     - CPU, CUDA or Metal without MPI.
   * - Matched port with a dispersive aperture
     - CPU, CUDA or Metal without MPI.

* **HSG subgrids.** Keep the entire port network in one grid. Direct
  subgrid ports and their matched guides require CPU, CUDA or Metal and cannot
  run with MPI.
* **Impedance walls.** Matched SIBC ports require an internal plane on the
  CPU, CUDA or Metal main grid without MPI. Include the lossy walls
  :ref:`inside the port aperture <sibc-port-aperture>`. If a PMC symmetry
  cut crosses the live aperture, use a direct port and
  :ref:`continue the physical guide through the domain PML <sibc-pml>`.
* **Reusable studies.** ``EigenmodeStudy`` uses a fixed model across its
  excitation cases. Check the study restrictions in :doc:`input_api`
  before using a single-run configuration for a complete matrix.

.. _eigenmode-port-cuda:

GPU aperture solves and time stepping
--------------------------------------

To solve modes on a GPU, add ``mode_solver="metal"`` or
``mode_solver="cuda"`` to each ``EigenmodePort`` that should use it.
For example, replace the port 1 declaration in the
:ref:`straight guide <eigenmode-first-model>` with the following code.

.. code-block:: python

   scene.add(g.EigenmodePort(
       port=1, p1=(0.03, 0.005, 0), p2=(0.03, 0.095, inf),
       direction="+", modes=(1, 2),
       anchors="auto", matched=True, mode_solver="cuda",
   ))

The default is ``mode_solver="cpu"``. Both GPU solvers use the same
Yee cross section and boundary conditions at every anchor. They support
scalar TE and TM lines and full-vector ports. SciPy factors the shifted
matrix on the CPU. The GPU applies the factors and builds the search
basis. Small projected eigensystems, residual checks and branch selection
run on the CPU. A request for nearly the entire spectrum can use a dense
CPU solve. Small apertures can be faster on the CPU. See
:ref:`dgtd-cuda-modes` for Metal and CUDA requirements, precision and device selection.

To advance the fields on Apple Metal, pass ``metal=True`` to ``g.run``.
The default ``gpu_precision="single"`` uses native Metal arithmetic.
With ``gpu_precision="double"`` the GPU uses software binary64 arithmetic
for modal TF/SF injection, impedance-wall source terms, field projection and
the DFT. The CPU and GPU share the field arrays. Guide coupling uses the
CPU implementation. This option can be slower than CPU double precision.

To advance the fields on CUDA, pass ``gpu=[0]``. CUDA and native Metal
combine the broadband profiles in one source launch per active electric or
magnetic update at each source. Long records transfer consecutive blocks
of envelope samples as the pulse advances, keeping GPU storage bounded.
The aperture DFT accumulates on the device. Both optimizations apply
with the default CPU aperture solver.

.. _eigenmode-measurements:

Terminate ports and measure S-parameters
========================================

Choose whether to extend the physical guide to the domain boundary or
attach a :ref:`matched guide <virtual-waveguide>`. A single drive measures
one column of the S matrix. Use :ref:`coherent drives <eigenmode-coherent-drive>`
for a combined excitation or an :ref:`eigenmode study <eigenmode-study>`
for all columns. In either case, check the :ref:`validity masks
<eigenmode-results>` before interpreting power.

.. _virtual-waveguide:
.. _virtualwaveguide-a-matched-termination:

Matched termination at the port
--------------------------------

A matched feed lets waves returning from the device continue along a uniform
guide into a perfectly matched layer (PML). With ``matched=True``, as in
the :ref:`first two-port model <eigenmode-first-model>`, gprMax continues
the device-side cross-section on an auxiliary grid and terminates it in
a PML [WAN2010]_.

An internal termination is useful for antenna measurements. A closed
near-to-far-field (NTFF) surface can enclose the antenna and feed aperture
with all its faces in homogeneous air. The auxiliary guide occupies separate
grid storage, so its conductor never crosses the measurement surface. The
main-domain PML absorbs the radiated fields.

How the matched guide works
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Think of the auxiliary guide as a straight extension behind the port. A
returning wave crosses the measurement plane and travels down that
extension to its absorber. If the port has an excitation, the forward
wave starts inside the extension and enters the physical feed through the
same plane. Without an excitation the auxiliary guide acts as a load.

.. figure:: ../../images_shared/virtual_horn_geometry.png
   :alt: A horn and port inside the main grid with a closed NTFF surface, coupled to an auxiliary guide containing the modal source and absorber.
   :width: 100%

   The port plane couples the two grids. The auxiliary guide carries a launched
   wave into the horn and a returning wave towards its own PML. The NTFF rear
   face remains in air behind the physical feed.

Keep the monitor at the physical port plane. It measures the wave reflected
by the device before that wave enters the absorber, so a mismatched antenna
can still have a large S11. The extension takes memory and time to simulate
but occupies no space in the main geometry. See :ref:`eigenmode-virtual-coupling`
for the two-grid update [WAN2010]_.

Place the matched aperture
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Place an ``EigenmodePort`` across the guided field and point ``direction``
toward the device. For an x-normal port, ``"+"`` launches toward increasing
x. The auxiliary guide extends toward decreasing x.

Give each matched port its own window after snapping to the Yee grid.
Two windows can share a PEC rim. Their interiors cannot overlap or enter
the region behind another matched aperture, where the guide clears the
main-grid fields. To measure multiple modes at one aperture, use a single
port with, for example, ``modes=(1, 2)``.

For a matched FDTD port, the solver takes the cross-section from the
first cell on the device side. No uniform feed length is required
behind the port. Draw a PEC plate or edge after the surrounding volumes
to keep it on the cut, even with a PEC volume behind it. Keep the first
device-side cell layer across the aperture clear of boundary PMLs and
``PMLSlab`` absorbers. For ordinary volume materials, a rear PML can end
exactly at the cut.

A material change in the next cell inside the device
contributes to the measured reflection. If a nearby bend or step excites
additional modes, check the result with more monitored modes or move the
reference plane farther into the straight guide.

On the FDTD main grid, a matched port clear of SIBC walls can sit directly
on a domain face. Use ``"+"`` at the lower face or ``"-"`` at the upper face. Set the
main-grid PML thickness on that face to zero and omit any symmetry condition
there. The auxiliary guide has its own PML.

* In 3D, face placement supports serial and MPI CPU runs, CUDA, OpenCL and Metal.
* In 2D, all TE and TM orientations support matched ports on CPU, CUDA and Metal without MPI.
* Dispersive bulk materials at the aperture require CPU, CUDA or Metal without MPI.
* On HSG subgrids, keep the plane and adjacent Yee stencil strictly inside
  the working region.

Set ``matched=True`` and add an ``EigenmodeExcitation`` if the port should
transmit. Omit the excitation for a passive receiving port. gprMax builds
the auxiliary guide and its PML automatically.

For a passive SIBC wall in 3D or reduced 2D TE/TM, place the matched
port on an internal Yee plane. The wall and its filling can end exactly
at that plane. The auxiliary guide continues the device-side wall and
medium, even when the main grid contains air behind the port. The
:ref:`legacy FDTD declaration <legacy-virtual-waveguide>` still requires
a uniform section across the cut.

Use isotropic materials throughout the field region of a matched SIBC
aperture. The high-frequency relative permittivity and permeability must
be finite and positive, and both conductivities finite and nonnegative.
For a dispersive substrate, add ``gprMax.DispersiveAveraging(enabled=True)``
to the scene. See :ref:`sibc-port-aperture` for how to include the lossy
wall in the window. If the sides of the window cut through a wide ground
plane, enlarge the window and compare attenuation and reflection.

A matched guide accepts a window edge on a PMC symmetry face only if all
affected electric samples lie in physical PEC or in the excluded interior
of an opaque impedance volume. A live aperture or SIBC surface sample on
that edge requires a direct port with the physical guide continued into
domain PML, or a model of the full cross-section.

The :ref:`pyramidal horn <eigenmode-horn-example>` uses this feed.
Add it after the domain, mesh, materials and horn geometry. Coordinates
are in metres and frequencies are in Hz.

.. code-block:: python

   scene.add(gprMax.EigenmodeBand(
       id="eigenmode_band", fmin=8e9, fmax=12e9, points=101,
       frequencies=(8e9, 8.5e9, 9e9, 9.5e9, 10e9, 10.5e9, 11e9, 11.5e9, 12e9),
   ))
   scene.add(gprMax.EigenmodePort(
       port=1, p1=(0.012, 0.033, 0.029), p2=(0.012, 0.057, 0.041),
       direction="+", modes=(1,), anchors="auto", matched=True,
   ))
   scene.add(gprMax.EigenmodeExcitation(port=1, mode=1, waveform="auto"))

The explicit frequencies ensure that every far-field sample has a
matching port measurement. The physical feed starts at x = 12 mm and
points toward the horn. The
example's closed NTFF box has its rear face at x = 10 mm, in air behind the
feed. The auxiliary guide uses separate grid storage, so its 30-cell
length does not need to fit into that 2 mm gap. Use the complete example for
the geometry, NTFF setup, and commands to run and plot the results.

An FDTD model with no eigenmode excitations can run when every eigenmode
port has a matched guide. It records raw modal spectra without normalized
S-parameters. With ``geometry_only=True``,
ports can be inspected without an excitation or matched guide. Combine an
``EigenmodeBand``, ``EigenmodePort``, and ``EigenmodeFieldOutput`` to export
tracked fields, as in :ref:`tracked-mode-gallery`.

.. _virtualwaveguide-arguments:

Customizing a matched port
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Use ``matched=True`` for the default 30-cell guide. To change its length,
absorber or source clearance, pass a dictionary to the same argument.
For example, this horn feed uses a longer guide with a thicker absorber.

.. code-block:: python

   scene.add(gprMax.EigenmodePort(
       port=1, p1=(0.012, 0.033, 0.029), p2=(0.012, 0.057, 0.041),
       direction="+", modes=(1,), anchors="auto",
       matched={"length_cells": 40, "pml_cells": 16},
   ))

.. begin virtual_waveguide_parameters

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 34 19 47

   * - Key in ``matched``
     - Default
     - Meaning and constraints
   * - ``length_cells``
     - ``30``
     - Total auxiliary-guide length, **including** its PML and source clearance. A positive integer, at least ``pml_cells + source_clearance_cells + 3``.
   * - ``pml_cells``
     - ``12``
     - Thickness of the auxiliary guide's absorbing layer at the end away from the port. An integer of at least 2 cells.
   * - ``source_clearance_cells``
     - ``6``
     - Distance between the internal source plane and the start of that PML. A positive integer number of cells, at least 1.
   * - ``pml_profile``
     - ``None``
     - Name of an existing reusable PML profile. ``None`` uses the global FDTD settings or the default DGTD Cartesian UPML profile.

.. end virtual_waveguide_parameters

Keep the port number on ``EigenmodePort``. You can reuse one settings
dictionary across several ports. In FDTD, cell counts
refer to the grid containing the port, along the guide axis. For a 1 mm
cell size, 30 cells mean a 30 mm auxiliary guide.

The remaining
``length_cells - pml_cells - source_clearance_cells`` cells separate the
source from the port connection. This gives 12 cells with the defaults. Increasing the
PML thickness or source clearance at fixed total length reduces this
separation. Increase the total length as needed. These constraints also
apply to passive guides.

.. _hash-command-virtual-waveguide:

Matched guides in hash files
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For the default horn feed, set ``matched=true`` on the port.

.. code-block:: none

   #eigenmode_port: 1 0.012 0.033 0.029 0.012 0.057 0.041 + 1 auto matched=true

For a custom guide, add the settings to the same command.

.. code-block:: none

   #eigenmode_port: 1 0.012 0.033 0.029 0.012 0.057 0.041 + 1 auto matched=true length_cells=40 pml_cells=16

The optional settings ``length_cells``, ``pml_cells``, ``source_clearance_cells``
and ``pml_profile`` use the same defaults and constraints as the Python API.

.. _legacy-virtual-waveguide:

Legacy FDTD virtual waveguides
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. warning::

   ``gprMax.VirtualWaveguide`` and ``#virtual_waveguide`` will be removed in
   **gprMax 5.0**. FDTD still accepts these declarations and emits a
   ``FutureWarning``. DGTD rejects separate guide declarations.

In an existing FDTD model that retains a separate guide declaration, omit
``matched`` on that port. The legacy guide requires an internal Yee plane
with matching cell materials and interior Yee component IDs on both sides.
It reads component IDs at the plane and solid materials from the detached
cell. Averaging may require additional uniform cells near a discontinuity.

To migrate, remove the separate guide and enable matching on the port.
For example, replace ``VirtualWaveguide(port=1, length_cells=40)`` with
``matched={"length_cells": 40}`` on port 1. In a hash file, remove
``#virtual_waveguide: 1 40`` and append ``matched=true length_cells=40`` to
the ``#eigenmode_port`` line for port 1. This selects device-side sampling.
Both ordinary volumes and :ref:`surface-impedance walls <sibc-port-aperture>` can
end at an internal matched plane.

.. _eigenmode-coherent-drive:

Drive several channels coherently
---------------------------------

With automatic tracking, mode numbers label branches at the reference
anchor nearest the band centre. Inspect the fields at both ports to identify
the polarization or waveguide mode associated with each label. For the
circular TE11 pair, use the same polarization convention at source and
receiver as in :ref:`eigenmode-example-7`.

Add distinct ``EigenmodeExcitation`` channels with the same base waveform
and set their ``amplitude`` and ``phase_deg``. For the two orthogonal TE11 channels in a circular guide, replace the
single excitation with the following pair.

.. code-block:: python

   scene.add(gprMax.EigenmodeExcitation(
       port=1, mode=1, waveform="auto", amplitude=1, phase_deg=0,
   ))
   scene.add(gprMax.EigenmodeExcitation(
       port=1, mode=2, waveform="auto", amplitude=1, phase_deg=90,
   ))

The 90-degree phase difference puts the two drives in quadrature.
Read the active reflection outputs for their combined state. To measure separate
S-matrix columns, excite each channel independently. For nonorthogonal
polarizations use the full power matrix to compute combined power. See :ref:`eigenmode-results`.

.. _eigenmode-results:

Reading coefficients and validity
---------------------------------

A port monitor compares the simulated electric and magnetic fields with the
reference patterns for its requested modes. It reports an ``incident`` and an
``outgoing`` **coefficient** for each mode and frequency: complex numbers that
describe how much of each wave is present, including its amplitude and phase.
An S-parameter divides an outgoing coefficient by the incident coefficient of
the driven channel. For example, S11 describes reflection at the driven port,
and S21 describes the response at port 2 to a drive at port 1.

Each frequency has a **validity mask** for the quantity being measured.
For a plot of S21, start with ``coefficient_valid_S`` at port 2. For a
power-wave interpretation, use ``power_wave_valid_S``. A false entry means
the requested interpretation is unavailable at that frequency. Treat it as
a gap in the plot. A zero value with a true mask can be a measured zero.

If a frequency is missing, the table shows where to look next. A port
needs a reference field, a way to separate incoming and outgoing waves,
and enough incident signal to form a ratio. A below-cutoff mode may pass
the coefficient check while carrying no forward real power on its own.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 30 18 52

   * - Port HDF5 dataset
     - Shape
     - Meaning in plain language
   * - ``reference_basis_valid``
     - ``(M, F)``
     - We have a tracked reference pattern to compare with the measured fields. This alone does not guarantee that incoming and outgoing amounts can be separated.
   * - ``power_basis_valid``
     - ``(M, F)``
     - The reference pattern supports forward real power and can be scaled to a known power. A purely decaying reference does not pass this check.
   * - ``coefficient_valid``
     - ``(M, F)``
     - The incoming and outgoing amounts can be separated without a numerically ambiguous fit. A decaying field can still pass this check.
   * - ``power_wave_valid``
     - ``(M, F)``
     - The coefficients are usable and also pass the physical power checks, including a usable modal power matrix. They can be used in power calculations with the normalization described below.
   * - ``coefficient_valid_S``
     - ``(M, F)``
     - The coefficients needed for this S ratio are usable, and the incident signal used as its denominator is strong enough to divide by.
   * - ``power_wave_valid_S``
     - ``(M, F)``
     - The S ratio also passes the physical power checks for both the driven input and the measured output. Use this mask when interpreting reflection or transmission as power.

Near cutoff a reference field can exist even when the incoming and
outgoing components are too similar to separate. At other frequencies the
source signal can be too weak to form S. The incident floor is -60 dB
relative to the peak in its reference-normalization class. See
:ref:`eigenmode-measurement-theory` for the separation and ratio tests.

Here ``F`` is the number of output frequencies and ``M`` is the number of
monitored modes at that port. All six masks share the ``(M, F)`` shape of
``incident``, ``outgoing``, and ``S``. The mode axis follows the port's
``ModeIndices`` attribute and the frequency axis follows ``frequency``. Raw
spectra exist for passive-only runs, while ``S`` and its masks exist only for
one isolated modal drive. An additional active source on the same
grid, the host or a subgrid changes the measurement to a simultaneous
drive. Muted sources and passive loads leave the isolated column available.
Multiple drives write ``active_S``,
``active_S_driven``, ``coefficient_valid_active_S``, and
``power_wave_valid_active_S``. Undriven entries have no active-S ratio.

Use the coefficient mask to inspect modal responses, including decaying
fields. Use the power-wave mask to select the subset that also supports a
physical power interpretation:

.. code-block:: python

   import h5py
   import numpy as np

   with h5py.File("straight_waveguide.h5", "r") as output:
       port = output["eigenmode_ports/port2"]
       frequency = port["frequency"][...]
       s21 = port["S"][0]  # first entry in this port's monitored mode list
       coefficient_mask = port["coefficient_valid_S"][0].astype(bool)
       power_mask = port["power_wave_valid_S"][0].astype(bool)
       coefficient_frequency = frequency[coefficient_mask]
       coefficient_db = 20 * np.log10(np.abs(s21[coefficient_mask]))
       power_wave_frequency = frequency[power_mask]
       power_wave_db = 20 * np.log10(np.abs(s21[power_mask]))

The CSV contains one row per frequency and destination channel, with complex
S, magnitude, dB magnitude, phase, ``coefficient_magnitude_squared``,
``coefficient_valid``, and ``power_wave_valid``. CSV masks refer to the ratio
in that row. The active-S CSV uses these same two mask column names.

For an orthogonal, power-normalized set of propagating modes, a coefficient's
magnitude squared gives its power, and an S-parameter's magnitude squared
gives the corresponding power ratio. With non-orthogonal modes, the modes
also contribute power through their interaction: use ``power_matrix`` and
keep these cross terms instead of adding individual squared magnitudes.
``electric_cross_power_matrix`` additionally describes the total-field power
in lossy ports. Both matrices have shape ``(F, M, M)``;
``power_matrix_valid`` and ``condition_number`` have shape ``(F,)``.
``condition_number`` describes how sensitive the coefficient fit is to small
numerical changes; a large value indicates a more difficult separation.
Invalid ratios remain in the frequency array as NaNs.

Check convergence separately by changing the mesh, recording time, port
placement or anchor spacing and comparing the same valid frequency bins.

Reading lossy and near-cutoff results
-------------------------------------

With gprMax's sign convention, a passive forward lossy mode has negative
``Im(n_eff)``. Its field amplitude decays with propagation. Do not change
the sign or take an absolute value to make it resemble a different solver's
display convention; compare attenuation and power in physical directions.
See :ref:`eigenmode-conventions` for the definitions.

Near cutoff, incoming and outgoing patterns can become difficult to
separate. Below cutoff, a meaningful field coefficient need not represent
transported real power. Check masks and conditioning, move bins away from
the exact singularity, and refine anchors. Neither more frequency bins nor
a finite output number certifies accuracy.

.. _eigenmode-study:

Complete matrices with EigenmodeStudy
-------------------------------------

Each monitored mode contributes a channel. With two modes at each
of two ports there are four channels, so the full matrix is 4 × 4.
Each entry describes how one incident wave contributes to one outgoing
wave, including any conversion into another mode.

Why one excitation gives one column
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Drive port 1 and read the outgoing waves at ports 1 and 2 to obtain
S11 (reflection) and S21 (transmission). Drive port 2 in a second case
to obtain S12 and S22. The first index gives the receiving channel and
the second gives the driven channel.

.. list-table:: Two independent excitations for a two-channel matrix
   :class: api-parameters
   :header-rows: 1
   :widths: 25 40 35

   * - FDTD case
     - Waves observed at both ports
     - Matrix entries determined
   * - Drive port 1, mode 1
     - Reflection back to port 1; transmission to port 2
     - First column: S11 and S21
   * - Drive port 2, mode 1
     - Transmission to port 1; reflection back to port 2
     - Second column: S12 and S22

A broadband pulse gives a column at many frequencies in one run. More
output frequencies sample that column more finely. More anchors improve
the port fields used to measure it. To obtain another column, change the
driven channel. Driving two channels together gives the response to that
combination, which is useful for active reflection or array radiation.

What the study runs and reuses
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``EigenmodeStudy`` manages these independent FDTD cases and assembles their
results. Keep the device geometry, materials, ports, and reference planes
fixed, and schedule each declared ``(port, mode)`` channel once. The study:

1. Builds the geometry, solves the modal anchor fields for the ports, and
   runs the first excitation through time.
2. Moves the scene's one excitation object to the next scheduled port and
   mode, preparing its waveform injection from the cached modal fields.
3. Clears the electric and magnetic fields, PML absorbing-boundary histories,
   and port DFT accumulators before advancing the next case through time.
   Responses from different cases therefore do not overlap.
4. Collects incoming and outgoing waves at every monitored channel and
   assembles an S matrix at each requested frequency.

Geometry and modal solves are reused, but each excitation still requires its
own time-domain simulation. Reusing the modal basis avoids repeating the
cross-section eigenmode calculations for an unchanged device.

A wave can also enter at a nominally passive port, for example after a
reflection from an absorber. The study uses the incident waves it actually
measures in each case. It marks a frequency invalid if the cases do not
provide enough independent information there. The incident matrix,
conditioning test and relation to reciprocity are in
:ref:`eigenmode-measurement-theory`.

Python example: excite each port in turn
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

After constructing a ``scene`` with geometry, materials, an ``EigenmodeBand``,
and ports 1 and 2 each declaring ``modes=(1,)``, add the following. The scene
must not already contain another ``EigenmodeExcitation``. The
:ref:`microstrip example <eigenmode-port-matrix>` provides the complete
geometry and script.

.. code-block:: python

   import gprMax

   excitation = gprMax.EigenmodeExcitation(port=1, mode=1, waveform="auto")
   scene.add(excitation)

   cases = [
       gprMax.StudyCase(
           "drive_port_1",
           [gprMax.ObjectState(excitation, port=1, mode=1)],
       ),
       gprMax.StudyCase(
           "drive_port_2",
           [gprMax.ObjectState(excitation, port=2, mode=1)],
       ),
   ]
   study = gprMax.EigenmodeStudy(cases)
   gprMax.run(scenes=[scene], study=study, outputfile="two_port")

``StudyCase`` names one run. Its ``ObjectState`` selects the ``port`` and
``mode`` of the same ``excitation`` object for that run; it does not add a
second simultaneous source. Here one call to ``gprMax.run`` performs two
FDTD cases and writes the aggregate ``two_port_study.h5``.

More modes mean more channels
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If both ports instead declare ``modes=(1, 2)``, the four channels are
``(1, 1)``, ``(1, 2)``, ``(2, 1)``, and ``(2, 2)``. Replace the two-case
schedule above with one case for each pair:

.. code-block:: python

   channels = [(1, 1), (1, 2), (2, 1), (2, 2)]
   cases = [
       gprMax.StudyCase(
           f"drive_port_{port}_mode_{mode}",
           [gprMax.ObjectState(excitation, port=port, mode=mode)],
       )
       for port, mode in channels
   ]
   study = gprMax.EigenmodeStudy(cases)

Pass this study to ``gprMax.run`` as above. Four FDTD cases produce a
4 by 4 matrix, with 16 entries at each frequency. For example, the case
driving port 1's mode 1 measures reflection into both modes of port 1 and
transmission into both modes of port 2. Driving port 1's mode 2 is a separate
case because its field pattern is a different input. With ``C`` declared
channels and ``F`` DFT frequencies, the study schedules ``C`` cases and
returns an array of shape ``(F, C, C)``. Include every declared channel exactly
once; the study checks the schedule before running it. At a given frequency,
use the validity masks below to distinguish usable coefficients from entries
that support a propagating-power interpretation.

Reading the assembled matrix
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``study.result`` is an ``EigenmodeStudyResult``. Its ``s``,
``coefficient_valid_s``, and ``power_wave_valid_s`` arrays use
``(frequency, output_channel, input_channel)`` order. ``channel_ports`` and
``channel_modes`` identify the channels. The aggregate
``<output>_study.h5`` stores ``S``, ``coefficient_valid_S``,
``power_wave_valid_S``, measured ``incident_matrix`` and ``outgoing_matrix``,
``coefficient_valid_wave_matrix``, ``power_wave_valid_matrix``, and the
de-embedding diagnostics. Load it later with
``gprMax.EigenmodeStudyResult.from_hdf5(path)``. The Python wave-mask attributes
have the same names as their datasets.

Use the channel metadata to look up the output row and input column. After
the two-port run, for example:

.. code-block:: python

   result = study.result
   channels = list(zip(result.channel_ports, result.channel_modes))
   left = channels.index((1, 1))
   right = channels.index((2, 1))

   s11 = result.s[:, left, left]    # reflection for excitation from the left
   s21 = result.s[:, right, left]   # transmission from left to right
   s12 = result.s[:, left, right]   # transmission from right to left
   s22 = result.s[:, right, right]  # reflection for excitation from the right
   valid_s21 = result.power_wave_valid_s[:, right, left]
   frequency = result.frequency[valid_s21]
   usable_s21 = s21[valid_s21]

The same lookup works with multiple modes: a channel is always a port/mode
pair, and the array indices are zero-based even though port and mode numbers
are one-based. ``s`` contains complex amplitude ratios, including phase;
use the coefficient mask instead when inspecting generalized below-cutoff
responses rather than propagating power waves.

Each case stores ``study/eigenmode_response/S_column`` with
``coefficient_valid_S_column`` and ``power_wave_valid_S_column``. Its measured
``incident`` and ``outgoing`` arrays use ``coefficient_valid_wave`` and
``power_wave_valid``. These case arrays have shape ``(F, C)`` for ``C`` channels.
Restart with ``gprMax.run(..., study=study, i=N)``; a compatible aggregate
retains already completed cases.

Hash command: #study
^^^^^^^^^^^^^^^^^^^^

Supply the independent excitation cases in a CSV file:

.. code-block:: none

   #study: eigenmode cases.csv

For a two-port model with one monitored mode per port, ``cases.csv`` contains:

.. code-block:: text

   case_id,object_id,port,mode
   drive_port_1,eigenmode_excitation_1,1,1
   drive_port_2,eigenmode_excitation_1,2,1

``eigenmode_excitation_1`` identifies the scene's single excitation object.
Each row selects one input channel. See :doc:`input_hash_cmds` for the full
study-command syntax.

The modal projection, full power matrices, and measured-excitation matrix
solve are derived in :ref:`eigenmode-measurement-theory`.

Troubleshooting
===============

.. _eigenmode-convergence:

Checking convergence of a port measurement
------------------------------------------

Start with a geometry-only run. Check the wave direction, field tails,
polarization at both ports and spectral coverage of the pulse. Then vary one
setting at a time and compare the measured quantity over the required band.

* Enlarge an open aperture to test truncation. Refine the spatial mesh to
  test the represented geometry, especially at curved walls and narrow gaps.
* Reduce anchor spacing where the field or impedance changes rapidly. With
  automatic tracking, inspect the midpoint Maxwell residual for those
  intervals. This check tests the fields used *between* solved frequencies.
* Change the feed termination length, PML thickness and source clearance
  within the guide's length constraints. Extend the record to capture
  propagation and ring-down. Compare the resulting reflection, transmission
  or gain to the accuracy required for the measurement.

Common warning and error messages
---------------------------------

The excerpts below omit port IDs, frequencies, and other run-specific values.
Inspect the geometry-only field plots and the affected frequency range before
changing the model.

.. list-table:: Mode tracking and polarization
   :class: api-parameters
   :header-rows: 1
   :widths: 40 60

   * - Warning or error excerpt
     - Suggested fix
   * - ``anchor mode overlap ... below the warning threshold`` or
       ``The broadband anchor modes cannot be tracked reliably``
     - Inspect neighbouring anchor profiles, mode ordering, and cutoff.
       Add closer frequency anchors. For crossings or degenerate modes,
       use ``tracking="auto"``; with legacy tracking, declare the actual
       degenerate groups. Use a single frequency only when a fixed modal
       basis is appropriate for the intended simulation.
   * - ``Automatic mode tracking ... is unresolved between ...``
     - Inspect the tracked fields and numerical validity near that interval.
       Refine anchor spacing and mesh resolution, and check that the aperture
       contains the whole mode. Check the candidate coverage using the
       diagnostics described in :doc:`eigenmode_tracking`. A single anchor
       selects a fixed basis; it does not resolve an unidentified branch.
   * - ``unbound_suspect confinement diagnostics``
     - Inspect the field near the aperture edge and the reported reason.
       For an open dielectric guide, enlarge the transverse window and check
       convergence with window size and mesh spacing. Check whether the mode
       remains guided near cutoff. Numerically valid anchors can still
       represent a poorly confined field.
   * - ``Degenerate modal group has rank loss or ill-conditioned fields``
     - With legacy tracking, verify that the declared group contains distinct
       modes from the same physical degenerate subspace. Inspect cutoff and
       field profiles, then refine the mesh and anchors. Automatic tracking
       can detect groups without a manual declaration.
   * - ``Two-direction sequences and per-mode/per-group mode_polarizations mappings are deprecated``
     - Prefer one global transverse direction when its inferred orthogonal
       partner matches the intended basis. Both trackers retain explicit shared
       pairs, preserving their signs and nonorthogonal directions; mappings
       require legacy tracking. These compatibility forms will be removed in
       gprMax 5.0; see :doc:`eigenmode_tracking` for migration and phase conventions.
   * - ``Mode polarization must be transverse to the port normal``
     - Supply one nonzero direction in the port's transverse plane, such as
       ``mode_polarizations="y"`` for a z-normal port. See
       :doc:`eigenmode_tracking` for the polarization convention.

.. list-table:: Pulse spectrum and frequency coverage
   :class: api-parameters
   :header-rows: 1
   :widths: 40 60

   * - Warning or error excerpt
     - Suggested fix
   * - ``Eigenmode anchors do not cover the significant excitation spectrum``
       or ``anchor frequencies do not cover the significant waveform spectrum``
     - Use per-port ``anchors="auto"``, widen explicit anchors to cover the
       pulse spectrum, or narrow the pulse bandwidth. For a finite band,
       ``EigenmodeExcitation(..., waveform="auto")`` supplies a validated
       bandpass waveform. Measurement frequencies alone do not define the
       full excitation spectrum.
   * - ``waveform has significant DC or Nyquist content``
     - Use ``waveform="auto"`` or a band-limited custom pulse whose spectrum
       lies above zero and below the temporal Nyquist frequency. Check the
       sampled waveform and spectrum; the reported endpoint bins are discarded.
   * - ``waveform has zero or non-finite spectral energy`` or
       ``no usable positive-frequency spectral energy``
     - Check waveform amplitude, finite sample values, source timing, and
       recording duration. Ensure the pulse occurs within the run and contains
       positive-frequency energy away from DC and Nyquist.

.. list-table:: Port placement and input references
   :class: api-parameters
   :header-rows: 1
   :widths: 40 60

   * - Warning or error excerpt
     - Suggested fix
   * - ``Eigenmode receiver ... is not next to a PML`` or
       ``not next to the ... PML interface``
     - Provide a uniform guide continuation into a nonzero PML and place the
       port at the indicated interface, or use ``matched=True`` for an
       attached termination. Check PML thickness and reflection convergence. During a
       geometry-only inspection this warning concerns the subsequent driven run.
   * - ``A positive-direction eigenmode source must be at least one cell inside
       the lower domain boundary``
     - Move the direct source inward by at least one cell so its staggered
       magnetic-field plane fits inside the grid. If the feed ends at a
       domain face, see :ref:`virtual-waveguide` for matched termination.
   * - ``Yee stencil must lie strictly inside the subgrid working region``
     - Move the entire aperture inward, including its adjacent magnetic plane,
       or enlarge the subgrid working region. Keep the stencil away from the
       coupling surface and auxiliary/PML region. See the HSG notes above.
   * - ``Eigenmode port ... is already defined`` or ``references unknown waveform``
     - Give each port a unique number and define the referenced waveform before
       its excitation. Keep the band, ports, waveform, and excitations in the
       same owning grid.

.. _eigenmode-port-examples:

Worked port models
==================

Run from the directory containing ``examples/`` with this version of
gprMax installed. A writable copy of the complete ``examples/`` tree works.
Each numbered model exposes ``build_scene()``. Use ``--geometry-only`` to
inspect the modes before running the time steps. The introductory
``two_port_waveguide.py`` uses the Python API directly. For its preview,
change the :ref:`run call <eigenmode-open-guide>`.

* Compare :ref:`a straight guide <eigenmode-port-straight>` with
  :ref:`a bend <eigenmode-port-bend>` to measure conversion.
* Use the :ref:`horn <eigenmode-horn-example>` or
  :ref:`phased array <eigenmode-port-array>` for radiation patterns.
* Measure :ref:`a complete matrix <eigenmode-port-matrix>` or check
  :ref:`coefficients near cutoff <eigenmode-port-cutoff>`.
* Inspect :ref:`the circular pair <eigenmode-port-circular>` and
  :ref:`a branch crossing <eigenmode-port-crossing>` for changes in
  polarization or mode order.

Examples 1–6 write beside the script by default. Keep that location
for their no-argument plotters. ``--output PATH`` changes the output
stem and ``--gpu N`` selects a CUDA device for time stepping. The examples
use the default CPU aperture solver. The reported CPU runs use single precision for examples 1–6 and
double precision for examples 7–8.

All eight models use **matched ports and automatic anchors**. Set
``matched=True`` on both driven and passive ports. With ``anchors="auto"``,
gprMax selects the initial solve frequencies. Automatic mode tracking
and midpoint refinement are on by default. The tracker can add modal
solves while keeping the requested measurement frequencies fixed.
Each physical feed stops at its port plane. Leave air between the end
of the feed and the main-grid PML. The matched guide has its own PML.

Check convergence with mesh spacing and recording time before relying
on a small reflected signal.

.. _eigenmode-port-straight:

Example 1: a broadband pulse between matched ports
--------------------------------------------------

The :ref:`first two-port model <eigenmode-first-model>` above includes
the complete simulation. The packaged version also accepts command-line
options for a geometry preview, GPU selection and output location.

``Snapshot(..., fileext=".h5")`` requests the HDF5 field arrays consumed by
the plotter. Set the extension explicitly in the Python API; the snapshot
default is VTK-HDF.

:download:`Complete Python model <../../examples/features/eigenmode_ports/example_1_straight_waveguide/straight_waveguide.py>`

.. code-block:: console

   python -m examples.features.eigenmode_ports.example_1_straight_waveguide.straight_waveguide --geometry-only
   python -m examples.features.eigenmode_ports.example_1_straight_waveguide.straight_waveguide
   python -m examples.features.eigenmode_ports.example_1_straight_waveguide.plot_results

Inspect the modes and pulse in the preview. The reference run started
with 10 anchors at each port and added 30 during midpoint refinement.
In ``straight_waveguide.h5``, compare ``requested_frequencies`` and
``adaptive_frequencies`` under ``eigenmode_ports/port1/mode_tracking``.
The confinement warning for mode 2 applied only to guard frequencies
below 3.8 GHz. All 21 frequencies in the 4–6 GHz band passed the
power-wave checks for both modes.

Try ``mode=2`` in the excitation, or refine the mesh and compare S11/S21.
Temporarily requesting ``modes=(1, 2, 3, 4)`` exposes artificial aperture box
modes in this geometry. Inspect their boundary interaction and sensitivity to
aperture size before including additional modes in an analysis.

.. _eigenmode-port-bend:

Example 2: a curved waveguide
-----------------------------

Two cylindrical sectors form a tight 90-degree bend in a dielectric slab.
The matched ports sit at the slab ends. Port 1 at x = 20 mm launches a
broadband pulse along +x. Port 2 at y = 165 mm faces the bend along −y.
Both apertures include 35 mm of air on each side of the core. The slab
ends at the port planes, leaving 15 mm of air before the main-grid PMLs.
Each port monitors two modes at 81 frequencies from 4 to 8 GHz.

:download:`Complete Python model <../../examples/features/eigenmode_ports/example_2_curved_waveguide/curved_waveguide.py>`

.. code-block:: console

   python -m examples.features.eigenmode_ports.example_2_curved_waveguide.curved_waveguide --geometry-only
   python -m examples.features.eigenmode_ports.example_2_curved_waveguide.curved_waveguide
   python -m examples.features.eigenmode_ports.example_2_curved_waveguide.plot_results

With ``anchors="auto"`` and automatic tracking, each port started with 15
anchors. Midpoint refinement added 41. The confinement warnings applied
only to guard frequencies below 3.85 GHz. Both modes passed the power-wave
checks at all 81 measurement frequencies.

``curved_waveguide_sparameters.png`` shows reflection and conversion into the
second output mode. Mode-2 transmission peaked at −2.63 dB near 4.5 GHz.
At 5 GHz transmission was −6.05 dB in mode 1 and −2.92 dB in mode 2.
The bend transfers more power into mode 2 at that frequency.

In ``curved_waveguide_field_propagation.png``, follow the pulse around the
bend from port 1 (orange) to port 2 (green).
Compare with the straight guide over their shared 4–6 GHz range. Increase
the bend radius and inspect how reflection and conversion change. If modal
profiles exchange character with frequency, check how the tracker matched
the fields across the band.

.. _eigenmode-horn-example:

Example 3: a pyramidal horn antenna
-----------------------------------

The hollow rectangular feed expands through nine staircased PEC sections.
Its rear edge coincides with the matched port at x = 12 mm, leaving
4 mm of air before the main grid's PML. The port launches the fundamental
TE10-like mode over 8–12 GHz.

:download:`Complete Python model <../../examples/features/eigenmode_ports/example_3_antenna_and_farfield/horn_antenna.py>`

The 101-point band has 40 MHz spacing. The NTFF transform needs nine
frequencies at 0.5 GHz intervals. Four fall between the uniform bins,
so ``frequencies`` brings the measurement count to 105.

With ``anchors="auto"``, the port tracks the mode across the pulse
spectrum. In the reference run midpoint refinement added 15 solves
to the 10 initial anchors. The guards near 4.94 and 6.06 GHz were below
cutoff. The monitor kept their fields as generalized references, while
one-watt source synthesis used the 23 propagating anchors. All 105
measurement frequencies passed the coefficient and power-wave checks.

.. code-block:: console

   python -m examples.features.eigenmode_ports.example_3_antenna_and_farfield.horn_antenna --geometry-only
   python -m examples.features.eigenmode_ports.example_3_antenna_and_farfield.horn_antenna
   python -m examples.features.eigenmode_ports.example_3_antenna_and_farfield.plot_results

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

Directivity describes the radiation pattern. Gain includes radiation
efficiency, and realized gain also includes feed mismatch. The closed surface
is possible because the region behind the physical feed is homogeneous air.
Refine the mesh and vary the NTFF surface, feed length, auxiliary PML, and
time window before using the values quantitatively.

.. figure:: ../../images_shared/horn_principal_planes.png
   :alt: Simulated horn E-plane and H-plane radiation cuts at ten gigahertz, comparing directivity, gain, and realized gain.
   :width: 100%

   Example 3: the horn's principal-plane patterns at 10 GHz. The main beam
   points along +x, at zero degrees in both cuts.

.. _eigenmode-port-matrix:

Example 4: the complete dominant-mode S matrix
----------------------------------------------

A shielded microstrip has a central 2 mm series gap. The PEC ground,
side walls and lid form a 12 mm wide shield around the 4 mm strip. The
two matched ports at x = 16 and 80 mm face the gap and monitor the
dominant quasi-TEM mode. The strip, substrate and shield stop at the port
planes, leaving 8 mm of air before each main-grid PML. Each port has its
own terminated auxiliary guide.
``build_scene()`` returns both the scene and its two-case ``EigenmodeStudy``.
The cases change the same excitation object between ports 1 and 2.

:download:`Complete Python model <../../examples/features/eigenmode_ports/example_4_complete_s_matrix/complete_s_matrix.py>`

.. code-block:: console

   python -m examples.features.eigenmode_ports.example_4_complete_s_matrix.complete_s_matrix
   python -m examples.features.eigenmode_ports.example_4_complete_s_matrix.plot_results

The aggregate ``complete_s_matrix_study.h5`` contains the 2 by 2 matrix at
101 frequencies from 4 to 8 GHz. With ``anchors="auto"`` and automatic
tracking, midpoint refinement added five anchors to the initial 15 at each
port. The second FDTD case reuses the first build's geometry and modal
basis. The solver retains all measured incident waves,
including those at nominally passive channels, and solves ``B = S A``.
Incomplete or ill-conditioned incident bases invalidate the affected matrix
bins while retaining the measured matrices and diagnostics.

``complete_s_matrix.png`` plots magnitude and phase for all four entries.
All 101 frequencies passed the power-wave checks. At 6 GHz, S11 was
−0.23 dB and S21 was −12.79 dB. The stored complex values agreed exactly
for both S21 and S12 and for S11 and S22 on this symmetric grid. As a
power check, sum the squared magnitudes down each column. In the reference
run both sums stayed within 0.000032 of one across the band.
To resume an interrupted study, pass
``--restart 2`` with the same output stem and an existing compatible aggregate.

.. _eigenmode-port-array:

Example 5: a phased array and active S-parameters
-------------------------------------------------

Four open apertures lie 18 mm apart along y. Their metal guides begin
at the matched planes at x = 18 mm, with 10 mm of air between the guide
ends and the main grid's PML. All four channels are driven in one run
with equal amplitudes and a phase step of −108°. Each port uses
``anchors="auto"`` to track its fundamental mode.
Midpoint refinement added 15 solves to each port's 10 initial anchors.
Two low-frequency guards fell below cutoff, leaving 23 propagating
anchors per feed.

:download:`Complete Python model <../../examples/features/eigenmode_ports/example_5_phased_array/phased_array.py>`

.. code-block:: console

   python -m examples.features.eigenmode_ports.example_5_phased_array.phased_array --geometry-only
   python -m examples.features.eigenmode_ports.example_5_phased_array.phased_array
   python -m examples.features.eigenmode_ports.example_5_phased_array.plot_results

Ten uniform modal bins plus exact 9, 10, and 11 GHz values produce thirteen
output frequencies. NTFF uses the five integer-GHz bins and stores the dense
one-degree xy-plane cut. Total radiated power for directivity and gain comes
from an internal full-sphere quadrature, even though only the cut is saved.

``phased_array_active_sparameters.csv`` and HDF5 ``active_S`` describe this
coherent array state. Active reflection at channel q is its outgoing wave
divided by its measured incident wave, so it depends on all drive weights.
All 52 active coefficients passed the power-wave checks. At 10 GHz
the active reflection magnitudes were −5.93, −8.80, −9.44 and −13.18 dB
for ports 1 through 4. Use separate study cases to recover independent
columns of the S matrix.

The array-factor target is approximately 30 degrees from +x toward +y at
10 GHz. On the one-degree angular grid the simulated beam peaked at
36°, 32°, 28°, 25° and 23° for 8, 9, 10, 11 and 12 GHz, respectively.
A fixed phase increment produces beam squint. Aperture patterns, mutual
coupling and the grid can also shift the simulated peak. Try true delays
through ``delay_s`` and compare the frequency dependence. Keep each delayed
pulse within the recording window.

.. _eigenmode-port-cutoff:

Example 6: near and below cutoff
--------------------------------

Two matched ports face each other across 12 mm of air-filled rectangular
guide. Its 6 mm width sets the analytical TE10 cutoff at 24.9827 GHz.
Seven of the 100 requested frequencies lie below cutoff.

Inspect ``near_cutoff.vtkhdf`` from the geometry preview. The four PEC
walls run from x = 4 to 16 mm, ending exactly at the two port planes.
The main grid has 2.4 mm of PML on each x face and none on the y and z
faces. The air gaps behind ports 1 and 2 are 1.6 and 9.6 mm, respectively.

Both ports track TE10 with ``anchors="auto"``. Midpoint refinement
narrows the interval between evanescent and propagating anchors while
it contains a measurement frequency. In the CPU run each port started
with nine anchors and added 44, giving 53 modal solves and 48 propagating
anchors. The last evanescent anchor was at 24.952 GHz and the first
propagating one was at 24.991 GHz. The 100 DFT bins stayed fixed.

:download:`Complete Python model <../../examples/features/eigenmode_ports/example_6_near_cutoff/near_cutoff.py>`

.. code-block:: console

   python -m examples.features.eigenmode_ports.example_6_near_cutoff.near_cutoff --geometry-only
   python -m examples.features.eigenmode_ports.example_6_near_cutoff.near_cutoff
   python -m examples.features.eigenmode_ports.example_6_near_cutoff.plot_results

``near_cutoff_sparameters.png`` compares S11 and S21 with the analytical
attenuation and phase of TE10. All 100 transmission bins passed
``coefficient_valid_S``. The first seven describe the evanescent field.
Use the squared magnitude as a power ratio only where
``power_wave_valid_S`` is true. This applies to 93 bins starting at
24.992 GHz. At exact cutoff the forward and backward solutions coincide.
Check accuracy separately. The ideal uniform guide has zero reflection,
yet the CPU run gave S11 of −6.01 dB at the first propagating bin, only
9.7 MHz above cutoff. From 26 GHz onward S11 stayed below −42 dB.
Near cutoff the group velocity is low. Check both the time available
for the pulse to leave the guide and the auxiliary PML thickness.
In a CUDA single-precision check, extending the record from 4 to 16 ns
changed S11 at the first propagating bin from −6.01 to −6.04 dB with
the default 12-cell PML. With a 40-cell PML it changed from −13.10 to
−25.39 dB. For the thicker absorber, set
``matched={"length_cells": 58, "pml_cells": 40}`` on both ports. This
keeps the unabsorbed length at 18 cells. All four runs used the same
53 candidate anchors. Check convergence before interpreting small
reflections near cutoff.

.. figure:: ../../images_shared/near_cutoff_sparameters.png
   :alt: TE10 magnitude and phase compared with theory, with a detail of modal solves and DFT bins near cutoff.
   :width: 85%

   The shaded frequencies lie below TE10 cutoff. The bottom panel shows
   the additional modal solves near cutoff. Open circles mark bins with
   a transmission coefficient only. Filled squares mark valid power waves.

.. _eigenmode-port-circular:

Example 7: automatic circular TE11 tracking
-------------------------------------------

The two TE11 modes share an effective index. Compare the transverse
electric vectors in the geometry preview to distinguish the polarizations.
The matched ports sit on the end faces of the PEC block at z = 24 mm
and 64 mm. Only air extends into the domain PMLs. Automatic tracking
finds the pair, and midpoint refinement adds anchors where needed.
The :ref:`circular-guide walkthrough <eigenmode-example-7>` includes
the model, both launch commands and the measured S-parameters. The
:download:`equivalent hash input <../../examples/features/eigenmode_ports/example_7_auto_degenerate_te11/auto_degenerate_te11.in>`
launches mode 1.

Read the two geometry previews side by side. Each row of field plots
uses the same anchor frequency in both previews. The electric field at
the centre points along x for mode 1 (left) and along y for mode 2
(right). Open the full plots for :download:`mode 1 <../../images_shared/te11_mode1.png>`
and :download:`mode 2 <../../images_shared/te11_mode2.png>` to inspect the
vectors and colour scales.

.. |te11-x| image:: ../../images_shared/te11_mode1.png
   :alt: Automatically tracked TE11 mode 1 with electric field along x.
   :height: 180mm

.. |te11-y| image:: ../../images_shared/te11_mode2.png
   :alt: Automatically tracked TE11 mode 2 with electric field along y.
   :height: 180mm

|te11-x| |te11-y|

.. _eigenmode-port-crossing:

Example 8: automatic crossing in a square anisotropic bore
----------------------------------------------------------

A square PEC guide filled with ``diag(2.25, 1, 1)`` has TE10 and TE02
branches whose raw eigenvalue ranks exchange. The PEC walls and
anisotropic fill end at the matched ports, leaving air between the
guide and both domain PMLs. Both ports use automatic anchors,
tracking and midpoint refinement. At the 14.45 GHz
band centre, mode 3 is TE02 and mode 4 is TE10. Inspect the modal fields,
launch either channel, then check modal S11/S21 and the off-centre probe's
polarization. See :ref:`eigenmode-example-8` for both launched-mode runs
and the tracking diagnostics.

The :download:`Python model <../../examples/features/eigenmode_ports/example_8_C2v_square_anisotropic_crossing/auto_mode_crossing.py>`
sets ``transition=0.3e9`` to keep the pulse above TE02 cutoff.
This band setting is available only in Python.

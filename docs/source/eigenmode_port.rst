.. _eigenmode:
.. _eigenmode-port:
.. _fdfd-eigenmode-source:

****************************************
Eigenmode ports and S-parameter analysis
****************************************

An eigenmode port defines a reference plane in a waveguide. At each solve
frequency, or *anchor*, gprMax computes the electric and magnetic fields of
the selected modes on that cross-section. An excitation launches one of
these fields. At each port, a monitor projects the measured fields onto the
modal fields to separate waves travelling into and out of the device.
See :doc:`eigenmode_port_theory` for the field and
power conventions.

The `published HTML guide <https://docs.gprmax.com/en/latest/eigenmode_port.html>`_
renders the shared parameter tables that GitHub's source preview cannot expand.

.. contents:: On this page
   :local:
   :depth: 1

First two-port model
====================

Measure how much of a wave reaches the other end of a straight air guide.
This complete FDTD script uses a 2D TM model with perfectly conducting
walls at y = 0 and 40 mm. The first transverse mode propagates above
about 3.75 GHz. The next begins near 7.5 GHz. Only the first propagates
over the requested 5--6 GHz band.

Each port spans both walls. Port 1 faces +x and port 2 faces -x.
The 80 mm between them is the device under test. Both ends of the guide
continue into absorbing layers. Run the block as a Python script with
gprMax installed in a directory where it can write the results.

.. code-block:: python

   from math import inf
   import gprMax as g
   import csv

   s = g.Scene()
   s.add(g.Domain(p1=(0.160, 0.040, inf)))
   s.add(g.DomainMode("TM"))
   s.add(g.Discretisation(p1=(0.001,) * 3))
   s.add(g.PMLThickness(thickness=(10, 0, 0, 10, 0, 0)))
   s.add(g.TimeWindow(time=5e-9))
   s.add(g.EigenmodeBand(id="band", fmin=5e9, fmax=6e9, points=11))
   for port, x, direction in [(1, 0.040, "+"), (2, 0.120, "-")]:
       s.add(g.EigenmodePort(
           port=port, p1=(x, 0, 0), p2=(x, 0.040, inf),
           direction=direction, modes=(1,), anchors=(5.5e9,),
           plot_fields=False,
       ))
   s.add(g.EigenmodeExcitation(port=1, mode=1, waveform="auto"))
   g.run(scenes=[s], outputfile="guide", hide_progress_bars=True)

   with open("guide_sparameters.csv", newline="") as f:
       rows = list(csv.DictReader(f))
   for port in ("1", "2"):
       channel = [r for r in rows if r["destination_port"] == port]
       row = min(channel, key=lambda r: abs(float(r["frequency_hz"]) - 5.5e9))
       if row["coefficient_valid"] == row["power_wave_valid"] == "1":
           print("S" + port + "1", float(row["S_magnitude_db"]), "dB")
       else:
           print("Check the validity masks for port", port)

**Read the result.** The run writes ``guide.h5`` and
``guide_sparameters.csv``. Port 1 is the only driven channel. The rows
at destination 1 measure reflection (S11), and those at destination 2
measure transmission (S21). Near 5.5 GHz expect S21 close to 0 dB and
S11 well below it. A very small S11 is sensitive to resolution, time
window and termination. Its exact value is a poor regression target.

**Check the flags first.** A valid coefficient can still lack a valid
power interpretation. The code checks both flags before reporting the
magnitudes. It chooses the nearest frequency because the stored
single-precision value can differ from 5.5 GHz by a few hundred Hz.

**Why one anchor?** This example uses the mode shape at 5.5 GHz throughout
the band. In a dispersive or inhomogeneous cross-section, try
``anchors="auto"`` and compare the answer. To measure the reverse
direction, move the excitation to port 2, save under another name and
read the rows for the new source. The two directions supply separate
columns of the scattering matrix.

A dielectric guide with open transverse boundaries
==================================================

The three main objects are ``gprMax.EigenmodeBand``,
``gprMax.EigenmodePort``, and ``gprMax.EigenmodeExcitation``. Add them to the
same ``gprMax.Scene`` as the geometry and materials. A band defines the
frequencies to measure, a port defines a reference plane and monitored modes,
and an excitation selects a channel to drive. A *channel* is a
``(port, mode)`` pair. Driving one channel gives one column of the scattering
matrix. A complete matrix requires independent drives, as described in the
``EigenmodeStudy`` example.

Inspect the modes before running
--------------------------------

This is a complete two-port 2D dielectric-waveguide model. Coordinates and
cell sizes are in metres, frequencies in Hz, and times in seconds.
``float("inf")`` denotes the invariant extent of a 2D model.

.. code-block:: python

   from pathlib import Path
   import gprMax

   inf = float("inf")
   scene = gprMax.Scene()
   scene.add(gprMax.DomainMode(mode="TM"))
   scene.add(gprMax.Domain(p1=(0.24, 0.08, inf)))
   scene.add(gprMax.Discretisation(p1=(0.001, 0.001, 0.001)))
   scene.add(gprMax.TimeWindow(time=5e-9))
   scene.add(gprMax.PMLThickness(thickness=(5, 5, 0, 5, 5, 0)))
   scene.add(gprMax.Material(er=9, se=0, mr=1, sm=0, id="core"))
   scene.add(gprMax.Box(
       p1=(0, 0.03, 0), p2=(0.24, 0.05, inf), material_id="core",
   ))
   scene.add(gprMax.EigenmodeBand(
       id="band", fmin=4e9, fmax=6e9, points=21,
   ))
   scene.add(gprMax.EigenmodePort(
       port=1, p1=(0.02, 0.005, 0), p2=(0.02, 0.075, inf),
       direction="+", modes=(1, 2), anchors="auto",
   ))
   scene.add(gprMax.EigenmodePort(
       port=2, p1=(0.235, 0.005, 0), p2=(0.235, 0.075, inf),
       direction="-", modes=(1, 2), anchors="auto",
   ))
   scene.add(gprMax.EigenmodeExcitation(port=1, mode=1, waveform="auto"))
   gprMax.run(scenes=[scene], outputfile=Path("straight_waveguide"),
              geometry_only=True)

**Switching this geometry to DGTD requires an aperture decision.**
Here the transverse endpoints are inside the domain. A closed DGTD port
needs identifiable walls at both ends. An open DGTD port needs
``open_aperture=True``, full verification and enough clean space for
expanded windows. These particular endpoints touch the transverse PML,
so redesign the padding before switching. Extending the guide to PEC
walls would change the physical problem.

.. figure:: ../../images_shared/straight_waveguide_geometry.png
   :alt: Two-dimensional dielectric guide with a full-height port at each end, a dielectric core, and boundary PML.
   :width: 100%

   The two port planes span the guided field and its tails. Port 1 launches
   towards +x; port 2 faces the arriving wave from the opposite end. The
   uniform guide continues to the boundary PML.

First use ``geometry_only=True`` to build the material grid and solve the
modes without FDTD time stepping. Inspect the modal-field and waveform PNGs.
Set ``geometry_only=False`` to run the FDTD simulation. At each time step,
the port monitors accumulate the field spectra at the requested frequencies.
After the run, gprMax writes the HDF5 results and the S-parameter CSV file.
The example scripts use ``--geometry-only`` for inspection and run FDTD by
default.

Before interpreting S-parameters, check where returning waves are absorbed.
This example extends the physical guide through the domain PML, an absorbing
layer at its boundary. For a feed that ends at the port, set ``matched=True``
to attach a :ref:`matched guide <virtual-waveguide>`.

For a runnable script and result plots, use:

.. code-block:: console

   python examples/features/eigenmode_ports/example_1_straight_waveguide/straight_waveguide.py --geometry-only
   python examples/features/eigenmode_ports/example_1_straight_waveguide/straight_waveguide.py
   python examples/features/eigenmode_ports/example_1_straight_waveguide/plot_results.py

The full run writes ``straight_waveguide.h5`` and
``straight_waveguide_sparameters.csv`` beside the script. Expect mode-1
transmission near 0 dB, with small reflection and conversion into mode 2.
The plotter also shows the pulse travelling through the guide. See
:ref:`eigenmode-results` for mask-aware interpretation; a finite coefficient
alone is not evidence of a trustworthy power ratio.

Band, port and excitation parameters
====================================

EigenmodeBand arguments
-----------------------

.. code-block:: python

   gprMax.EigenmodeBand(
       id="band", fmin=4e9, fmax=6e9, points=21,
       frequencies=(4.25e9, 4.75e9),
       transition="auto", spectral_threshold=1e-3,
   )

.. include:: _includes/eigenmode_band_parameters.rstinc

For example, ``fmin=4e9``, ``fmax=6e9``, and ``points=3`` select
4, 5, and 6 GHz. Adding ``frequencies=(4.5e9, 5e9)`` gives the final list
4, 4.5, 5, and 6 GHz. The existing 5 GHz value is included only once, so the
final number of output frequencies can be larger than ``points``.

Every port measures at the same final list of output frequencies. Increasing ``points``
or adding ``frequencies`` increases output sampling; it does not request more
modal field solves. Those solves are controlled by ``EigenmodePort.anchors``.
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

EigenmodePort arguments
-----------------------

.. code-block:: python

   gprMax.EigenmodePort(
       port=1, p1=(0.02, 0.005, 0), p2=(0.02, 0.075, float("inf")),
       direction="+", modes=(1, 2), anchors="auto", plot_fields=None,
       tracking="auto", matched=False,
   )

.. include:: _includes/eigenmode_port_parameters.rstinc


The port normal is the axis on which the two aperture corners have the same
coordinate. Point each port into the device to use the usual scattering
convention. By default both driven and receiving ports follow field patterns
across frequencies and check their sensitivity to the artificial window. See
:doc:`eigenmode_tracking` for polarization choices and verification.

Use ``matched=False`` when the physical guide continues behind the port
through the domain PML. Use ``matched=True`` when the feed ends at the
reference plane and needs its own absorber. Each port measures
returning waves before they reach the absorber. The modal monitors supply
the S-parameters. Point receivers are optional.

Hash command: #eigenmode_port
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: none

   #eigenmode_port: 1 0.02 0.005 0 0.02 0.075 inf + 1,2 auto matched=false
   #eigenmode_port: 1 0.02 0.005 0 0.02 0.075 inf + 1,2 auto tracking=auto verification=full
   #eigenmode_port: 2 0.235 0.005 0 0.235 0.075 inf - 1,2 4e9 5e9 6e9 y

Use ``inf`` for an invariant extent and comma-separated mode indices such as
``1,2``. Specify ``auto`` or space-separated modal anchor frequencies. The
optional final ``y`` or ``n`` forces or suppresses the port's field plots;
omitting it retains the geometry-only default.
Named hash options may follow the anchor/plot tail. Specify
``matched=true`` to attach a guide with default settings. Automatic tracking accepts
``tracking=auto`` and ``verification=full|fast``. Advanced names match
``EigenmodeTrackingConfig`` fields, for example
``residual_tolerance=1e-7``, ``edge_fraction_max=1e-3``, and
``max_solves=200``.

EigenmodeExcitation arguments
-----------------------------

.. code-block:: python

   gprMax.EigenmodeExcitation(
       port=1, mode=1, waveform="auto", amplitude=1.0,
       phase_deg=0.0, delay_s=0.0, plot_waveform=None,
   )

.. include:: _includes/eigenmode_excitation_parameters.rstinc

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

Port geometry and frequency sampling
====================================

Choosing the reference plane and aperture
-----------------------------------------

Place a direct port in a straight section where the cross-section continues
unchanged on both sides of the plane. A :ref:`matched port <virtual-waveguide>`
can sit at the end of the feed, including on a main-grid face. Allow at least
two cells across each physical transverse direction. In a dielectric guide,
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

Choosing a tracking method
^^^^^^^^^^^^^^^^^^^^^^^^^^

At a crossing, two modes can
exchange ranks even though each field varies smoothly. At a degeneracy, the
solver can return a different combination of the same fields at each anchor.
In either case, a low overlap can flag a mismatch, but checking a fixed
rank alone cannot identify the intended channel.

The default, ``tracking="auto"``, compares the electric and
magnetic fields across the candidate modes and uses the eigenvalue trend to
follow a branch through a change of rank. For a degenerate group, it follows
the space spanned by the fields and selects a consistent basis within it.
If a match is ambiguous, it can solve at intermediate frequencies. See
:doc:`eigenmode_tracking` for the circular TE11 pair and for a branch
crossing in an anisotropic guide.

To reproduce the earlier solver ordering and anchor selection, set
``tracking="legacy"`` on each port. This follows each mode by eigenvalue
rank and checks overlap between neighbours. Existing models that specify
``degenerate`` and omit ``tracking`` retain their manual groups. Explicit
``tracking="auto"`` ignores manual groups and detects them from the spectrum.

Automatic tracking uses ``verification="fast"`` by default. Set
``verification="full"`` on an open waveguide port or when you want to check
mesh convergence. The extra solves compare the field pattern and propagation
constant on a finer transverse mesh and, for an open guide, on larger
windows. Automatic mesh refinement of an SIBC wall is unavailable. To
check that wall, refine the model mesh and repeat the run. A mode that changes appreciably with the window size may be a
spurious mode of the finite box or a guided mode truncated by the aperture.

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
:doc:`eigenmode_tracking` for the limits on additional solves.

Use explicit anchors where the modal fields or impedance change rapidly,
especially near cutoff, as in Example 6. Inspect neighbouring profiles and,
with automatic tracking, the :ref:`midpoint Maxwell residual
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

Running hash input files
------------------------

Run a hash model with ``python -m gprMax model.in --geometry-only`` to inspect
it, then ``python -m gprMax model.in -outputfile results/model`` to simulate.
The models in :doc:`eigenmode_port_examples` run directly with Python.

From one port to a network
==========================

Choose a termination and modal channels, then measure the network.
The worked models cover changes in cross section, bends and degeneracy.
Use :doc:`eigenmode_tracking` when the mode order changes across the band.

.. toctree::
   :maxdepth: 1

   eigenmode_measurements
   eigenmode_port_examples

Grid geometry and solver support
================================

.. _eigenmode-pec-wall-sampling:

PEC wall construction and averaging
-----------------------------------

At an air/PEC boundary, the practical question is **which material wins at a
shared electric-field sample?** Electric fields are stored on the edges of
grid cells, so an air cell and a PEC cell can share a sample. If PEC wins, the
electric field at that sample is held at zero. If air wins, it can be nonzero.

Example 7 first fills the region with PEC, then carves out an air bore. The
following rules explain what happens at the bore wall:

.. list-table:: Which material wins at the shared wall samples?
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
     - **PEC wins where the walls write their samples.** Example 8 uses this
       order for its anisotropic fill, which assigns directional materials
       without averaging.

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

The automatic circular-pair and anisotropic-crossing demonstrations are
:ref:`eigenmode-example-7` and :ref:`eigenmode-example-8` in the tracking guide.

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
Direct HSG ports and their optional matched guides use the CPU or CUDA update
cycle and do not support MPI. CUDA auxiliary guides share their owner's device
context and local timestep; their fields remain on the device during updates.
See :doc:`input_api` for subgrid construction.

Supported configurations
------------------------

For an ordinary single run, direct eigenmode ports work on CPU, CUDA,
OpenCL and Metal, including 2D TE/TM. On a domain-decomposed main grid,
use MPI with the CPU solver. Three limits affect the choice of model.

* **HSG subgrids.** Keep the entire port network in one grid. Direct
  subgrid ports and their matched guides require CPU or CUDA and cannot
  run with MPI.
* **Impedance walls.** Matched SIBC ports require an internal plane on the
  CPU, CUDA or Metal main grid without MPI. If a PMC symmetry cut crosses the live aperture,
  use a direct port and continue the physical guide into the domain PML.
  See :ref:`sibc-pml`.
* **Reusable studies.** ``EigenmodeStudy`` uses a fixed model across its
  excitation cases. Check the study restrictions in :doc:`input_api`
  before using a single-run configuration for a complete matrix.

Troubleshooting
===============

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

.. list-table:: Messages and suggested fixes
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

The numerical limitations, convergence considerations, and validation
evidence are collected in :doc:`eigenmode_port_theory`.

.. seealso::

   :doc:`eigenmode_port_theory` derives the modal operators, broadband source
   synthesis, and measurement equations. :doc:`eigenmode_tracking` explains
   tracking inputs and examples; :doc:`eigenmode_tracking_theory` derives
   branch assignment and symmetry-based basis construction.

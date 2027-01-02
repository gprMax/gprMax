********************
Eigenmode excitation
********************

Use an eigenmode port to launch a guided wave or measure the incident
and outgoing modes at a reference plane. For a voltage and current
across an antenna gap, see :doc:`DGTD_lumped`.

.. contents:: On this page
   :local:
   :depth: 1

.. _dgtd-eigenmode-port:

Defining the port and launching a mode
======================================

Place ``EigenmodeBand``, ``EigenmodePort`` and ``EigenmodeExcitation``
on the same ``DGTDDomain`` or ``SubGridDGTD``. The band selects the
measurement frequencies. The port defines the aperture and the modes to
measure. The excitation selects which of those modes to launch.

A WR-90 guide has a 22.86 mm by 10.16 mm bore. This example places
the reference plane at z = 30 mm and launches the second mode along +z.
The port measures both modes. The 15–16 GHz band is above
the first two modal cutoffs in an air-filled guide. The backing extends toward
smaller z. Set the DG mesh size to resolve the transverse field variation as
well as propagation in the guide.

.. code-block:: python

   region.add(g.EigenmodeBand(id="guide", fmin=15e9, fmax=16e9, points=5))
   region.add(g.EigenmodePort(port=1, direction="+", modes=(1, 2),
                              p1=(0, 0, 0.030), p2=(0.02286, 0.01016, 0.030),
                              matched=True))
   region.add(g.EigenmodeExcitation(port=1, mode=2, waveform="auto"))

The direction points into the device. Here ``direction="+"`` means
+z. To launch the fundamental mode, set ``mode=1``. Leave the port
in place and omit the excitation to measure a passive port. If port 1,
mode 1 is the only incident wave, its reflected amplitude divided by its
incident amplitude gives :math:`S_{11}`.

DGTD solves the aperture at every measurement frequency. The
:doc:`Yee tracking guide <eigenmode_tracking>` describes interpolation
between anchors on FDTD grids. DGTD supports RK4, AB3 and LTS-AB3 in a
standalone domain and Verlet and LTS-Verlet in a subgrid. The aperture
solver defaults to CPU. See :ref:`dgtd-cuda-modes` for GPU settings.

.. _dgtd-aperture-mesh:

Aperture mesh and modal order
=============================

Each aperture triangle inherits the permittivity, permeability and
electric and magnetic conductivities of the adjoining volume.
Continue the feed’s cross section, material
distribution and conducting sidewalls through the backing. At an
impedance wall the aperture solver evaluates the surface admittance at
each frequency. The time-domain guide uses the assigned surface law.

A zero-thickness conducting sheet inside the aperture also defines a
boundary. For example, the :ref:`microstrip-fed SIW antenna <dgtd-siw-slot>`
has a strip between FR-4 and air. Both sides of the strip meet triangles
in the port plane. DGTD follows the sheet through the matched guide and
sets the tangential electric field to zero on both sides of a PEC strip.
For an opaque impedance sheet, it applies the wall law separately to each
side. A free edge of the strip leaves a path around the tip.

The port solves a two-dimensional finite element problem before the DGTD
time loop starts. With the default P2 volume, the transverse field uses
second-order Nédélec elements and the longitudinal component uses continuous
P2 elements. The default port order is one for P1 volumes and two for
P2 through P6. For a port convergence study, keep the volume mesh and
order fixed and set ``element_order`` on the port. Choose an integer from
one through the smaller of four and the volume order. On P1 through P4
volumes, ``"match"`` follows the volume order.

The port inherits its geometry from the volume mesh. Keep the aperture
in a single plane, including all its edge and face nodes. Its outline can
follow a curved wall. For example, a P3 volume with the default generated
geometry gives a cubic representation of a coaxial rim and a second-order
modal field. To vary the shape approximation independently, set
``geometry_order`` on ``DGTDMesh``.

.. _dgtd-matched-port:

Matched ports and reference planes
==================================

With ``matched=True``, DGTD extrudes the reference triangles behind
the port, copies their material assignments and extends the conducting rim.
Each prism is split into tetrahedra. The extension connects to the device
only at the aperture. It contains a uniform launch section followed by a
Cartesian PML. To set the dimensions explicitly, replace the WR-90 port above
with this declaration.

.. code-block:: python

   region.add(g.EigenmodePort(
       port=1, direction="+", modes=(1, 2),
       p1=(0, 0, 0.030), p2=(0.02286, 0.01016, 0.030),
       matched={"length_cells": 30, "pml_cells": 12, "source_clearance_cells": 6},
   ))

Each axial layer has the median corner-to-corner edge length of the
triangular aperture. The extrusion repeats all geometry nodes, so the
launch and reference cuts have identical transverse maps.
The example places the source 12 layers behind the reference plane and six
layers ahead of the PML. For an imported mesh, put the aperture on existing
triangular faces. With native solids, the mesher inserts the reference plane.
On an exterior conducting end face, the aperture opens into the matched
guide. Its longitudinal walls retain the conductor law assigned to the rim.

The port may coincide with a material change. No straight length is
required in the physical model. Direction ``"+"`` takes material and
wall laws from the increasing-coordinate side of the aperture, and
``"-"`` takes them from the decreasing-coordinate side. A taper can start
at the aperture, including on an imported STEP part. Material on the
detached side does not define a separate incident medium. Keep any
physical junction you want to measure on the device side of the cut.

Use ``matched=False`` for a port on an internal plane of the physical model.
The domain now determines what happens to outgoing waves. For an absorbing
end use a domain PML or a fitted ``PMLSlab``. A PEC end reflects. Optionally
set ``launch_offset`` in metres and extrude the same material cross section
from the reference plane through the launch plane. DGTD checks
all three constitutive axes, conductivities and dispersion poles. Two
material names can describe the same law. If the two cuts have different
triangulations, DGTD projects the reference fields onto the launch cut.
Their areas and coverage must agree. Use a matched guide if independent
meshing gives the cuts different approximations of a curved rim.

The integration step accounts for the peak damping of every port PML, including
undriven ports. A thinner absorber can shorten the standalone time step
or increase the number of DG steps per Yee half step.

A matched port on the lower z face of a separate guide can use
``matched=True`` as well. Disable the main PML on that face and add
the port to the same region as the band and excitation.

.. code-block:: python

    feed = g.EigenmodePort(
        port=1, p1=(0, 0, 0), p2=(0.02286, 0.01016, 0),
        direction="+", modes=1, matched=True,
    )

Use ``matched={"length_cells": 40, "pml_cells": 16}`` to tune the
auxiliary guide or ``matched=False`` to keep a physical feed. Both solvers
take these settings directly on ``EigenmodePort``.

In a model imported from FDTD, move the settings of each separate
``VirtualWaveguide`` into ``matched`` on the corresponding
``EigenmodePort``. Omit the port number from the dictionary. DGTD
rejects separate declarations. See :ref:`legacy-virtual-waveguide` for
the gprMax 5.0 migration and :ref:`virtual-waveguide` for Yee constraints.

From a source checkout, run
``python -m examples.features.eigenmode_ports.matched_contact.matched_contact`` or download
:download:`matched_contact.py <../../examples/features/eigenmode_ports/matched_contact/matched_contact.py>`
to compare the two solvers on a dielectric-filled parallel-plate input
guide. The script puts the input port first at an air-to-dielectric cut
and then at the exterior face. It compares both results with the analytic
reflection from a second, physical junction 24 mm inside the device.

.. _dgtd-eigenmode-2d:

Line ports in two dimensions
============================

An ``EigenmodePort`` is a line normal to an in-plane axis. Set its
invariant coordinate to ``inf`` at both endpoints. The line FEM uses the
geometry nodes of the DG edges and a separate field order controlled by
``element_order``. Propagating modes carry 1 W/m. The only line symmetries
are ``C1`` and ``Cs``, with vector mirror parity in the latter case.
There is no two-dimensional irreducible representation for
``mode_polarizations``. Use ``EigenmodeBand``, ``EigenmodeExcitation``
and ``EigenmodeStudy`` for broadband port results.

For a closed guide, terminate each end of the aperture on a PEC, PMC or
passive impedance wall. Use :ref:`dgtd-impedance2d` for resistive and
dispersive wall models. To attach an auxiliary guide behind the reference
line, set ``matched=True`` on the port. To customise the extension, use
a configuration like the following in a guide with a 0.1 m transverse span.

.. code-block:: python

    domain.add(g.EigenmodePort(
        port=1, p1=(0, 0, inf), p2=(0, 0.1, inf), direction="+", modes=1,
        matched={"length_cells": 24, "pml_cells": 10, "source_clearance_cells": 5},
    ))

The guide repeats the material and mapped edge geometry of the line,
including its end walls. A layer is as thick as the median aperture edge
length. The remote PML absorbs waves travelling away from the device.
Only the reference line connects to the device. A remaining physical
trace behind the port is capped by PEC. Receivers sample the physical
mesh even where coordinates coincide. The ``matched_guides`` group gives
the auxiliary triangle ranges. A DGTD subgrid requires a lossless,
nondispersive guide fill and a seam inside the subgrid.

Check the :ref:`impedance conditions at the endpoints <dgtd-impedance2d>`
when an aperture terminates on a resistive wall.

.. _dgtd-mode-selection:

Mode selection and tracking
===========================

Both Yee and DGTD ports default to ``tracking="auto"``. DGTD uses this
method for both line and triangular ports. Every requested measurement
frequency gets a finite-element solve. Automatic source anchors also
cover the significant sampled spectrum of the drive. A single explicit
anchor fixes the launch profile while the receiving modes are still
solved at every measurement frequency. When specifying several anchors,
include the ends of the significant spectrum if it extends beyond the
measurement band. A geometry preview uses the same drive spectrum when
the time window is long enough. For a shorter preview, check
``mode_tracking`` attribute ``DriveSpectrumChecked`` before using the
exported frequencies to plan a transient.

Specify ``anchors`` on the port. The solver warns and ignores
``EigenmodeExcitation.frequency`` and ``EigenmodeExcitation.frequencies``.

Two checks can insert additional frequencies.

* The squared normalised overlap of the electric and magnetic fields
  tracks the identity of each mode. Both solvers scale the magnetic field
  by the free-space impedance. DGTD integrates these products over the
  aperture. An ambiguous match or a score below ``tracking_overlap=0.8``
  triggers a new solve between the two frequencies.
* Between anchors the solver uses :ref:`Rayleigh--Ritz projection
  <tracking-ritz-projection>` to recover the fields at the target frequency.
  It checks the full aperture equations at the midpoint and near a predicted
  cutoff. Both propagating and evanescent modes enter the test. A residual
  above ``midpoint_tolerance=3e-4`` triggers a new aperture solve at the
  midpoint. Intervals wholly outside the measurement band use ten times
  the tolerance.

Set ``tracking_config={"midpoint_refinement": False}`` on ``EigenmodePort``
to record the residuals without adding solves for interpolation error.
The overlap check stays active. ``max_solves`` limits additional adaptive
and verification solves. Required initial frequencies do not use this
budget. A loss of mode identity always stops the build.

The source evaluates the projected profiles at its padded FFT frequencies.
``EigenmodeFieldOutput`` records the full solves. S parameters remain
on the original ``EigenmodeBand`` bins.
Each port's ``mode_tracking`` group records ``requested_frequencies``,
``adaptive_frequencies``, ``insertion_reasons`` and ``final_frequencies``
in the results and the mode file. For N final frequencies, the N−1
intervals have ``midpoint_residuals``, ``midpoint_tolerances`` and a
``midpoint_tested`` mask per requested mode. A NaN residual means that no
mode qualified. The attributes ``MidpointRefinementEnabled``,
``NativeSolveCount`` and ``VerificationSolveCount`` describe the run.

At the lowest frequency mode 1 has the largest real part of the squared
propagation constant. As frequency increases, the solver compares the fields
on the aperture. It follows the space spanned by a pair of modes before
matching individual modes. This matters in a circular guide, where two
different linear combinations of the TE11 pair can describe the same field.
The HDF5 array ``tracking_frequency`` includes any intermediate solves.

Polarization and symmetry
-------------------------

For a square or circular guide with a transverse pair, set
``mode_polarizations="y"`` on a z-normal port to label the pair by the
directions +y and −x of its integrated transverse electric field.
For example, on a square air-filled guide with conducting sidewalls,
the following port uses the full volume order and requires fourfold
symmetry of the aperture. The two corners enclose the square cross section.

.. code-block:: python

   region.add(g.EigenmodePort(port=1, direction="+", modes=(1, 2),
                              p1=(0, 0, 0), p2=(0.02286, 0.02286, 0),
                              element_order="match", symmetry="C4v",
                              mode_polarizations="y", matched=True))

DGTD accepts ``mode_polarizations`` for a transverse-vector doublet of
an aperture with rotational order :math:`n \geq 3`. For Cnv this is
the E1 representation (called E in C3v and C4v). For Cn the two modes
must share a repeated root and have conjugate rotation characters
:math:`m=+1,-1`. The integrated transverse electric fields must span two
independent directions. The solver also checks how all six field components
transform under the aperture rotation and any selected mirror.

For example, a circular guide can carry both TE11 and TE21. A shared
polarisation direction selects the TE11 axes while TE21 keeps its angular
basis. A request targeting only TE21 raises a polarisation error. Declaring
a pair with ``degenerate`` still requires the same polarisation checks.

The default ``symmetry="auto"`` checks rotations and reflections of the
conducting rim, wall laws and material tensors at the solved frequencies.
It checks triangle connectivity and high-order geometry nodes separately.
For example, a rim with 32 identical segments
may have a mesh with only eightfold symmetry. The triangulation can then
give two polarisations slightly different propagation constants. When the
fields transform as a pair, the solver represents the requested polarisation
as a combination of both modes. Each keeps its own phase and attenuation
between the launch plane and the reference plane.

For a single mirror, use automatic detection or require ``symmetry="Cs"``.
The mirror can be at any angle in the port plane. At each frequency the solver
tests its action on the full electric and magnetic fields. Within a repeated
root it selects even and odd channels when both parities are present. A mirror
can also give two modes the same parity. A mirror alone does not imply equal
propagation constants. Modes with distinct roots keep their individual
eigenfields under Cs. For Cs, C1, C2 and C2v, omit ``mode_polarizations``
and select the desired channel by its mode index. Setting ``symmetry=None``
also disables polarisation selection.

For rotation-only symmetry, specify, for example, ``symmetry="C3"``.
The allowed finite planar groups are C1, Cs, Cn and Cnv for integer n ≥ 2.
An explicit group selects that subgroup of the aperture. Automatic detection
counts the vertices at maximum radius about the rim-vertex centroid and tests
only rotation orders dividing that count. Each possible mirror maps a chosen outer
vertex to a vertex in that same set, including itself.
The detector checks the DG face geometry at its original order, independently
of the FEM field order. A rim represented by a regular polygon has finite
rotational symmetry.

DGTD groups modes by the separation of their squared effective indices
:math:`n_i^2=(\beta_i/k_0)^2`. Near cutoff, a small mesh perturbation can
split the propagation constants of a polarisation pair even when their
squares remain close. DGTD uses the same criterion at the first frequency,
at subsequent frequencies and on the verification mesh. Each mode retains
its own propagation constant.

The default ``cluster_gap`` is ``1e-3`` for first-order ports and ``1e-5``
for higher orders. For example, suppose the normalised separation of the
squared indices in a symmetric square guide is ``3e-5`` and decreases with
mesh refinement. Set ``tracking_config={"cluster_gap": 1e-4}`` to include
the pair in the search. The field symmetry and overlap checks still apply.
The eigenpair residual tolerance remains ``1e-7``.

Use ``degenerate=(1, 2)`` to require that the two requested modes form an
eligible group. If the port rejects the pair, check the cross section,
material axes and mesh resolution. A real material asymmetry can split
the modes even when the mesh is symmetric. To follow the split modes
individually, omit the polarisation and group declarations and use
``symmetry=None``. Exactly repeated roots still use a reproducible basis.

.. _dgtd-coherent-drives:

Driving several modes
=====================

A port can launch several of its measured modes at the same time. Declare
one excitation per distinct ``(port, mode)`` pair. The following example
drives two propagating modes on port 1 in quadrature.

.. code-block:: python

   region.add(g.EigenmodeExcitation(port=1, mode=1, power=0.5))
   region.add(g.EigenmodeExcitation(port=1, mode=2, power=0.5,
                                    phase_deg=90, plot_waveform=True))

Use a shared waveform ID or leave all drives on ``"auto"``. At positive
frequencies, a drive scales its own sheet by
:math:`A\exp(i\phi-2\pi i f\tau)`, with :math:`A` from ``amplitude`` or
the square root of ``power``, phase from ``phase_deg`` and delay from
``delay_s``. A delay changes the phase slope across a band. Choose the
time window to contain the delayed signal and its response. The padded
inverse transform discards samples outside that window. A requested PNG
shows the individual drive and its DFT. For simultaneous drives, filenames
include both the port and mode numbers.

.. _dgtd-modal-output:

Scattering coefficients and power
=================================

Read the arrays under ``eigenmode_ports/portN``. Each row corresponds to a
requested mode and each column to a frequency.

* For one isolated incident channel :math:`j`, ``S`` contains
  :math:`b_i/a_j` for every measured channel :math:`i`. The same values
  and validity flags are in ``<output>_sparameters.csv``.
* For simultaneous drives, ``active_S`` contains :math:`b_i/a_i` on
  each excited channel. ``active_S_driven`` marks those rows. Undriven
  rows contain NaN. See also ``<output>_active_sparameters.csv``. Separate
  single-drive cases are needed to identify all columns of a network.
  An additional active dipole, plane wave or terminal in the same
  region, on the Yee host or on another subgrid also makes the port
  response a simultaneous-drive measurement. Passive loads and sources
  with zero waveform amplitude or zero study scale leave the isolated
  column available.
* Inspect ``coefficient_valid_S`` or ``coefficient_valid_active_S`` before
  using a ratio. Interpret its squared magnitude as a power fraction only
  where ``power_wave_valid_S`` or ``power_wave_valid_active_S`` is true.
  The raw complex ``incident`` and
  ``outgoing`` spectra remain available on every channel.
* For antenna normalisation, incident power uses the driven modes only.
  Accepted power includes all propagating channels and their cross terms.
  The ``power_basis_valid`` mask separates transporting modes from
  evanescent diagnostics. Check ``power_matrix_valid`` before using
  ``power_matrix`` and ``electric_cross_power_matrix``. A failed
  verification on a transporting channel invalidates that power calculation.

In the WR-90 example, ``S[0]`` measures reflection
from incident mode 2 into mode 1, and ``S[1]`` measures reflection into mode 2.
Excite one port and one mode per run to build successive network columns.
Read ``beta_rad_per_m`` for phase and attenuation, ``tracking_overlap`` for
branch continuity, and ``coefficient_valid_S`` before interpreting a complex
ratio.

A propagating mode can carry both real and reactive power. Even in a
lossless guide, two nonorthogonal polarisations can have complex cross
power. In either case, ``power_wave_valid_S`` can be false while the
full power matrix still gives a valid net flux. For
:ref:`gain and efficiency <dgtd-ntff-power>`, check ``gain_valid`` and
``realized_gain_valid`` in the far-field group's ``port_power`` data.

The ``mode_impedance`` array reports the transverse field impedance in ohms.
For a two-conductor TEM mode, ``line_impedance`` gives the circuit impedance
used to renormalise coaxial reflection to a specified reference such as 50 Ω.

.. _dgtd-open-verification:

Checking modal convergence and open guides
==========================================

Use ``EigenmodePort(..., verification="full")`` to repeat each modal
solve after bisecting each line segment or splitting each triangle into
four mapped children. The solver checks the original fields against the
refined basis using the physical mass matrix. For repeated roots the
check compares the subspaces. This verification leaves the time-domain
mesh and the launched profiles unchanged.

For a bound mode of an open dielectric guide, choose an interior aperture
across the guide and set ``open_aperture=True``. The solver checks the
finite window with temporary PEC truncation in the modal problem. It
also solves on two concentric windows of 1.25 and 1.5 times the width
in each transverse direction. Keep the largest window outside the PML
and inside the domain. Native CAD inserts the cuts. An imported mesh
must already have conforming partitions. The volume mesh has no wall
on the artificial rim. Supply a suitable domain termination and, if
needed, a separate ``launch_offset``. Keep ``matched=False`` on an open
aperture. This procedure tests transverse confinement of
bound modes. It cannot recover radiation continua or leaky resonances.

In the simulation or mode-field file, ``verification/passed`` is ordered by
frequency and then requested mode. Inspect ``mesh_overlap``,
``mesh_beta_drift`` and the corresponding ``padding_25_`` and
``padding_50_`` datasets for failed checks. Drift is
:math:`|\Delta\beta|/\max(|\beta|, k_0)`. For a group of modes, the trial solve must recover
the same multiplicity. The solver checks the worst drift after matching
the complex propagation constants and the relative change in the
propagation operator on aligned subspaces. The larger value is reported.
Together these checks distinguish a change of basis from a split pair of
roots. The edge fraction measures how much of the squared field norm lies
on the outermost elements. The solver reports the larger of the electric
and magnetic fractions. Adjust ``verification_overlap``, ``beta_drift_tolerance`` and
``edge_fraction_max`` via ``tracking_config``. Failed checks clear the
power validity mask. Verification solves count towards ``max_solves``.

Inspecting the aperture fields
------------------------------

Add this request and run with ``geometry_only=True`` to inspect the
modes on the triangulated aperture.

.. code-block:: python

   region.add(g.EigenmodeFieldOutput(filename="feed", ports=(1,)))

In ``feed.modes.h5``,
``ports/1/vertices`` and ``triangles`` define the corner mesh, and ``barycentric``
locates the samples on the reference triangle. For quadratic and cubic
geometry, ``sample_coordinates`` gives the mapped Cartesian locations in
metres, indexed by triangle, local sample and coordinate. The arrays
``geometry_nodes`` and ``geometry_barycentric`` record the physical geometry
nodes and their reference positions. Each ``fields/Ex/values`` array
is indexed by frequency, mode, triangle and local sample. The other
Cartesian components use the same layout.

Both the field file and the simulation output record ``CrossSectionFEMOrder``
and ``CrossSectionGeometryOrder`` at the port. The ``modal_basis`` subgroup
stores the candidate modes at each
output frequency, including partners needed for a single requested channel.
``native_beta_rad_per_m`` contains the propagation constants and
``native_from_channel`` maps channel amplitudes to native mode amplitudes.
When ``channel_is_eigenmode`` is false, a channel uses several propagation
constants. Use this transform and the native roots for phase translation.
The datasets ``aperture_symmetry_group`` and ``mesh_symmetry_group``
give the finite group at each frequency. ``mirror_point_m`` and
``mirror_angle_rad`` specify the selected line in the transverse coordinates
(y,z), (z,x) or (x,y) for an x-, y- or z-normal port. The angle is measured
from the first axis towards the second. The point and angle are NaN when
the group has no mirror. For each channel, ``mirror_parity`` is +1 for even,
−1 for odd, and 0 for an unverified or inapplicable label.
For Cn, ``angular_index`` gives :math:`m` in the eigenvalue
:math:`\exp(2\pi i m/n)` of the positive rotation acting on a field. For Cnv
it gives the smaller of :math:`m` and :math:`n-m`. A value of −1 denotes an unverified or inapplicable rotational label.
Explicit ``mode_polarizations`` retain their requested orientation and may
combine channels of opposite parity.

The usual ``beta_rad_per_m`` dataset lists the native roots at the selected
indices. Check ``span_overlap``, ``individual_overlap``, ``native_residual``
and the power validity flags before interpreting a closely spaced pair.

.. _dgtd-multiport:

Multiport and array studies
===========================

For ``EigenmodeStudy``, keep the excitation and all eigenmode ports on
one grid. Any subgrid can own them. The other subgrids may contain passive
scatterers and receivers.

See :ref:`study-dgtd` for measured excitation files, dipole scans,
plane-wave sweeps, terminal source switching and voltage-port studies.

For a two-feed antenna, define both ``EigenmodePort`` objects on the same
domain and add one ``EigenmodeExcitation``. Pass that excitation to an
``EigenmodeStudy``. Each case drives one port and records all outgoing and
incident waves. At each frequency the study solves :math:`S A=B`, where
the columns of :math:`A` and :math:`B` contain those measured waves.
Use a common frequency list for the ports and the far-field transform.

.. code-block:: python

   # The domain already contains ports 1 and 2 and a far-field cut "ff/cut".
   drive = g.EigenmodeExcitation(port=1, mode=1, waveform="auto")
   domain.add(drive)
   cases = [g.StudyCase(f"drive{p}", [g.ObjectState(drive, port=p, mode=1)])
            for p in (1, 2)]
   state = g.ArrayState("quadrature", [g.ModalWeight(1, 1),
                                       g.ModalWeight(2, 1, phase_deg=90)])
   book = g.ArrayCodebook([state], embedded_far_fields=[g.EmbeddedFarFieldSpec("ff", "cut")])
   study = g.EigenmodeStudy(cases, codebook=book)
   g.run(scenes=[scene], study=study, outputfile="array")
   response = study.result.evaluate_array_state(state)
   print(response.frequency[response.valid], response.active_reflection[response.valid])

Include one case for each declared port and mode. The aggregate file
``array_study.h5`` stores the complex matrix as ``S[frequency, output, input]``.
The power-wave validity masks identify usable bins. The embedded complex
fields retain their relative phases, so another set of scan weights can be
evaluated from the same study.

See :ref:`dgtd-mode-theory` for modal projection and tracking.

Worked examples
===============

The :ref:`WR-90 horn <dgtd-horn>` launches the fundamental mode.
Use its reflection spectrum to check the feed before interpreting
:ref:`directivity <dgtd-ntff-antenna>`.

The :ref:`monopole <dgtd-antenna>` uses a reference plane 6 mm below the ground disk.
The fundamental coaxial mode is transverse electromagnetic (TEM). Both
fields lie in the cross section. Integrating the electric field from pin
to shield gives the voltage. The voltage and modal power determine the
characteristic impedance of the line.

The following excerpt uses the monopole script’s ``point`` helper and
its own waveform. ``EigenmodeBand`` specifies the analysis frequencies.
The aperture extends just beyond the 4.6 mm bore radius to include every
rim triangle. ``direction="+"`` points along :math:`+z` toward the
antenna. ``EigenmodeExcitation`` launches mode 1 of port 1.

.. literalinclude:: ../../examples/dgtd/coaxial_monopole/monopole.py
   :language: python
   :start-at: frequencies = tuple
   :end-at: EigenmodeExcitation(
   :dedent: 4

The script sets ``PORT_Z_MM = -6`` and ends the coax bore and pin at
the reference plane. With ``matched=True`` the port continues that section,
places the source in the extension and terminates the far end in a PML.
Native CAD inserts the reference cut before meshing. An imported mesh
must already contain the cut. The :ref:`archived comparisons <dgtd-results>` used
a physically meshed feed extension and a dedicated absorber.

The script requests seven output frequencies from 3 to 6 GHz within a
band that extends to 18 GHz. Its mesh targets the 3–6 GHz comparison.
For a higher band, check the source spectrum, mesh resolution and the
number of propagating modes.

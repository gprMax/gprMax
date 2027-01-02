*********************************
Near-field to far-field transform
*********************************

A near-field to far-field (NTFF) transform computes fields outside the
mesh from the fields on an enclosing surface. For antenna patterns,
enclose the antenna and its feeds. For scattering, put the observation
surface outside the :ref:`TF/SF box <dgtd-scattered-plane-wave>` so it
samples the scattered field. In 2D use a :ref:`closed contour <dgtd-ntff-2d>`.

.. contents:: On this page
   :local:
   :depth: 1

.. _dgtd-ntff-surface:

Placing the observation surface
===============================

Add ``NTFFSurface`` to the grid that will sample the fields.
In the :ref:`coax-fed monopole <dgtd-antenna>` the ground disk is
centred at (48, 48, 48) mm. Use this point as the phase origin.
The two corners below are global coordinates in metres.

.. code-block:: python

   region.add(g.NTFFSurface(p1=(0.030,) * 3, p2=(0.066,) * 3,
                            origin=(0.048,) * 3, id="box"))

Keep the surface in a homogeneous, lossless region between the antenna
and the PML. Enclose all scatterers, material contrasts and active
sources, including driven network terminals. Check the entire source
path for a scan. For a stratified exterior see :ref:`dgtd-ntff-layers`.

In 3D each active rectangle must coincide with interior triangle faces.
With native solids or STEP geometry, the mesher fits the rectangles.
For imported Gmsh geometry, partition the air at the observation box
before meshing. If triangles are missing, the error identifies the
face and its covered area.

In the monopole model the half-width of 18 mm leaves 3 mm to the
inner PML edge. A vacuum box of half-width 20 mm partitions the mesh
so that the tetrahedra on both sides of the observation surface
remain clear of the absorber.

.. _dgtd-ntff-subgrid:

Choosing the grid in a coupled simulation
-----------------------------------------

For a measurement on the Yee host, enclose the entire subgrid and
leave the coupling boundary clear. For a measurement on the subgrid,
fit the surface wholly inside the DG mesh. Keep the adjacent elements
on both sides clear of ports, walls, absorbers and the coupling boundary.

An ``NTFFSurface`` inside a subgrid follows paired interior faces in
3D or edges in 2D. The subgrid uses a **centred trace**. It averages the
electric and magnetic fields on the two elements at each matched node
and uses these averages to form equivalent currents. Both traces are
sampled together once per Yee time step, including with local time
stepping. The frequency group records ``trace="centered"``. For KSIR,
both normal derivatives use the same outward box normal before averaging.

Standalone DGTD uses an upwind trace. See :ref:`dgtd-ntff-flux` for
the equivalent surface currents. Compare the :ref:`standalone sphere
<dgtd-sphere>` with the :ref:`host measurement <dgtd-sphere-coupled>`
for the two placements.

.. _dgtd-ntff-frequency:

Frequency-domain transform
==========================

Use the surface ID to select the box and give the transform a unique
ID. The monopole model samples three frequencies. Each angular cut
can reuse the same transform.

.. code-block:: python

   region.add(g.NTFFFrequencyTransform("box", "ff", (3e9, 4.5e9, 6e9),
                                       save_surface_dft=False))

Use distinct frequencies in Hz up to the temporal Nyquist limit. Set
``save_surface_dft=True`` if you plan to :ref:`change the angular grid
after the run <dgtd-ntff-saved>`. More directions at the same frequencies
do not require another surface transform.

.. _dgtd-ntff-cuts:

Angular sampling and polarization
---------------------------------

``NTFFFarField`` samples pairs of angles in degrees. The polar
angle :math:`\theta` runs from +z towards −z. The azimuth ``phi`` runs from +x
towards +y. For example, the following request samples the xz plane
at 5° intervals and records both transverse electric components.

.. code-block:: python

   import numpy as np

   theta = np.arange(0, 181, 5)
   region.add(g.NTFFFarField(id="cut", transform_id="ff", theta=theta,
                             phi=np.zeros(37),
                             outputs=("directivity_dbi", "Etheta", "Ephi")))

To request a second cut at :math:`\phi=90^\circ` from the same surface
transform, add a second far-field object with its own ID. Both cuts then
use the same phase origin and frequency samples.

.. code-block:: python

   region.add(g.NTFFFarField(id="cut_yz", transform_id="ff", theta=theta,
                             phi=np.full(theta.shape, 90.0), outputs=("Etheta", "Ephi")))

Use ``NTFFFarFieldArray`` for every combination of polar angle and
azimuth on a regular grid. In standalone DGTD, read the first cut
under ``ntff/box/frequency/ff/far_field/cut/fields``. The axes are
frequency and direction. For one subgrid prefix the path with ``dgtd/``.
For several subgrids use ``dgtd/<id>/``.

.. _dgtd-ntff-time:

Time-domain fields and finite-distance receivers
================================================

Use ``NTFFTimeFarField`` for a range-normalised waveform. Use a
Kirchhoff surface integral (KSIR) receiver for the field at a finite
distance, including propagation delay and spreading. Both require
a 3D mesh.

This separate example uses a source near the origin of ``domain``
in a homogeneous background. Coordinates are global metres. The finite-distance receiver
can be beyond the simulation mesh.

.. code-block:: python

   domain.add(g.NTFFSurface((-0.02,) * 3, (0.02,) * 3, "box"))
   domain.add(g.NTFFTimeFarField(65, 0, "box", id="pulse"))
   domain.add(g.KSIRFrequencyTransform("box", "scan", [3e9, 4e9],
                                       save_surface_dft=True))
   domain.add(g.KSIRFrequencyRx((0.12, 0, 0), "scan", outputs=["Ez"]))
   domain.add(g.KSIRTimeRx((0.12, 0, 0), "box", outputs=["Ez"],
                            time_origin="first_arrival"))
   domain.add(g.KSIRFarField(65, 0, "scan", id="cut", outputs=["Etheta"]))

Allow time for the pulse to cross the box and
for internal reflections to decay. Check ``terminal_decay_ok`` before
interpreting the final samples.

Place every receiver strictly outside a closed box. For points very close
to a face, check convergence under mesh refinement because the Green
function varies rapidly. Use ``KSIRFrequencyRxArray`` and
``KSIRTimeRxArray`` for Cartesian samples or ``KSIRFrequencyRxSpherical``
and ``KSIRTimeRxSpherical`` for radius and angles relative to the box
origin. Finite-distance outputs keep the physical spreading and delay.

Under ``ntff/box`` the example writes ``time_far_field/pulse``,
``time/rx1``, ``frequency/scan/receivers/rx1`` and
``frequency/scan/far_field/cut``. Each contains a ``fields`` group.
Time series use receiver or direction as the first dimension and time as
the second. Add each receiver's ``time_origins`` offset to ``times``
when using ``first_arrival``. Frequency results have shape
``(frequency, point)`` or ``(frequency, direction)``. Prefix paths
with ``dgtd/`` for a DG region coupled to a Yee host.

.. _dgtd-ksir-jump:

Checking the surface derivatives
--------------------------------

KSIR uses the arithmetic mean of each
field and the mean of its two normal derivatives. The solver
differentiates each element polynomial separately and uses the same
outward box normal on both sides, including on curved elements. The
frequency group reports ``normal_derivative_jump_rms``, the area-weighted
root mean square of the difference for each frequency and field
component. With ``save_surface_dft=True``, inspect
``surface_dft/normal_derivative_jump`` for the signed difference at every
quadrature point. Large jumps indicate where to check mesh convergence.

.. _dgtd-ntff-antenna:

Antenna radiation
=================

Radiated power and directivity
------------------------------

For 3D directivity or efficiency requests, the far-field group includes
``radiated_power``, ``maximum_directivity``, ``maximum_directivity_dbi`` and
the corresponding ``maximum_directivity_theta`` and
``maximum_directivity_phi`` angles in degrees. As in FDTD, the peak at
each frequency includes the spherical quadrature and the directions in
that request. A peak can lie outside the plotted cut. Only the quadrature
contributes to radiated power. Its orders and the enclosure radius are
stored as attributes. A zero-power pattern has no defined peak or angles.

.. _dgtd-ntff-power:

Gain and efficiency
-------------------

For gain or efficiency, associate every measured port, including passive
loads, with ``NTFFAntennaPorts`` or ``KSIRAntennaPorts`` and use a rectangular
window. Use one ``NetworkPort`` per excited network terminal. Exclude
additional dipoles, plane waves and external drives from this calculation.
Raw far fields and directivity can be requested independently.

In a coupled model, all associated ports must belong to the measuring
grid. For a measurement on a subgrid, the host and other subgrids must
have no active drives. The :ref:`WR-90 horn <dgtd-horn>` illustrates
how to read the principal-plane directivity.

The far-field group's ``port_power`` arrays identify each port and give
its incident and signed accepted powers at the transform frequencies.
A passive load can absorb power and thus contribute negative accepted
power. Only active feeds contribute external incident power. Inspect
``mesh_valid``, ``terminal_valid`` and ``source_valid`` before comparing
``gain_valid`` and ``realized_gain_valid``. The incident reference includes
the peak of each driven terminal's stored spectrum, even for a single
requested frequency. When a gated or subcycled feed stores
``Vgenerator_applied``, the antenna and absorption calculations use
the fine time steps in that history to include pulses between output samples.

For a waveguide feed, DGTD evaluates the real Poynting flux from the
total electric and magnetic fields. This retains interference between
incident and reflected waves and cross terms between modes. In a
two-port antenna driven at port 1, power that leaves through port 2
reduces the net accepted power. Port 2 needs no separate excitation
to measure the gain for this drive.

DGTD checks spatial resolution at each requested frequency, including
those between FFT bins. A false ``mesh_valid`` flag calls for a mesh
convergence check. Gain and realised gain remain available wherever
their power references are valid. A terminal with
``spectrum_limit="nyquist"`` skips the gain resolution check and
retains the sampling diagnostic in its own FFT. A near-zero
net accepted power can invalidate gain while realised gain remains defined.

Checking the power balance
--------------------------

With ``save_surface_dft=True`` on a closed homogeneous box, the frequency
group stores ``net_surface_power`` in W s². This is the integral of the
real outward Poynting flux from the sampled field phasors, including
their common pulse-transform scale. The far-field group reports
``radiated_minus_surface_power`` when it integrates the pattern, and
``port_power/surface_minus_accepted_power`` when it computes gain or
efficiency. On a lossless antenna these differences help locate a
power imbalance. Test longer records and mesh refinement. In a lossy
antenna the region inside the box can absorb part of the accepted power.

.. _dgtd-rcs:

Scattering
==========

To measure radar cross section (RCS), excite the model with one active
plane wave in a homogeneous, lossless, isotropic background. For both time and frequency observations,
enclose all active injection faces and all physical scatterers, including
conducting sheets and the faces of excluded PEC, PMC and impedance
solids. Keep the integration elements clear of the domain PML and any
port backing PML. In a coupled model, disable all other drives on the
host and subgrids. Passive probes can stay in place.

Bistatic and monostatic RCS
---------------------------

For bistatic RCS, vary the observation direction at fixed incidence.
For monostatic RCS, observe back towards the transmitter. For example,
a wave propagating along +x returns towards −x at ``theta=90`` and
``phi=180``.

These three requests continue the :ref:`oblique plane-wave example
<dgtd-scattered-plane-wave>`. They sample three directions at two
frequencies. The injection faces lie at 45 and 117 mm, inside the
observation faces at 30 and 132 mm.

.. code-block:: python

   region.add(g.NTFFSurface(p1=(0.030,) * 3, p2=(0.132,) * 3, id="scatter"))
   region.add(g.NTFFFrequencyTransform(surface_id="scatter", id="band",
                                        frequencies=[3e9, 4e9]))
   region.add(g.NTFFFarField(transform_id="band", id="cut", theta=[40, 70, 100],
                             phi=[35, 35, 35], outputs=["rcs", "Etheta", "Ephi"]))

Read ``ntff/scatter/frequency/band/far_field/cut/fields/rcs`` in
square metres. The reference spectrum is the incident field at the
centre of the TF/SF box, transformed with the same time window as the
surface fields. See :ref:`dgtd-rcs-theory` for the normalisation.

A wave with zero amplitude or zero study scale retains its declaration
index and is skipped when selecting the incident reference. A layered
or dispersive illumination profile permits raw fields on a suitable
exterior surface. It has no single homogeneous reference wave for RCS.
Symmetry-completed surfaces also lack an RCS reference. Their
``rcs_valid`` entries are false when present.

.. _dgtd-rcs-validity:

Incident spectrum and polarization
----------------------------------

Read the Boolean array ``rcs_valid`` in the transform group before plotting.
The default incident spectral power floor is −40 dB relative to the peak
over the sampled source record. Set ``rcs_incident_floor_db`` on
``NTFFFrequencyTransform`` or ``KSIRFrequencyTransform`` to override the
``DGTDSolver`` value for one transform. For example, use
``rcs_incident_floor_db=-30`` to accept incident power at or above 0.1%
of the peak. A request for a single weak frequency uses
the same full-band reference. Invalid RCS values are NaN. The transform
also records ``incident_relative_power_db``. Each RCS far-field group holds
``rcs_co`` and ``rcs_cross`` in square metres. The co-polar axis is the
incident electric polarisation projected into the observation plane. Along
the incident electric axis, the incident magnetic polarisation fixes the
cross-polar axis. The two components sum to total RCS.

The incident mask measures illumination bandwidth. To measure numerical
scattering at a deep null, repeat the run with the target replaced by the
background material and compare both polarisations at the same angles.
Run the :ref:`sphere example <dgtd-sphere>` with ``--empty``. It records
the maximum residual RCS in each cut pair for every valid frequency.

.. _dgtd-ntff-2d:

Scattering width in two dimensions
----------------------------------

Use a closed contour in a homogeneous, lossless region away from the
absorber. The observation contour must strictly enclose every active
:ref:`TF/SF contour <dgtd-plane-wave-2d>`. The surface DFT and its
incident reference use the same synchronised output times.

For a single incident wave use ``NTFFFarField`` with
``outputs=("scattering_width",)`` and in-plane observation directions.
The resulting ``fields/scattering_width`` is in metres. In a coupled
model, the host and all other subgrids must have no additional active
drives. For a transmitting line source, use field components instead
and keep the source strictly inside the observation contour.
Set ``rcs_incident_floor_db`` on ``NTFFFrequencyTransform`` to override the
solver's incident power threshold for this contour. The default is −40 dB
relative to the full-band peak. Read ``scattering_width_valid`` to identify
usable frequencies. Weaker bins contain ``NaN``.
With ``save_surface_dft=True``, the frequency group also reports
``net_surface_power``, the outward spectral flux through the contour
per metre along the invariant axis, in W s²/m.

.. _dgtd-ntff-layers:

Layered backgrounds
===================

The material on the box and outside it must follow the declared stack.
A face may cross a layer interface. Avoid placing a face along an
interface. The example assumes a surface with ID ``box``.

Specify layers from the positive to the negative end of the chosen axis.
For an air region over a dielectric called ``soil``, a mesh interface at
``z=0`` and a box straddling the interface, use the following declarations.

.. code-block:: python

   domain.add(g.NTFFLayeredBackground("ground", "z", ["free_space", "soil"], [0.0]))
   domain.add(g.NTFFLayeredFrequencyTransform("box", "pattern", "ground", [3e9]))
   domain.add(g.NTFFFarField([20, 160], 0, "pattern",
                              outputs=["Etheta", "exterior_power", "exterior_maximum"]))
   domain.add(g.NTFFLayeredTimeTransform("box", "transient", "ground"))
   domain.add(g.NTFFLayeredTimeFarField(20, 0, "transient", id="up"))

Use positive frequencies, isotropic material IDs and lossless observation
half-spaces. Finite layers can include loss or dispersion in frequency
transforms. Both sides of each triangle must lie in the same local
layer. The upwind current uses its complex impedance at each frequency.
The direct time transform requires a lossless nondispersive
stack and propagating paths. Its ``impulse_tolerance`` and
``max_impulses`` bound the internal reflection calculation. Avoid exact
grazing directions. A single terminal ``"pec"`` can close either end of
the stack. Only a surface face coincident with that termination can be
omitted. Observe on the open side. Two-sided power, efficiency and maxima
require two open half-spaces. The ``exterior_regions`` summaries use
the total radiated power for directivity. RCS requires a homogeneous
incident background.

.. _dgtd-ntff-symmetry:

Symmetry and open surfaces
==========================

In a standalone 3D model, declare each physical reflection plane on
the outer domain face. For instance, if the simulated region begins at
``x=0``, the following box represents an antenna with PMC symmetry.

.. code-block:: python

   domain.add(g.SymmetryBoundary(face="x0", type="pmc"))
   domain.add(g.NTFFSurface((0, -0.02, -0.02), (0.03, 0.02, 0.02), "half"))
   domain.add(g.NTFFFrequencyTransform("half", "full", [3e9]))

The symmetry face replaces the PML there. For imported meshes, label
the planar boundary with the same PEC or PMC condition. At most one
reflection plane per coordinate axis is allowed. Choose the source and
geometry for the required field parity. For a PEC reflection the normal
electric and tangential magnetic components are even. A PMC reflection
reverses those parities.

The solver automatically completes any NTFF box touching the declared
plane. Leave ``omit_faces`` empty. This example extends the effective box
to ``x=-0.03``, with its default origin at ``x=0``. Place finite-distance
receivers outside that completed box. Saved surface DFTs include all
images and the transform records ``symmetry_image_count``. A full-pattern
gain calculation counts a copy of each reduced-domain port in every image.
RCS normalisation needs a full model. For a layered transform, use
reflection planes perpendicular to the material interfaces.

Omitting a face
---------------

An equivalent-current frequency transform with an explicitly omitted
face warns about incomplete radiation data. An external feed must lie
beyond an omitted face and fit within its transverse bounds. Keep the entire
line support or named gap on the same side of the opening. Symmetry images and a specified terminating
PEC plane provide their own closure.

.. _dgtd-ntff-saved:

Reusing saved surface fields
============================

With ``save_surface_dft=True``, choose new directions or a new phase
origin after a run. Frequencies are fixed by the saved transform.
For a coupled simulation with a single DG region, pass ``"dgtd/ntff/scan"``.
With multiple regions, include the region ID, for example
``"dgtd/right/ntff/scan"``. Use ``origin`` to specify the phase
origin in metres.

.. code-block:: python

   result = g.evaluate_saved_surface_dft("run.h5", "scan", [15, 45], [0, 90])
   ez = result.range_normalized_fields["Ez"]  # two frequencies, four directions

The result contains Cartesian E and H for the Cartesian product of the
angles in degrees. A 3D equivalent-current, KSIR or layered transform uses
the range factor :math:`r\exp(+j k r)` with the observation wave number.
The 2D cylindrical transform uses :math:`\sqrt{r}\exp(+j k r)` and
requires directions in the active plane.

The :ref:`coax-fed monopole <dgtd-antenna>` shows the frequency
transform and pattern cuts in a complete model. See the
:ref:`NTFF argument tables <dgtd-args-ntff>` for the supported outputs.

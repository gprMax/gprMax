***********************
Receivers and snapshots
***********************

Use ``Rx`` or ``RxArray`` to record time histories. A ``Snapshot``
samples a spatial region at one time. For spectra inside a volume
see :doc:`DGTD_frequency_monitors`. For antenna patterns and scattering
see :doc:`DGTD_NTFF`.

.. contents:: On this page
   :local:
   :depth: 1

.. _dgtd-receivers:

Placing receivers and snapshots
===============================

Give probe positions in global metres. The following example uses
a single receiver, a line of receivers and a snapshot near a feed.
Here ``domain`` is the region containing the probes.

.. code-block:: python

   domain.add(g.Rx(p1=(0.002, 0, -0.004), id="feed", outputs=["Ex", "Hy"]))
   domain.add(g.RxArray(p1=(0.002, 0, -0.004), p2=(0.004, 0, -0.004),
                        dl=(0.0005, 0, 0)))
   domain.add(g.Snapshot(p1=(-0.005, -0.005, -0.005), p2=(0.005, 0.005, 0.005),
                         dl=(0.0005,) * 3, time=0.5e-9, filename="feed_fields",
                         outputs=["Ex", "Ez"], fileext=".vtkhdf"))

An ``RxArray`` records all six field components at regularly spaced points.
With a standalone ``Discretisation``, zero spacing on a varying axis
selects one reference cell. Otherwise specify a positive spacing there.
Receiver histories appear under ``rxs/rx1``, ``rxs/rx2`` and subsequent
groups. As on the Yee grid, individual ``Rx`` commands come first,
followed by ``RxArray`` commands. Within an array z varies fastest.
See :ref:`receiver-numbering` for the zero-based ``BuildIndex`` and
the ``ReceiverLayout`` used to match repeated names across runs.
Check ``InPML`` before interpreting a field inside an absorbing layer.
The ``Units`` attribute gives V/m, A/m or A. DGTD records electric
fields, magnetic fields and loop currents at the same sample times.

A snapshot samples the centres of the complete output cells that fit
between its bounds at the requested spacing. Values inside metal cutouts
or outside the physical mesh are NaN. DGTD writes the same ``time`` and
``magnetic_time`` to HDF5. A coupled DGTD snapshot uses the host output
interval even when the DG integration step is shorter.
Open the VTKHDF file from the run's ``_snaps`` directory in
ParaView, or select ``fileext=".h5"`` to read component arrays with h5py.

Shared points and reciprocity
-----------------------------

The default ``receiver_trace="lowest"`` samples the lowest-numbered
element at a shared face, edge or vertex. For a reciprocity check
with this default, place both the source and the receiver strictly
inside elements. At a shared location the dipole splits its load
among the neighbours, while the default receiver samples only one.

To use the same spatial weights when exchanging a dipole and a probe,
set ``receiver_trace="average"`` on the region's solver.

.. code-block:: python

    region.add(g.DGTDSolver(field_order=3, receiver_trace="average"))

This setting applies to ``Rx`` and ``RxArray`` on 2D and 3D DGTD meshes.
It takes the arithmetic mean of the field traces from all containing
triangles or tetrahedra.
At a shared point, averaging requires a homogeneous interior. The solver
rejects a shared location on a material jump, wall, domain boundary or
PML element. Snapshots and probes on the Yee grid keep their existing
sampling conventions.

Place one probe on each side of a material interface to resolve
the two traces. A receiver on the Yee host uses the host sampling
convention.

Standalone scans
================

Use ``SrcSteps`` and ``RxSteps`` to move a transmitter and receivers
between shots. See :ref:`dgtd-pipe` for a nine-position B-scan.

The initial shot uses the declared points. Each successive shot adds one
increment to the previous positions. ``SrcSteps`` translates the dipoles,
while ``RxSteps`` translates every ``Rx`` and both ends of each ``RxArray``.
Omit either step to leave those objects fixed. A standalone scan uses
the exact displacement in metres. The step is independent of the local
element size. Fixed geometry reuses the mesh and updates the
source and receiver interpolation for each shot.

.. _dgtd-shot-data:

Reading each shot
-----------------

In 3D, the HDF5 group ``/dgtd/point_sources/src1`` records ``Position``,
``component``, ``waveform``, ``start``, ``stop``, ``normalization`` and
``units``. Its ``elements`` dataset lists the zero-based tetrahedron
indices. Subsequent dipoles use ``src2``, ``src3`` and so on.
Standalone receiver histories are under ``/rxs``. A coupled model writes
host probes to ``/rxs`` and subgrid probes to ``/dgtd/rxs`` for one subgrid
or ``/dgtd/<id>/rxs`` for :ref:`multiple subgrids <dgtd-multiple-subgrids>`.
Each DG receiver group records ``ReceiverTrace`` as ``lowest`` or
``average``. Trace merging requires the same convention across shots.

When comparing mesh-only and joint refinement, check the
:ref:`refinement report <dgtd-hp-report>` before subtracting traces.
The ``mesh_refinement`` group records the reference mesh and clocks.
For an accepted joint trial, ``hp/orders`` lists the local field degree
in final mesh order and ``hp/protected`` marks cells held at the ceiling.
Use the component dataset's ``SampleInterval`` and ``TimeSampleOffset``
in seconds. Coupled DG probes record both electric and magnetic fields
on the host output clock, even when the solver takes multiple internal
steps between samples.
For a B-scan, see :ref:`dgtd-bscan-merge`.

.. _dgtd-subgrid-output:

Measurements on a Yee host and subgrid
======================================

A host receiver writes to ``/rxs/rx1``. A receiver declared on a single
subgrid writes to ``/dgtd/rxs/rx1``. Both sample at the host interval.
Read the individual dataset's ``SampleInterval`` and ``TimeSampleOffset``
when comparing traces. See :ref:`dgtd-coupled-scan` for both receivers
in one model.

Add ``Rx``, ``RxArray`` or ``Snapshot`` to the subgrid to sample its
element polynomials. Place probes on either side of a discontinuity to
resolve both traces.

**Find a snapshot.** With ``outputfile="scan"``, the host writes
``scan_snaps/field.h5`` for a snapshot named ``field``. A subgrid with
``id="near"`` writes ``scan_snaps/near/field.h5``. The same directory
rule applies to triangular and tetrahedral subgrids and to VTKHDF.
Each snapshot uses its filename's basename in the assigned directory.

For port data, see :ref:`dgtd-terminal-output` and :ref:`dgtd-modal-output`.
For an observation surface inside a subgrid see :ref:`dgtd-ntff-subgrid`.

.. _dgtd-coupling-output:

Coupling diagnostics
--------------------

In the :ref:`two-target example <dgtd-targets>` the ``/dgtd`` attributes
``coupling`` and ``time_integrator`` read ``"dgtd_subgrid"`` and
``"lts-verlet"``. The file's ``dt`` gives the Yee step. On ``/dgtd`` both
``dt`` and ``integration_dt`` give the fine DG step. The interface records
``interior_flux="centered"``, ``interface_flux="alternating"``,
``interface_time="symmetric"`` and ``yee_trace="linear"`` for TM.
TE uses ``"constant"``. In 3D the trace is ``"whitney"`` or
``"transverse-whitney"`` depending on the selected matching profile.

The ``/dgtd`` attributes ``yee_electric_loss_rate`` and
``yee_magnetic_loss_rate`` give the interface damping rates in inverse seconds.
``yee_electric_poles`` gives the largest number of electric polarisation
poles on any shared edge. The material parameters appear in
``constitutive_axes_xyz``.

In the HDF5 output, ``/dgtd`` records the requested option in
``interface_matching_requested``, the actual profile in ``interface_matching``
and the selection reason in ``interface_matching_reason``. The attributes
``interface_matching_version``, ``interface_matching_rows`` and
``phase_correction`` identify the calibration, exterior width and phase
model (``"none"`` or ``"aperture"``). The one-cell reference has no
``yee_storage`` group.

For a matched interface, ``/dgtd/yee_storage`` contains the four-column
``rows`` array and the component-major indices, masses and exterior
fractions for each field (``E_ids``, ``E_mass``, ``E_fraction`` and their
``H`` counterparts). Both broadband options use
``yee_trace="transverse-whitney"`` and also record ``perimeter_rows``,
``edge_rows``, ``aperture``, ``transverse`` and ``edge_transverse``.
Conductive profiles are reported as ``"material-3"`` or ``"material-4"``.
They use the same trace type and record ``aperture`` and ``transverse``.
These names are output labels. Select them through ``"auto"``.

For ``"broadband-phase"``, the diagonal masses give the base term.
Each line in ``E_lines`` has a zero-based group index in ``E_groups``
and three coefficients in ``E_projection``. The blocks for each group are in
``E_additions``. The H arrays follow the same convention. The difference
weights are in ``phase_weights`` and the slope factors in ``aperture_slopes``.
See :ref:`dgtd-interface-matching-theory` for their definitions.

See :ref:`dgtd-empty-profile` for the measured residual and phase
error of each profile at two angles of incidence.

.. _dgtd-subgrid-surveys:

Scanning over a subgrid
-----------------------

.. _dgtd-scan:

Previewing the matching profile for a scan
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Moving a transmitter closer to a DGTD box can leave too few unaffected
Yee rows for a fitted interface. The default ``interface_matching="auto"``
chooses a profile independently for each shot. To check the entire
trajectory before solving, use ``geometry_fixed=True`` and
``geometry_only=True`` with two or more shots.

See the :ref:`coupled pipe survey <dgtd-subgrid-pipe>` for a complete run.

Holding the profile fixed
~~~~~~~~~~~~~~~~~~~~~~~~~

Choose ``interface_matching="auto-scan"`` when comparing shots that should
share one coupling stencil. The solver takes the widest eligible profile that fits every requested position.

The selection uses the host material, time step, polynomial order and
clearance checks for the relevant :ref:`3D <dgtd-interface-matching>` or
:ref:`2D <dgtd-2d-interface-matching>` solver. It also works for a
:ref:`layered interface <dgtd-layers>`. Each live position is checked
again before the mesh is reused. With ``"auto-scan"``, an intersection
with the mandatory one-cell exterior fails before any shot is solved.
Explicit profiles remain strict and never fall back. A multi-shot
common selection requires fixed geometry.

Reading the forecast and output
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a fixed-geometry scan, the geometry preview writes one forecast
per subgrid alongside the numbered mesh outputs. A single subgrid produces
``survey.dgtd.scan.json`` for the output stem ``survey``. With two subgrids named
``near`` and ``far``, read ``survey.dgtd.near.scan.json`` and
``survey.dgtd.far.scan.json``. Each forecast covers the requested shot
range, including a restart specified by ``i``. Shot numbers start at one.

* ``clear_rows`` counts the largest number of exterior rows that leave
  the nearest host source or terminal outside the expanded box. A
  source on the outer edge of a stencil conflicts with it. For a
  source offset along several axes, the largest axial separation from
  the box determines the clearance. The source index is in Yee cells.
* ``nearest_source`` identifies one limiting source. Both fields are
  ``null`` when the scene has no host point source or terminal. Only
  host electric and magnetic dipoles follow ``SrcSteps``. Absolute
  ``GPRStudy`` positions take precedence. Receivers and native DG
  drives do not occupy the Yee matching rows.
* ``profile`` and ``rows`` describe the profile that fits this shot under
  the requested policy before enforcing a common choice. ``reason``
  records material or time-step restrictions and obstacles encountered
  when trying wider stencils, including PMLs and fixed surfaces.
  ``selected_profile`` includes any common selection. A missing valid
  profile appears as ``null``.
* ``clearance_changes`` and ``profile_changes`` list shots that differ
  from their predecessor. ``limiting_shot`` identifies the first shot
  with minimum source clearance. ``common_profile`` is the widest
  eligible choice shared by all shots.

In each HDF5 file, open ``/dgtd`` for a single subgrid or ``/dgtd/<id>``
for :ref:`several subgrids <dgtd-multiple-subgrids>`. Inspect the attributes
``interface_matching_requested``, ``interface_matching`` and
``interface_matching_reason`` for the request, actual profile and
selection reason. Multi-shot ``"auto-scan"`` solves also record
``interface_matching_per_shot`` and ``interface_matching_limiting_shot``.
When a host source or terminal is present,
``interface_matching_nearest_source`` and ``interface_matching_clear_rows``
describe its position on that shot.

.. _dgtd-coupled-scan:

Coupled scan
^^^^^^^^^^^^

The coupled model uses the host scan increments, rounded to Yee cells.
The dipole below excites the field inside the DG subgrid. The second
probe measures the transmitted field on the main grid.

.. code-block:: python

   import gprMax as g

   scene = g.Scene()
   scene.add(g.Domain(p1=(0.12,) * 3))
   scene.add(g.Discretisation(p1=(0.005,) * 3))
   scene.add(g.PMLThickness(thickness=3))
   scene.add(g.TimeWindow(iterations=60))
   scene.add(g.Waveform(wave_type="ricker", amp=0.005, freq=6e9, id="pulse"))
   scene.add(g.SrcSteps((0.005, 0, 0)))
   region = g.SubGridDGTD((0.05,) * 3, (0.07,) * 3)
   region.add(g.DGTDMesh(preset="coarser", max_frequency=6e9, match_yee=True))
   region.add(g.HertzianDipole((0.055, 0.057, 0.058), "z", "pulse"))
   region.add(g.Rx((0.060, 0.063, 0.064), id="inner", outputs=["Ez"]))
   scene.add(region)
   scene.add(g.Rx((0.08, 0.06, 0.06), id="outer", outputs=["Ez"]))
   g.run(scenes=[scene], n=3, geometry_fixed=True, outputfile="scan")

See :ref:`dgtd-shot-data` for the receiver locations and time axis
recorded for each shot.

*********************************
Triangular DGTD in two dimensions
*********************************

A structure with uniform geometry, materials and excitation along one axis
can be simulated on its cross section. Use a standalone ``DGTDDomain``
or embed a ``SubGridDGTD`` in a two-dimensional Yee domain. Both use three
fields per interpolation node and numerical fluxes on the three edges of
each triangle. The Yee live layer belongs to the host grid only.

Selecting the plane
===================

Set the upper extent of the invariant axis to ``inf``. The standalone lower
corner is finite. Supply explicit bounds for both native and imported
planar models. A coupled patch extends from zero to ``inf`` on the same
axis as its host. Select the polarization once on the scene. A single
infinite extent defaults to TM. All finite DGTD bounds retain the 3D solver.

.. list-table:: Active components in the order stored in the standalone final field array
   :header-rows: 1

   * - Invariant axis
     - Coordinates in the plane
     - TM
     - TE
   * - x
     - y, z
     - Ex, Hy, Hz
     - Ey, Ez, Hx
   * - y
     - z, x
     - Ey, Hz, Hx
     - Ez, Ex, Hy
   * - z
     - x, y
     - Ez, Hx, Hy
     - Ex, Ey, Hz

Measure travel time between two probes
======================================

Run this script with gprMax and Gmsh installed. It launches a line
source in air at x = 30 mm. The probes are 10 and 30 mm from the
source. Each outer absorbing layer is 10 mm deep. The infinite upper
z coordinate selects the invariant direction. TM places the electric
field along that direction.

.. code-block:: python

   from math import inf
   import gprMax as g
   import h5py
   import numpy as np

   s = g.Scene()
   s.add(g.DGTDDomain(p1=(0.080, 0.060, inf)))
   s.add(g.DomainMode("TM"))
   s.add(g.TimeWindow(time=0.85e-9))
   s.add(g.DGTDMesh(max_frequency=16e9, geometry_order=1))
   s.add(g.PMLThickness(thickness_m=0.010))
   s.add(g.Waveform(wave_type="ricker", amp=1, freq=4e9, id="pulse"))
   s.add(g.HertzianDipole(p1=(0.030, 0.030, inf),
                          polarisation="z", waveform_id="pulse"))
   for x in (0.040, 0.060):
       s.add(g.Rx(p1=(x, 0.030, inf), outputs=["Ez"]))
   g.run(scenes=[s], outputfile="planar", hide_progress_bars=True)

   with h5py.File("planar.h5", "r") as out:
       for name in ("rx1", "rx2"):
           ez = out["rxs/" + name + "/Ez"]
           peak = np.argmax(np.abs(ez[:]))
           time = ez.attrs["TimeSampleOffset"] + peak * ez.attrs["SampleInterval"]
           print(name, "time of peak |Ez| (ps)", time * 1e12)

**Check the delay.** Light in air takes about 67 ps to travel the extra
20 mm. A CPU run placed the peaks near 363 and 431 ps. Use their
difference because the pulse has a nonzero time delay. Near fields
and the changing pulse shape can shift the maxima. For a precise
velocity estimate, compare phase or correlate the traces after
isolating the direct wave.

**Check the absorbing layer.** Extend the recording after the pulse
has passed. A steadily growing field in passive air is a warning sign.
Refine the mesh through the layer and compare the late trace before
using a long record. A stable short run alone cannot verify the
absorber.

**Try TE.** Change the mode to ``"TE"``, replace ``HertzianDipole``
with ``MagneticDipole`` and replace ``Ez`` with ``Hz`` in both the
receiver and the reader. This changes the source units and polarization.
Compare delays before comparing amplitudes.

A buried conductor beneath a soil interface
===========================================

The following model adds a conductive dielectric, a round PEC target,
curved geometry and a refinement pass. A disk in this plane is a
cylinder extending along the invariant direction.

.. code-block:: python

    from math import inf

    import gprMax as g

    scene = g.Scene()
    scene.add(g.DomainMode(mode="TM"))
    scene.add(g.TimeWindow(time=3e-9))
    scene.add(g.Material(id="soil", er=4, mr=1, se=0.01, sm=0))

    dg = g.DGTDDomain(p1=(0, 0, 0), p2=(0.36, 0.36, inf))
    dg.add(g.DGTDMesh(max_frequency=2e9, geometry_order=3))
    dg.add(g.DGTDSolver(field_order=3, mesh_refinement=True))
    dg.add(g.PMLThickness(thickness_m=0.045))
    dg.add(g.Box(p1=(0, 0, 0), p2=(0.36, 0.18, inf), material_id="soil"))
    dg.add(g.Cylinder(p1=(0.18, 0.105, 0), p2=(0.18, 0.105, inf),
                      r=0.02, material_id="pec"))
    dg.add(g.Waveform(wave_type="ricker", amp=1, freq=1e9, id="pulse"))
    dg.add(g.HertzianDipole(p1=(0.13, 0.22, inf), polarisation="z", waveform_id="pulse"))
    dg.add(g.Rx(p1=(0.23, 0.22, inf), outputs=["Ez"]))
    scene.add(dg)
    g.run(scenes=[scene], outputfile="cylinder_tm")

For TEz change ``DomainMode`` to ``"TE"``, use a z-directed
``MagneticDipole`` and request ``Hz``. The source represents an infinite
line. Its amplitude is the transverse integral of the impressed current.
The load uses the inverse physical triangle mass and is shared between
incident elements at a common edge or vertex. Keep the drive away from
walls, material discontinuities and the PML.

With ``log_level=20``, check the polarisation and invariant axis in the
model header, followed by the triangle count, element orders and time
steps. Each tick of the standalone progress bar represents one output
sample, including the initial fields. Use ``hide_progress_bars=True``
for a plain text log. See :ref:`dgtd-terminal-progress` for the local
time stepping, convergence and coupled simulation summaries.

In a standalone output file, the ``/dgtd`` attributes ``dt`` and
``integration_dt`` give the sample interval and fine step in seconds.
``courant`` records the selected factor and ``lts_levels`` gives the
configured number of levels, or one for uniform stepping. For LTS-AB3,
``element_time_stride`` lists the step multiplier of each triangle and
``slow_triangles`` counts triangles with multipliers greater than one.
``physical_triangles`` excludes matched guide extensions.

Running on Apple Silicon
========================

Install the Metal extra with
``python -m pip install -e ".[metal]"``. For either a standalone
domain or a Yee grid containing a DGTD patch, select the device in
``g.run``. Leave ``DGTDSolver(backend="auto")`` at its default or set
``backend="metal"`` explicitly.

.. code-block:: python

    g.run(scenes=[scene], outputfile="cylinder_tm_metal", metal=True)

Check the ``backend`` and ``field_precision`` attributes on the ``/dgtd``
group in the output file. A Metal solve reports ``Metal`` and ``single``.
For a double-precision reference, run the same standalone scene on
CPU by omitting the accelerator arguments.

Metal advances the triangular fields and material histories, applies
line, modal and plane-wave loads, and records probes and contour spectra.
It also evaluates refinement indicators, interpolates snapshots and
reduces the field energy at convergence checks. The CPU builds the mesh
and sparse operators, solves port modes, generates waveforms, checks
convergence and writes output. Small meshes can spend more time submitting
GPU work than updating the fields. Compare timings on your own mesh.

Planar update
=============

For the cyclic axes :math:`(u,v,w)` above, :math:`w` is invariant.
The two polarizations share a scalar and vector form. In TM set
:math:`S=E_w`, :math:`V=(H_u,H_v)` and :math:`s=+1`. In TE set
:math:`S=H_w`, :math:`V=(E_u,E_v)` and :math:`s=-1`.
The lossless, source-free volume terms are

.. math::

   m_S \partial_t S = s (\partial_u V_v - \partial_v V_u), \qquad
   m_V \partial_t V = s (-\partial_v S, \partial_u S).

The constitutive factors :math:`m_S` and :math:`m_V` are the permittivity
on electric components and the permeability on magnetic components.
Along an edge with unit outward normal :math:`n` use the tangent
:math:`t=(-n_v,n_u)`. The traces are :math:`S` and :math:`t\cdot V`,
and the outward power density is :math:`-s S (t\cdot V)`. Both sides
use the same tangent to evaluate the jump. A standalone mesh uses an
impedance-weighted upwind flux. The numerical operator includes the
edge correction lifted by the inverse physical mass.

Geometry and numerical controls
===============================

* Use ``Box`` for a rectangle and a ``Cylinder`` parallel to the invariant
  axis for a disk. A ``Triangle`` with ``thickness=inf`` forms a triangular
  material region. A ``Plate`` with a PEC, PMC or impedance law forms
  an opaque segment.
  Declare overlapping regions in construction order.
* For ``GmshGeometry``, place the sheet in the physical plane. Physical
  surfaces identify materials. Physical curves identify boundary conditions.
  Use ``pec``, ``pmc``, ``interface``, a surface impedance ID or, on a
  coupled exterior, ``yee``.
  Generating from ``.geo`` supports grading and local refinement. Importing
  ``.msh`` preserves the supplied mesh.
* The field polynomial degree p ranges from 1 to 6 for standalone CPU
  and CUDA, and from 1 to 4 for Metal and coupled regions. There are
  :math:`(p+1)(p+2)/2` nodes per element and :math:`p+1` nodes on an edge.
  Geometry degree q ranges from 1 to 3 and defaults to the smaller of p
  and 3 for generated meshes. Curved triangles use mapped mass, derivative
  and edge integrals. Materials can have diagonal constitutive tensors,
  electric and magnetic conductivity, and Debye, Lorentz or Drude poles.
* ``DGTDSolver`` accepts ``rk4``, ``ab3`` or ``lts-ab3`` for standalone
  runs. The default is ``lts-ab3``. Local time stepping uses powers of two
  and a short RK startup. Every triangle sharing a line source advances
  on the fine step, including the triangles on either side of a shared
  edge. A delayed pulse can start between two saved samples. Convergence
  waits for the scheduled excitation. The integrated polynomial for each rate spans
  the subintervals of the local step. The spatial operator is assembled
  once as a sparse matrix. Fields and polarization histories advance on
  OpenMP, CUDA or Metal. The Metal fields are single precision.
* Use ``PMLThickness(thickness_m=...)`` in metres. The invariant pair of
  sides is disabled. The four physical sides use Cartesian coordinate
  stretching, including both stretches at a corner. Specify zero thickness
  for a closed PEC cavity. In a generated planar mesh, a thin metric
  layer can introduce an extra mesh line or local refinement at its
  entrance. In an imported mesh, check that the outer edges have
  adjoining triangles fully inside the layer. If no such triangle
  exists on a side, refine there or increase the thickness before
  rerunning. Check late-time decay separately.
* ``DGTDMeshRefinement`` controls a P1 pilot, local refinement targets and
  the maximum ratio of work to the original mesh. Each accepted remesh
  restarts at zero field. ``Convergence`` tests field energy per metre
  and changes in complex spectra during standalone time integration.
  Check spatial convergence separately by varying mesh spacing and p.
* For :ref:`dgtd-hp`, set ``hp_refinement=True`` on the solver.
  This uses a P2 pilot for local field orders and supports combined
  remeshing. The standalone planar solver packs the field nodes and
  material histories for time stepping on CPU and CUDA.

Four-sided Yee coupling
=======================

Use an ordinary 2D FDTD scene with ``Domain`` and ``Discretisation``.
Add the patch to the scene and declare the interior geometry on the patch.
In the example above the cylinder lies in soil. Keep soil on the host and
place the cylinder only in the patch.

.. code-block:: python

    a, b = (0.135, 0.060, 0), (0.225, 0.150, inf)
    patch = g.SubGridDGTD(p1=a, p2=b, id="target", interface_matching="auto")
    patch.add(g.Box(p1=a, p2=b, material_id="soil"))
    patch.add(g.Cylinder(p1=(0.18, 0.105, 0), p2=(0.18, 0.105, inf),
                         r=0.02, material_id="pec"))
    patch.add(g.DGTDMesh(max_frequency=2e9, geometry_order=2, match_yee=False))
    patch.add(g.DGTDSolver(field_order=2, time_integrator="lts-verlet"))
    scene.add(patch)

Place all four sides on Yee grid lines. The adjacent DG elements and
exterior Yee halo must agree locally. Use a passive isotropic medium or
:ref:`two layers separated by a grid line <dgtd-layers>`. The host owns the
outer PML and the sampling clock. Both ``verlet`` and ``lts-verlet`` use a
centered interior flux and alternating interface traces. The default is
``lts-verlet``. For TM the electric trace is linear between Yee endpoints.
For TE the tangential electric trace is constant on each Yee edge. Integrals
over each overlap give the drive and its power-adjoint feedback.
``match_yee=True`` requests one mesh edge per Yee interval. Independent
edge lengths are allowed by default.

.. _dgtd-2d-interface-matching:

Reducing reflection at the four sides
--------------------------------------

The default ``interface_matching="auto"`` tries the following profiles in
order. The same profile applies to all four sides and both integration
schedules. A narrower profile can fit closer to a source, material
interface, boundary or PML. For a fixed-geometry scan, ``"auto-scan"``
chooses a :ref:`common profile for all shots <dgtd-scan>`.

.. list-table:: Planar interface profiles
   :header-rows: 1

   * - Profile
     - Exterior Yee rows
     - Correction
   * - ``"broadband"``
     - 4
     - Adjust the Yee masses and couple neighboring electric traces along each side.
   * - ``"compact"``
     - 3
     - Adjust the Yee masses.
   * - ``"none"``
     - 1
     - Use geometric overlap integrals and clipped dual areas.

The fitted profiles require P2 fields, a square in-plane Yee lattice at
the full 2D Courant step, and a nondispersive host. The interface medium
must be vacuum or a nonmagnetic dielectric with relative permittivity 4,
zero magnetic loss and :math:`0 \leq \sigma \Delta \leq 5\times10^{-5}`
S. For a 5 mm cell this includes soil with conductivity up to 0.01 S/m.
The invariant-axis spacing does not enter the fit. Other materials and
orders can use ``"none"``. An explicit request for an unavailable profile
raises an error. The ``"broadband-phase"`` correction is specific to 3D.
During adaptive refinement the P1 pilot uses geometric coupling. Each
P2 candidate and the final solve use the requested matching policy.

TM uses a separate fit for the axial electric vertices, with the three
exterior quarter cells counted at each corner. TE uses the electric edges
on each side. The broadband correction takes first differences along
each side, leaving shared TM corner vertices unchanged. Applying the
correction and its transpose in opposite directions preserves the power
pairing. The correction is fitted to reduce artificial reflections over a
pulse bandwidth. Individual frequencies and near-field samples can still
show larger errors.

Inspect the ``/dgtd`` attributes ``interface_matching_requested``,
``interface_matching``, ``interface_matching_rows`` and
``interface_matching_reason`` to confirm the selected profile. Matched
runs also store the coefficients, sample indices, masses and geometric
fractions in ``/dgtd/yee_storage``. Its ``trace_weight`` attribute is
zero for compact matching.

Diagnostics, ports and scattering
==================================

Use global xyz positions, with ``inf`` on the invariant axis for a point.
Give ``RxArray`` a zero step on that axis. A ``Snapshot`` contains a single
physical plane. ``SrcSteps`` and ``RxSteps`` move the respective points
in the physical plane. Inactive Cartesian receiver components read as zero.
The native mesh is in ``/dgtd`` with ``tri`` cells and ``edge`` boundaries.
The standalone ``final_fields`` array has shape ``(triangles, nodes, 3)``.
The ``field_components`` attribute identifies its channels. Native patch
receivers are under ``/dgtd/rxs``. Inspect ``SampleInterval`` and
``TimeSampleOffset`` for the time axis of each receiver channel.

On CUDA, a coupled patch injects line currents into the affected DG rows
and samples native receiver projections on the device. An incident plane
wave or driven modal port uses the combined interval source calculation.
Snapshots, refinement pilots and other monitors may still require full
field transfers. For a planar cross section of a STEP assembly see
:doc:`dgtd_step`.

An ``EigenmodePort`` is a line normal to an in-plane axis. Set its
invariant coordinate to ``inf`` at both endpoints. The line FEM uses the
geometry nodes of the DG edges and a separate field order controlled by
``element_order``. Propagating modes carry 1 W/m. The only line symmetries
are ``C1`` and ``Cs``, with vector mirror parity in the latter case.
There is no two-dimensional irreducible representation for
``mode_polarizations``. Use ``EigenmodeBand``, ``EigenmodeExcitation``
and ``EigenmodeStudy`` for broadband port results. See
:ref:`dgtd-coherent-drives` and :ref:`dgtd-open-verification` for
simultaneous drives, convergence checks and open dielectric guides.
See :ref:`dgtd-mixed-precision` for standalone storage controls.

For a closed guide, terminate each end of the aperture on a PEC, PMC or
passive impedance wall. Use :doc:`dgtd_impedance2d` for resistive and
dispersive wall models. To attach an auxiliary guide behind the reference
line, set ``matched=True`` on the port. To customize the extension, use
a configuration like the following in a guide with a 0.1 m transverse span.

.. code-block:: python

    domain.add(g.EigenmodePort(
        port=1, p1=(0, 0, 0), p2=(0, 0.1, float("inf")), direction="+", modes=1,
        matched={"length_cells": 24, "pml_cells": 10, "source_clearance_cells": 5},
    ))

As in :doc:`DGTD`, set all guide options on ``EigenmodePort``. DGTD rejects
the separate ``VirtualWaveguide`` used in legacy FDTD models. That FDTD
declaration will be removed in gprMax 5.0.

The guide repeats the material and mapped edge geometry of the line,
including its end walls. A layer is as thick as the median aperture edge
length. The remote PML absorbs waves travelling away from the device.
Only the reference line connects to the device. A remaining physical
trace behind the port is capped by PEC. Receivers sample the physical
mesh even where coordinates coincide. The ``matched_guides`` group gives
the auxiliary triangle ranges. A coupled patch requires a lossless,
nondispersive guide fill and a seam inside the patch.

For a hard or resistive feed use ``VoltageSource`` with an active electric
component. For example, a TMz model accepts

.. code-block:: python

    domain.add(g.VoltageSource((0.02, 0.02, inf), "z", 50, "pulse", id="feed"))

The default gap is the containing triangle. Use ``gap="feed_gap"``
to integrate over a tagged planar region that contains the source point.
Voltage is minus the area-averaged axial field times the gap length.
For an in-plane TE source the length is the extent of the gap in its
polarisation direction. A TM source uses a one-metre extrusion along the
invariant axis. All terminal currents and powers refer to that extrusion.
A positive resistance gives a Thevenin source with exact exponential
relaxation at each half step. Zero resistance constrains the voltage.
Inspect ``ports/feed`` or ``dgtd/ports/feed`` for a coupled patch. For hard
sources, read ``time_current`` for the reaction-current times. The coupled
hard-current trace uses the first fine electric midpoint of each host interval.

For plane waves use an in-plane propagation vector and polarization
compatible with the selected fields. Place the closed total-field contour
and the near-to-far-field contour in a homogeneous lossless exterior away
from the absorber. For a single incident wave use ``NTFFFarField`` with
``outputs=("scattering_width",)`` and in-plane observation directions.
The resulting ``fields/scattering_width`` is in metres. In a coupled
model, the host and all other patches must have no additional active
drives. For a transmitting line source, use field components instead
and keep the source strictly inside the observation contour.
Set ``rcs_incident_floor_db`` on ``NTFFFrequencyTransform`` to override the
solver's incident power threshold for this contour. The default is −40 dB
relative to the full-band peak. Read ``scattering_width_valid`` to identify
usable frequencies. Weaker bins contain ``NaN``.

Reproducing the cylinder comparison
===================================

From the repository root with gprMax installed, run

.. code-block:: console

    python -m examples.dgtd.buried_cylinder.dgtd_cylinder_2d --solver subgrid --mode TE
    python -m examples.dgtd.buried_cylinder.dgtd_cylinder_2d --compare --output cylinder_2d

Append ``--gpu 0`` for CUDA or ``--metal`` for Apple Silicon.
The three Yee cells between the patch and lower PML allow ``"compact"``
matching. Add ``--interface-matching none`` to run the geometric control.
The comparison subtracts a separate background run for each discretization,
including the empty patch in the coupled control. It aligns the physical
coordinates of the Yee cell-centred Hz samples and accounts for the
magnetic half-step. For the axial electric drive the same amplitude works
on both grids. The axial magnetic Yee dipole moment is the integrated DG
strength multiplied by the invariant cell spacing.

The reference is the standalone DGTD echo with the ``fine`` mesh preset,
P3 fields, Q3 geometry and adaptive mesh refinement. The comparison reports
relative L2 differences for 1 mm FDTD, 5 mm FDTD and the 5 mm Yee grid with
a P2 Q2 DGTD subgrid. The difference plots use the peak absolute reference
echo for each polarization. The analytic infinite-cylinder test in
``tests/dgtd/test_ports2d.py`` provides a separate check in free space.

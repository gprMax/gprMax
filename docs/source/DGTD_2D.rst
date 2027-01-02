********************
Two-dimensional DGTD
********************

.. _dgtd-2d:

When to use a cross section
===========================

A structure with uniform geometry, materials and excitation along one axis
can be simulated on its cross section. Use a standalone ``DGTDDomain``
or embed a ``SubGridDGTD`` in a two-dimensional Yee domain. Both use three
fields per interpolation node and numerical fluxes on the three edges of
each triangle. The Yee live layer belongs to the host grid only.

Use the :ref:`buried pipe <dgtd-ascan>` to inspect a TM trace. For coupling to a Yee
grid, see :ref:`dgtd-2d-coupling`.
The :ref:`planar equations <dgtd-planar-theory>` explain how the three
active components are advanced.

Selecting the plane
-------------------

Set the upper extent of the invariant axis to ``inf``. The standalone lower
corner is finite. Supply explicit bounds for both native and imported
planar models. A DGTD subgrid extends from zero to ``inf`` on the same
axis as its host. Select the polarisation once on the scene. A single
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

Geometry and numerical controls
-------------------------------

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
* The field polynomial degree p ranges from 1 to 6 for standalone runs
  on CPU, CUDA and Metal, and from 1 to 4 for coupled regions. There are
  :math:`(p+1)(p+2)/2` nodes per element and :math:`p+1` nodes on an edge.
  Geometry degree q ranges from 1 to 3 and defaults to the smaller of
  the nominal ``field_order`` and 3 for generated meshes. Curved triangles
  use mapped mass, derivative and edge integrals. Materials can have
  diagonal constitutive tensors,
  electric and magnetic conductivity, and Debye, Lorentz or Drude poles.
* ``DGTDSolver`` accepts ``rk4``, ``ab3`` or ``lts-ab3`` for standalone
  runs. The default is ``lts-ab3``. Local time stepping uses powers of two
  and a short RK startup. Every triangle sharing a line source advances
  on the fine step, including the triangles on either side of a shared
  edge. A delayed pulse can start between two saved samples. Convergence
  waits for the scheduled excitation. The integrated polynomial for each rate spans
  the subintervals of the local step. The spatial operator is assembled
  once as a sparse matrix. Fields and polarisation histories advance on
  OpenMP, CUDA or Metal. The default Metal fields are single precision.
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
  restarts at zero field. In a standalone run, ``Convergence`` checks
  the decay of field energy per metre. Set ``dft_tolerance`` to also
  check changes in complex spectra. Check spatial convergence separately
  by varying mesh spacing and p.
* For :ref:`dgtd-hp`, set ``hp_refinement=True`` inside ``DGTDMeshRefinement``.
  The same pilot guides local field orders and bulk coarsening. At a
  shared receiver location the trial must preserve the cells sampled
  by ``receiver_trace``. The standalone planar solver packs field nodes
  and material histories for time stepping on CPU, CUDA and Metal.

.. _dgtd-2d-sources:

Excitation and field observation
--------------------------------

Set the invariant coordinate to ``inf`` at a source or receiver.
Choose an active component from the table above. The choice of plane
affects the source units, the port aperture and the scattering observable.

.. list-table::
   :header-rows: 1
   :widths: 37 63

   * - Topic
     - What changes in 2D
   * - :ref:`Impressed sources <dgtd-point-dipoles>`
     - A point in the cross section represents an infinite line along the invariant axis.
   * - :ref:`Eigenmode excitation <dgtd-eigenmode-2d>`
     - The aperture is a line. Propagating modes carry 1 W/m.
   * - :ref:`Lumped excitation <dgtd-voltage-2d>`
     - Use ``VoltageSource``. TM uses a one-metre extrusion. TE also accepts a directed in-plane line integral.
   * - :ref:`Plane-wave excitation <dgtd-plane-wave-2d>`
     - The propagation direction lies in the active plane.
   * - :doc:`DGTD_output`
     - Receiver arrays have zero step along the invariant axis. Snapshots have one layer.
   * - :ref:`Near-field to far-field transform <dgtd-ntff-2d>`
     - A closed contour gives a scattering width in metres. A volume DFT requires 3D.

See :ref:`dgtd-planar-metal` for Apple Silicon, :ref:`dgtd-gpu-sampling`
for GPU field sampling and :ref:`dgtd-step` for a planar STEP section.

Checking the output
-------------------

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

Use global xyz positions, with ``inf`` on the invariant axis for a point.
The solver replaces ``inf`` with the coordinate of the active plane.
If you specify a finite coordinate it must lie on that plane.
Give ``RxArray`` a zero step on that axis. The bounds of a ``Snapshot``
must include the active plane, which forms a single layer in the file.
``SrcSteps`` and ``RxSteps`` move the respective points
in the physical plane. Inactive Cartesian receiver components read as zero.
The native mesh is in ``/dgtd`` with ``tri`` cells and ``edge`` boundaries.
The standalone ``final_fields`` array has shape ``(triangles, nodes, 3)``.
The ``field_components`` attribute identifies its channels. Native subgrid
receivers are under ``/dgtd/rxs``. Inspect ``SampleInterval`` and
``TimeSampleOffset`` for the time axis of each receiver channel.
Each line source records its ``units`` (A for electric current, V for
magnetic current) and ``input_scale``, the factor applied to its waveform.

.. _dgtd-2d-coupling:

Four-sided Yee coupling
=======================

Use an ordinary 2D FDTD scene with ``Domain`` and ``Discretisation``.
Add ``SubGridDGTD`` to the scene and declare its interior geometry on the subgrid.
The :ref:`two-target example <dgtd-targets>` fills the subgrid with the
same soil as the host before placing either object.

Place all four sides on Yee grid lines. The adjacent DG elements and
exterior Yee halo must agree locally. Use a passive isotropic medium or
:ref:`layers separated by parallel grid lines <dgtd-layers>`. The host owns the
outer PML and the sampling clock. Both ``verlet`` and ``lts-verlet`` use a
centred interior flux and alternating interface traces. The default is
``lts-verlet``. For TM the electric trace is linear between Yee endpoints.
For TE the tangential electric trace is constant on each Yee edge. Integrals
over each overlap give the drive and its power-adjoint feedback.
``match_yee=True`` requests one mesh edge per Yee interval. Independent
edge lengths are allowed by default.

.. _dgtd-2d-interface-matching:

Reducing reflection at the four sides
-------------------------------------

The default ``interface_matching="auto"`` tries the following profiles in
order. The same profile applies to all four sides and both integration
schedules. A narrower profile can fit closer to a source, material
interface, boundary or PML. For a fixed-geometry scan, ``"auto-scan"``
chooses a :ref:`common profile for all shots <dgtd-scan>`.

.. list-table:: Planar interface profiles
   :class: api-parameters
   :widths: 23 18 59
   :header-rows: 1

   * - Profile
     - Exterior Yee rows
     - Correction
   * - ``"broadband"``
     - 4
     - Adjust the Yee masses and couple neighbouring electric traces along each side.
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

Inspect the ``/dgtd`` attributes ``interface_matching_requested``,
``interface_matching``, ``interface_matching_rows`` and
``interface_matching_reason`` to confirm the selected profile. Matched
runs also store the coefficients, sample indices, masses and geometric
fractions in ``/dgtd/yee_storage``. Its ``trace_weight`` attribute is
zero for compact matching.

For the equations behind the planar trace, see :ref:`dgtd-2d-transfer`.
For an end-to-end comparison, see :ref:`dgtd-targets-comparison`.

Planar impedance boundaries
===========================

.. _dgtd-impedance2d:

Impedance walls on triangular meshes
------------------------------------

An opaque surface impedance can represent a good conductor whose skin
depth is too small to resolve in the mesh. The DGTD mesh follows the
conductor contour and omits its interior. Use the same ``SurfaceImpedance`` definition
on a standalone domain or a DGTD subgrid in either polarisation.
For the plane, component ordering and choice of time integrator, see
:ref:`dgtd-2d`. See :doc:`impedance_surfaces` for the metal fit options.

Defining a wall
^^^^^^^^^^^^^^^

For a circular conductor in the xy plane add the following objects to
a ``DGTDDomain`` or ``SubGridDGTD`` called ``dg``. The cylinder extends to
infinity along z. Coordinates and radius are in metres.

.. code-block:: python

    from math import inf
    import gprMax as g

    dg.add(g.DGTDMesh(max_frequency=3e9, geometry_order=2))
    dg.add(g.DGTDSolver(field_order=2))
    dg.add(g.SurfaceImpedance(id="wire", preset="copper",
                              fit_frequency_range=(0.3e9, 3e9)))
    dg.add(g.Cylinder(p1=(0.25, 0.25, 0), p2=(0.25, 0.25, inf),
                      r=0.024, material_id="wire"))

Use ``conductivity`` in S/m in place of ``preset`` to supply a bulk
conductivity. Set the fit band in Hz to cover the frequencies of interest.
The default ``fit_order="auto"`` selects the number of poles. For a constant
resistance in ohms, replace the surface definition with
``g.SurfaceImpedance(id="wire", resistance=188.0)``. Use ``material_id="pec"``
for a perfect electric conductor and ``"pmc"`` or ``resistance=inf`` for
a perfect magnetic conductor. The labels ``pec``, ``pmc``, ``interface``
and ``yee`` are reserved.

* A ``Plate`` that spans the invariant axis becomes a line segment. Each
  side has an independent wall state. This models an opaque sheet with no
  direct transmission across the segment.
* For imported Gmsh geometry, use the wall ID as the physical curve name,
  or map the curve with ``g.GmshGeometry(path, boundaries={"rim": "wire"})``.
  Supply only the regions where fields are solved. A wall on an interior
  edge separates the two retained regions.
* Keep the conductor inside the DGTD region and away from the absorbing
  layer. A DGTD subgrid still needs its exterior Yee interface.
* Each endpoint of a closed line ``EigenmodePort`` must meet a single
  PEC, PMC or impedance wall. Place open line endpoints in the interior
  with enough clearance for the wider verification windows.

Line-port endpoint conditions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The :ref:`modal boundary term <dgtd-line-impedance-theory>` depends
on the complex wall impedance at the solve frequency. Stay inside
the fit frequency band of a dispersive wall. A lossy mode can have a
valid complex coefficient even when its power normalisation fails.

For the flux and wall-state equations, see :ref:`dgtd-wall-theory`.
The :ref:`coupled update <dgtd-wall-verlet>` uses the same wall fit.

Output and verification
^^^^^^^^^^^^^^^^^^^^^^^

The HDF5 group ``/dgtd`` stores ``edge_names`` and ``edge_group`` to
identify the wall edges. The JSON dataset ``impedance_models`` records
the coefficients and fit information of each used law. The group
attribute ``impedance_sha256`` gives the corresponding model hashes.

The regression tests in ``tests/dgtd/test_impedance2d.py`` also check
complex reflection from a plane termination, energy balance for several
wall edges on the same triangle, and isolation across a fitted plate.

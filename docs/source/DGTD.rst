***********************
Standalone DGTD domains
***********************

A ``DGTDDomain`` covers the entire model with triangles in two dimensions
or tetrahedra in three. Start with an A-scan over a buried cylinder
to see how the mesh follows a curved metal surface and adapts to a pulse.
For a fitted region inside a Cartesian grid, see the
:ref:`two-target subgrid <dgtd-targets>`. To adapt a Yee model,
see :doc:`DGTD_migration` and the :ref:`command table <solver-commands>`.

After the first run, choose the next step for your model.

* **Build the geometry.** Start with :ref:`a 2D cross section <dgtd-2d>`,
  :ref:`3D solids <dgtd-geometry>` or :ref:`an imported mesh <dgtd-import>`.
* **Choose the resolution.** Start with the :ref:`mesh presets <dgtd-mesh-presets>`.
  Use :ref:`mesh refinement <dgtd-mesh-refinement>` to shrink elements
  or :ref:`local field orders <dgtd-hp>` to change the degree within them.
* **Excite the model.** Choose :ref:`a dipole <dgtd-point-dipoles>`,
  :ref:`a feed <dgtd-feeds>`, :ref:`an eigenmode port <dgtd-eigenmode-port>`
  or :ref:`a plane wave <dgtd-scattered-plane-wave>`.
* **Check the result.** Read :ref:`receiver traces <dgtd-shot-data>`,
  :ref:`volume spectra <dgtd-volume-dft>` or
  :ref:`radiation patterns <dgtd-radiation>`. The :ref:`worked examples
  <dgtd-examples>` include surveys, antennas and scattering studies.
* **Work with a CST project.** Use the :doc:`CST toolbox <inc_CST>` to import
  a supported model and view port modes, fields and S-parameters in CST.

See :doc:`DGTD_API_reference` for arguments and :doc:`DGTD_theory` for the
equations and stability limits.

.. contents:: On this page
   :local:
   :depth: 1

.. _dgtd-ascan:

First run with a buried metal cylinder
======================================

Can a receiver in air distinguish a buried conductor from the ground
surface? Keep the transmitter (Tx) and receiver (Rx) fixed, 40 mm apart
and 20 mm above the soil. A single 1.5 GHz Ricker pulse gives one
time trace, or **A-scan**. The cylinder extends along z, so a 2D TM
calculation gives the axial electric field :math:`E_z`.

.. figure:: ../../examples/dgtd/buried_cylinder/figures/cylinder_mesh.png
   :alt: Triangles fill the air and soil. Crosses mark local mesh targets near the transmitter and soil surface. The dark circle is the metal cylinder.

   The top half is air. The lower half is soil with relative permittivity
   4 and conductivity 0.01 S/m. The perfectly conducting (PEC) cylinder
   has a 20 mm radius and its crown lies 60 mm below the surface. A 40 mm
   absorbing layer (PML) surrounds all four sides.

Save the block below as ``cylinder.py`` or download
:download:`cylinder.py <../../examples/dgtd/buried_cylinder/cylinder.py>`.
Run ``python cylinder.py`` in a writable directory with gprMax and Gmsh
installed. Coordinates are in metres. The mesh and receiver trace go
into ``cylinder.h5``.

.. code-block:: python

   from math import inf
   import gprMax as g

   scene = g.Scene()
   scene.add(g.DomainMode("TM"))
   scene.add(g.OMPThreads(2))
   scene.add(g.TimeWindow(time=3.2e-9))
   scene.add(g.Material(id="soil", er=4, se=0.01, mr=1, sm=0))

   # Fill the lower half with soil and bury the cylinder in it.
   domain = g.DGTDDomain(p1=(0, 0, 0), p2=(0.36, 0.36, inf))
   domain.add(g.Box(p1=(0, 0, 0), p2=(0.36, 0.18, inf), material_id="soil"))
   domain.add(g.Cylinder(p1=(0.18, 0.10, 0), p2=(0.18, 0.10, inf),
                         r=0.02, material_id="pec"))
   domain.add(g.PMLThickness(thickness_m=0.04))

   # Start with a coarse mesh. Quadratic edges follow the circular boundary.
   domain.add(g.DGTDMesh(preset="coarse", max_frequency=2.4e9, geometry_order=2))

   # A short P1 pilot finds where the fields vary most. Here we request
   # 6 mm elements in the top 5% of eligible triangles to reproduce the plot.
   # For automatic settings, skip the next line and use mesh_refinement=True.
   refinement = g.DGTDMeshRefinement(fraction=0.05, target_size=0.006)

   # Restart with P2 fields on the accepted mesh.
   domain.add(g.DGTDSolver(field_order=2, time_integrator="lts-ab3",
                           mesh_refinement=refinement))
   scene.add(domain)

   # Place the transmitter and receiver 20 mm above the soil.
   scene.add(g.Waveform(wave_type="ricker", amp=1, freq=1.5e9, id="pulse"))
   scene.add(g.HertzianDipole((0.16, 0.20, inf), "z", "pulse"))
   scene.add(g.Rx((0.20, 0.20, inf), outputs=["Ez"]))

   g.run(scenes=[scene], outputfile="cylinder")

**Choose the starting mesh.** The :ref:`coarse preset <dgtd-mesh-presets>`
targets four elements per wavelength in each material at 2.4 GHz.
This frequency controls the mesh. The pulse stays at 1.5 GHz.
Quadratic geometry (Q2) fits the cylinder and quadratic fields (P2)
represent the wave within each triangle.

**Let the pulse guide refinement.** The :ref:`pilot <dgtd-mesh-refinement>`
uses linear fields on a cheaper mesh. It ranks the eligible triangles
by field variation and requests a local size of 6 mm in the top 5%.
In the run shown above it marked eight locations near the source and
the air–soil interface. Gmsh rebuilt the mesh from 1,120 to 1,204
triangles. The solver then restarted with zero fields and used local
time stepping. Small triangles can take shorter steps than their
neighbours.

For a first run on your own geometry, you can omit the ``refinement``
assignment and pass ``mesh_refinement=True`` to ``DGTDSolver``. The pilot
then selects the top 1% and chooses local sizes automatically. Use
``mesh_refinement=False`` to run on the starting mesh without a pilot.

Read the A-scan
---------------

.. figure:: ../../examples/dgtd/buried_cylinder/figures/cylinder_ascan.png
   :alt: A negative minimum at 1.00 ns precedes a positive return crest at 1.85 ns.

   The receiver measures the total field. The early signal includes
   the direct wave and the ground reflection. A later crest near
   1.85 ns reaches about 437 V/m.

To inspect the mesh and the A-scan together, run this block beside
``cylinder.h5``. The mesh uses six nodes per triangle. Visit the three
corners and the three intervening edge nodes in perimeter order.
Use the receiver's own clock for the trace. The fine integration step
can be shorter than the interval between saved samples.

.. code-block:: python

   import h5py
   import matplotlib.pyplot as plt
   import numpy as np
   from matplotlib.collections import PolyCollection

   fig, (mesh, trace) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
   with h5py.File("cylinder.h5") as out:
       dg = out["dgtd"]
       points = 1000 * dg["vertices"][:, :2]
       cells = dg["tri6"][:][:, [0, 3, 1, 4, 2, 5]]
       mesh.add_collection(PolyCollection(points[cells], facecolors="none",
                                          edgecolors="teal", linewidths=0.4))
       mesh.autoscale_view()
       mesh.set(aspect="equal", xlabel="x (mm)", ylabel="y (mm)")
       print("Triangles before", dg["mesh_refinement"].attrs["base_triangles"])
       print("Triangles after", dg.attrs["triangles"])

       ez = out["rxs/rx1/Ez"]
       t = ez.attrs["TimeSampleOffset"] + np.arange(ez.size) * ez.attrs["SampleInterval"]
       trace.plot(1e9 * t, ez[:])
       trace.set(xlabel="Time (ns)", ylabel="Ez (V/m)")
   plt.show()

**Check the return.** To record a soil-only trace, remove the
``domain.add(g.Cylinder(...))`` call and set ``outputfile="soil"``.
Run the script again. Interpolate the soil-only trace onto the common part of
the target trace's time axis before subtracting it. The meshes can give
different sample intervals. In this run the difference peaked at about
455 V/m near 1.85 ns. To check spatial resolution, change just the preset
to ``"normal"`` and compare the two echoes.

For the annotated figures above, save the optional
:download:`plotter <../../examples/dgtd/_shared/plot_ascan.py>`
beside the output and run ``python plot_ascan.py cylinder.h5``.
It marks the refinement targets from ``/dgtd/mesh_refinement/pass_1/targets``.
A geometry-only preview skips the pilot. To compare
the cost of a full mesh with a DGTD subgrid, try the
:ref:`same two-object shot on three grids <dgtd-targets-comparison>`.

.. _dgtd-2d:

Two-dimensional models
======================

A structure with uniform geometry, materials and excitation along one axis
can be simulated on its cross section. Use a standalone ``DGTDDomain``
or embed a ``SubGridDGTD`` in a two-dimensional Yee domain. Both use three
fields per interpolation node and numerical fluxes on the three edges of
each triangle. The Yee live layer belongs to the host grid only.

Compare transverse magnetic (TM) and transverse electric (TE) pulses
with :ref:`two probes in air <dgtd-planar-pulse>` or a
:ref:`buried conductor <dgtd-buried-cylinder>`. For coupling to a Yee
grid, see :ref:`dgtd-2d-coupling`.
The :ref:`planar equations <dgtd-planar-theory>` explain how the three
active components are advanced.

Selecting the plane
-------------------

Set the upper extent of the invariant axis to ``inf``. The standalone lower
corner is finite. Supply explicit bounds for both native and imported
planar models. A DGTD subgrid extends from zero to ``inf`` on the same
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
  restarts at zero field. ``Convergence`` tests field energy per metre
  and changes in complex spectra during standalone time integration.
  Check spatial convergence separately by varying mesh spacing and p.
* For :ref:`dgtd-hp`, set ``hp_refinement=True`` on the solver.
  This uses a P2 pilot for local field orders and supports combined
  remeshing. The standalone planar solver packs the field nodes and
  material histories for time stepping on CPU, CUDA and Metal.

Diagnostics, ports and scattering
----------------------------------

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

On CUDA and Metal, planar domains and subgrids evaluate modal and plane-wave loads
on the device, including intervals that also contain a line current.
The device accumulates port and radiation spectra, samples receivers
and interpolates snapshots. A P1 mesh-refinement pilot returns one peak
score per triangle for mesh selection. The production run still returns
the final fields. For a planar cross section of a STEP assembly see
:ref:`dgtd-step`.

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
passive impedance wall. Use :ref:`dgtd-impedance2d` for resistive and
dispersive wall models. To attach an auxiliary guide behind the reference
line, set ``matched=True`` on the port. To customize the extension, use
a configuration like the following in a guide with a 0.1 m transverse span.

.. code-block:: python

    domain.add(g.EigenmodePort(
        port=1, p1=(0, 0, inf), p2=(0, 0.1, inf), direction="+", modes=1,
        matched={"length_cells": 24, "pml_cells": 10, "source_clearance_cells": 5},
    ))

Set all guide options on ``EigenmodePort``. DGTD rejects
the separate ``VirtualWaveguide`` used in legacy FDTD models. That FDTD
declaration will be removed in gprMax 5.0.

The guide repeats the material and mapped edge geometry of the line,
including its end walls. A layer is as thick as the median aperture edge
length. The remote PML absorbs waves travelling away from the device.
Only the reference line connects to the device. A remaining physical
trace behind the port is capped by PEC. Receivers sample the physical
mesh even where coordinates coincide. The ``matched_guides`` group gives
the auxiliary triangle ranges. A DGTD subgrid requires a lossless,
nondispersive guide fill and a seam inside the subgrid.

For a hard or resistive feed use ``VoltageSource`` with an active electric
component. For example, a TMz model accepts

.. code-block:: python

    domain.add(g.VoltageSource((0.02, 0.02, inf), "z", 50, "pulse", id="feed"))

The default gap is the containing triangle. With ``gap="feed_gap"`` and
``polarisation``, DGTD uses the entire tagged planar region and ignores
both points. In either case the voltage is minus the area-averaged axial
field times the gap length. For TE the length is the extent along the
polarisation axis. An in-plane TE feed can also use ``p1`` and ``p2`` for
a directed line integral. A TM feed uses a one-metre extrusion along
the invariant axis, so omit ``p2``. All terminal currents and powers
refer to that extrusion. DGTD warns for point and line feeds because
their effective width can change with mesh refinement. Use a named
area to keep the feed geometry fixed in the plane.

A positive resistance gives a Thevenin source with exact exponential
relaxation at each half step. Zero resistance constrains the voltage.
Inspect ``ports/feed`` or ``dgtd/ports/feed`` for a DGTD subgrid. For hard
sources, read ``time_current`` for the reaction-current times. The coupled
hard-current trace uses the first fine electric midpoint of each host interval.

For plane waves use an in-plane propagation vector and polarization
compatible with the selected fields. Place the closed total-field contour
and the near-to-far-field contour in a homogeneous lossless exterior away
from the absorber. The observation contour must strictly enclose every
active TF/SF contour. With local time stepping, the two cells on each
TF/SF edge use the fine integration step. The incident waveform is
tabulated on that clock. The contour DFT and its incident reference use
the synchronized output times. For a single incident wave use ``NTFFFarField`` with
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

Planar models on Apple Silicon
------------------------------

Install the Metal extra with
``python -m pip install -e ".[metal]"``. For either a standalone
domain or a Yee grid containing a DGTD subgrid, select the device in
``g.run``. Leave ``DGTDSolver(backend="auto")`` at its default or set
``backend="metal"`` explicitly. For the :ref:`buried cylinder <dgtd-ascan>`,
replace the final ``g.run`` call with

.. code-block:: python

    g.run(scenes=[scene], outputfile="cylinder_tm_metal", metal=True)

Check the ``backend`` and ``field_precision`` attributes on the ``/dgtd``
group in the output file. A native Metal solve reports ``Metal`` and ``single``.
For a double-precision reference, run the same standalone scene on
CPU by omitting the accelerator arguments.

Metal advances the triangular fields and material histories, applies
line, modal and plane-wave loads, and records probes and contour spectra.
It also evaluates refinement indicators, interpolates snapshots and
reduces the field energy at convergence checks. The CPU builds the mesh
and sparse operators, solves port modes by default, generates waveforms, checks
convergence and writes output. Small meshes can spend more time submitting
GPU work than updating the fields. Compare timings on your own mesh.

.. _dgtd-geometry:

Materials, geometry and CAD
===========================

The code fragments for solids, meshing and absorbing layers use the
:ref:`coax-fed monopole <dgtd-antenna>`. To try the settings, open
``examples/dgtd/coaxial_monopole/monopole.py``. Its ``make_scene()``
function creates a 60 mm air box named ``domain``. The helper
``add_monopole(region)`` receives that domain as ``region`` and adds
the antenna, feed, radiation monitor and mesh settings. Its drawing
coordinates are in millimetres. The ``point`` helper converts them
to global metres relative to the centre of the ground disk.

Materials
---------

The first step is to define the materials used by the geometry. DGTD uses
the same ``g.Material`` command as Yee FDTD. Its ``id`` names a set of
electromagnetic properties. A geometry object refers to that name through
``material_id``. The monopole uses two built-in IDs, ``free_space`` for
the bore and surrounding air and ``pec`` for the conductors, so the
original script can use both names directly.

To fill the coax with a lossless dielectric of relative permittivity
2.1, insert this line in ``add_monopole(region)`` before the call to
``add_conductors(region)``.

.. code-block:: python

   region.add(g.Material(id="feed_fill", er=2.1, mr=1, se=0, sm=0))

Inside ``add_conductors``, replace the third ``cylinder`` call, which
defines the vacuum bore, with the line below. Keep the centre pin as
the fourth cylinder. Both the bore and pin start at the matched reference
plane, ``PORT_Z_MM``. Gmsh meshes the annulus between the pin and housing
and the solver assigns ``feed_fill`` to those tetrahedra.

.. code-block:: python

   cylinder(4.6, PORT_Z_MM, 0, "feed_fill")

The feed now has a lower wave speed and a different characteristic
impedance. The plots below use the original vacuum bore. For a lossy
dielectric, supply electric
conductivity in S/m. For example, a substrate might use
``g.Material(id="substrate", er=4.4, mr=1, se=0.005, sm=0)``.

In a ``Material`` declaration, ``er`` and ``mr`` are relative permittivity
and permeability. ``se`` and ``sm`` are electric and magnetic conductivity.
Use positive high-frequency permittivity and permeability and finite,
nonnegative conductivities. To give a dielectric a frequency-dependent
permittivity, attach poles to its material ID. For example, this Debye
material has relative permittivity 2.2 at high frequency and 3.4 at
zero frequency. Its relaxation time is 40 ps.

.. code-block:: python

   region.add(g.Material(id="laminate_xy", er=2.2, mr=1, se=0.002, sm=0))
   region.add(g.AddDebyeDispersion(poles=1, er_delta=[1.2], tau=[40e-12],
                                   material_ids=["laminate_xy"]))
   region.add(g.Material(id="laminate_z", er=3.0, mr=1, se=0, sm=0))
   region.add(g.Box(p1=(0.011, 0.011, 0.021), p2=(0.021, 0.021, 0.022),
                    material_ids=["laminate_xy", "laminate_xy", "laminate_z"]))

The three entries in ``material_ids`` specify the diagonal material laws
along the global x, y and z axes. In this box the in-plane electric field
drives a Debye polarization, and the normal electric field sees a constant
relative permittivity of 3.0. Use ``material_id="laminate_xy"`` for an
isotropic block with the same dispersive response along all axes. An
imported Gmsh volume accepts the same assignment, for example
``materials={"board": ("laminate_xy", "laminate_xy", "laminate_z")}``.
``AddLorentzDispersion`` and ``AddDrudeDispersion`` use the same material
IDs and pole parameters as in FDTD. The eigenmode port evaluates the
three material components at each mode-solve frequency.

To include conductor loss without resolving the skin depth,
assign a registered ``SurfaceImpedance`` ID to an opaque conductor.
This relates the tangential electric and magnetic fields at the metal
surface. Its response can vary with frequency. See :doc:`impedance_surfaces`
for the material parameters and fitting band.

For example, a copper plate elsewhere in an antenna model can use a surface
impedance fitted over the operating band. The following two declarations
define the law and assign it to the sheet that carries the current.

.. code-block:: python

   region.add(g.SurfaceImpedance(id="copper_wall", preset="copper",
                                 fit_frequency_range=(1e9, 10e9), fit_order=3))
   region.add(g.Plate(p1=(0.031, 0.032, 0.038), p2=(0.043, 0.040, 0.038),
                      material_id="copper_wall"))

Geometry
--------

With the material IDs available, add the antenna parts to the
``DGTDDomain``. Its corners ``p1`` and ``p2`` give the physical extent
of the antenna, surrounding air and absorber in global coordinates, which
may be negative. Each part has a physical shape and a material ID. Where
two solids overlap, the later solid supplies the material in the overlap.
The monopole uses this rule to form its coaxial feed in four operations.

#. Make a solid metal feed housing with a 7 mm outer radius.
#. Add a wider metal disk to its upper end.
#. Overwrite the centre of both pieces with a 4.6 mm radius vacuum bore,
   leaving the bottom of the housing closed.
#. Fill the centre of the bore with a 2 mm radius metal pin that projects
   above the disk. The annular space between pin and housing carries the wave.

See the :ref:`sphere meshes <dgtd-sphere-orders>` for a comparison of
fitted surfaces and staircased Yee cells.

.. list-table:: Geometry accepted by a DG region
   :class: api-parameters
   :header-rows: 1
   :widths: 32 68

   * - Objects
     - DG representation
   * - ``Box``, ``Cylinder``, ``Cone``, ``Sphere``, ``Ellipsoid``
     - Solid regions with one material ID or three directional IDs. PEC, perfect magnetic conductor (PMC) and surface-impedance solids leave opaque boundaries around excluded volumes.
   * - ``CylindricalSector``, ``Triangle``
     - A finite thickness gives a volume. A zero thickness gives a sheet to which a PEC, PMC or impedance boundary can be assigned.
   * - ``Plate``
     - A rectangular sheet with independent traces on its two sides.
   * - ``ThinWire``, ``Helix``
     - ``ThinWire`` resolves its physical radius as a PEC cylinder. ``Helix`` sweeps a circular wire of the specified material around its axis.
   * - ``GmshGeometry``
     - An external ``.geo`` model or a labelled ``.msh`` mesh. Physical volumes select materials. Physical surfaces select wall or interface laws. ``length_scale=1e-3`` converts a model drawn in millimetres to metres.
   * - ``STEPGeometry``
     - A placed ``.step`` or ``.stp`` assembly with material assignments. Mesh the solid model or cut a planar section. See :ref:`dgtd-step`.

Keep the ordered solids together on the DG region, or together at scene
level in a standalone run. Choose one external geometry source per region.
For a STEP import, native solids can supply the background material.
For Gmsh inputs, include all geometry in the external model.

For a separate planar antenna model, a dielectric block and a PEC patch
can share the same top face. With ``substrate`` declared as above, the
following dimensions give the block a thickness of 1.6 mm. Gmsh meshes
the dielectric volume and fits the triangular faces to the patch edges.

.. code-block:: python

   region.add(g.Box(p1=(0.030, 0.030, 0.040), p2=(0.062, 0.062, 0.0416),
                    material_id="substrate"))
   region.add(g.Plate(p1=(0.034, 0.036, 0.0416), p2=(0.058, 0.056, 0.0416),
                      material_id="pec"))

Suppose the complete Gmsh model is drawn in millimetres with the feed
centre at its local origin. To place that feed at (30, 40, 20) mm in the
simulation, import the geometry on a fresh region as follows. The names
on the left are Gmsh physical groups. Those on the right belong to gprMax.

.. code-block:: python

   region.add(g.GmshGeometry("patch.geo", length_scale=1e-3,
                             origin=(0.030, 0.040, 0.020),
                             materials={"board": "substrate"},
                             boundaries={"metal": "pec"}))

For example, the CAD point (−5, 0, 2) mm now lies at (25, 40, 22) mm.
Supply port, source and monitor positions in that global frame. The file
describes the whole meshed region, including the surrounding field volume.
If you give the region explicit corners, gprMax checks them against the
placed mesh. The same placement applies to an imported ``.msh``.

.. _dgtd-import:

Import a Gmsh model
-------------------

For a CAD model use ``GmshGeometry`` with a ``.geo`` file. An existing
``.msh`` file already contains the mesh. Give the scale that converts its
coordinates to metres and the global position of the file's local origin.
For example, to place a model drawn in millimetres on a standalone domain,
use the following declarations with your own ``antenna.geo``.

.. code-block:: python

    import gprMax as g

    scene = g.Scene()
    region = g.DGTDDomain(id="antenna")
    scene.add(region)
    scene.add(g.TimeWindow(time=4e-9))
    region.add(g.GmshGeometry("antenna.geo", length_scale=1e-3))
    region.add(g.DGTDMesh(preset="fine", max_frequency=12e9))
    region.add(g.DGTDSolver(field_order=2))
    region.add(g.PMLThickness(thickness_m=(0.01,) * 6))

A Gmsh physical volume selects its gprMax material by name. Physical surface
names select PEC, PMC or surface impedance, including internal two-sided
sheets. The ``materials`` and ``boundaries`` dictionaries on ``GmshGeometry``
remap CAD names to model names. Reversing a surface in a physical group
preserves its name. The solver orients each face relative to its
tetrahedron. Build shared faces with conformal CAD
operations such as ``BooleanFragments``. A premeshed ``.msh`` can be imported
by omitting ``DGTDMesh``. Select a ``.geo`` input to change mesh controls.

For a coupled model the bounding faces have to lie on the host lattice.
See :ref:`dgtd-subgrid-box` for the interface tags and clearance and
:ref:`dgtd-args-gmsh` for the argument definitions.

.. _dgtd-step:

Meshing a STEP assembly in DGTD
-------------------------------

Use ``g.STEPGeometry`` inside a ``DGTDDomain`` or ``SubGridDGTD`` with explicit
bounding corners. The STEP reader resolves instance names, locations and
material assignments using the STEPtoVoxel toolbox. It passes placed CAD
shapes directly to OpenCASCADE in Gmsh. No tessellation, voxel grid or
intermediate STL is required. The output is a conforming tetrahedral mesh
in 3D or a triangular mesh of a section in TM and TE.

Install the STEP reader with ``python -m pip install "gprMax[step]"``.
In a source checkout use ``python -m pip install -e ".[step]"``.
The STEP reader and Gmsh run in
separate processes so that their OpenCASCADE libraries can coexist.

See the :ref:`probe-fed antenna preview <dgtd-step-preview>` for a
solid assembly, a sheet model and a two-dimensional section.

Placement, material priorities and boundaries
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

To discover the names in an unfamiliar file, run

.. code-block:: python

   for part in g.STEPGeometry.inspect("assembly.step"):
       print(part["name"], part["bounds_m"], part["marker"])

Inspection reads only the STEP assembly. Each record includes approximate
bounds in the original CAD frame, the occurrence path, its 3 by 4 placement
matrix (translation in millimetres), the source of the name and its
confidence. Check the assignments against the CAD model before meshing.

* Call ``region.add(g.STEPGeometry(...))`` once for each assembly or
  placement. Each instance can use a different file, placement and
  assignment table. Keep one cache directory and, in 2D, one global
  section coordinate for the mesh. The assembled solids are fragmented
  together so their shared faces conform. Repeated placements have
  separate entries in the STEP preview report.
* The reader normalizes STEP file units to millimetres. Set
  ``rotate_deg=(rx, ry, rz)`` for rotations around the CAD origin in
  ``rotate_order="xyz"`` order. Any permutation of these axes is valid.
  Set ``rotate_about="bbox"`` for the global assembly bounding-box centre.
  Apply the final translation with ``origin`` in global metres. All
  included shapes must fit inside the DG region.
* Use the STEPtoVoxel assignment CSV, including excluded rows, or a dictionary
  mapping **every** unique component name to a material ID or ``None``.
  Names use the toolbox's identifier normalization. Parts identified only
  through a file-order guess are rejected. The highest CSV priority wins
  at a volume overlap. Dictionary entries are applied in insertion order.
  STEP parts overlay native DG solids, which can supply a background layer.
* Complete scalar material entries in the CSV supply missing material
  definitions. Explicit definitions in the model take precedence. For a
  dictionary, declare the material or surface law yourself unless the name
  is built in. Free space fills unassigned regions.
* ``pec``, ``pmc`` and declared opaque impedance walls exclude the metal
  interior. The default preserves thickness. To collapse a plate onto one
  planar extremal face, pass for example
  ``sheet_faces={"PATCH": "z-", "GROUND": "z+"}``. The face is selected
  after rotation. Check that the intended electrical contact remains.
  A sheet can still produce very short edges near a feed. Compare the
  reported time steps as well as element counts.
* Keep port, source and receiver markers excluded in the assignments.
  Their bounds, bounding-box centres and identifiable normal axes are
  available in the report. In the :ref:`preview <dgtd-step-preview>`, ``port1`` is centred at
  (32, 34, 21.457) mm. Add the drive, termination and measurements
  explicitly. A geometry preview alone cannot establish antenna impedance
  or radiation performance.

Sections and repeated runs
^^^^^^^^^^^^^^^^^^^^^^^^^^

For a planar model use a single infinite upper extent and set ``section``
to the global cut coordinate in metres along that axis. For instance, the
:ref:`antenna preview <dgtd-step-preview>` uses z = 0.023746 m to cut
the substrate and coax. The patch
and ground are outside that plane. The solver assumes the resulting cross
section extends uniformly along z. Avoid tangential cuts and coincident
part boundaries. Omit ``section`` in 3D.

Use ``cache_dir`` to share identical meshes among jobs. The cache key
includes the STEP bytes, resolved assignments, placement, mesh controls,
refinement targets, meshing code and installed CAD package versions.
The solver recomputes its operators and time step after a cache hit.
Each archive contains numeric and string arrays plus the Gmsh file.
Leave ``cache_dir`` unset to disable the cache. Keep the STEP declaration
when changing mesh sizing or using adaptive refinement.

.. _dgtd-impedance2d:

Impedance walls on triangular meshes
------------------------------------

An opaque surface impedance can represent a good conductor whose skin
depth is too small to resolve in the mesh. The DGTD mesh follows the
conductor contour and omits its interior. Use the same ``SurfaceImpedance`` definition
on a standalone domain or a DGTD subgrid in either polarization.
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

An ``EigenmodePort`` line ending on a finite impedance wall uses its
complex impedance :math:`Z(f)` at every solve frequency. With the
:math:`\exp(i\omega t)` convention the outward flux term is
:math:`-i\omega E_w/Z` for TM or :math:`-i\omega ZH_w` for TE.
The ideal limits remain PEC and PMC. Stay inside the fit frequency band
of a dispersive wall. Lossy modes can have useful complex travelling-wave
coefficients while their power normalization is invalid.

For the flux and wall-state equations, see :ref:`dgtd-wall-theory`.
The :ref:`coupled update <dgtd-wall-verlet>` uses the same wall fit.

Output and verification
^^^^^^^^^^^^^^^^^^^^^^^

The HDF5 group ``/dgtd`` stores ``edge_names`` and ``edge_group`` to
identify the wall edges. The JSON dataset ``impedance_models`` records
the coefficients and fit information of each used law. The group
attribute ``impedance_sha256`` gives the corresponding model hashes.

Compare the calculated scattering width with a harmonic solution
in the :ref:`impedance cylinder example <dgtd-impedance-cylinder>`.

The regression tests in ``tests/dgtd/test_impedance2d.py`` also check
complex reflection from a plane termination, energy balance for several
wall edges on the same triangle, and isolation across a fitted plate.

.. _dgtd-execution:

Mesh size, field order and time stepping
========================================

Choose the frequency band and preview the mesh before committing to
a long run. Inspect the smallest elements at feed gaps and sharp edges.
They can set the stable time step even when most of the domain is coarse.

.. _dgtd-first-mesh:

Mesh generation
---------------

After defining the geometry, materials, feed and monitors, add
``DGTDMesh`` to the region. It specifies how finely Gmsh should divide
the field volumes into tetrahedra. The faces follow material interfaces
and metal walls. The monopole uses the ``coarse`` preset, a 7 GHz design
frequency and 20 points per circle for results up to 6 GHz. For a new model,
start with ``normal`` and set ``max_frequency`` to cover the analysis band.
Higher frequencies and slower-wave materials have shorter wavelengths
and need smaller elements.

.. _dgtd-geometry-order:

Geometry and field order
^^^^^^^^^^^^^^^^^^^^^^^^

The mesh size controls the spacing of the corners. The **geometry order**
controls how the edges and faces between those corners fit the CAD. For
example, a linear element spans a circular wall with a chord. A quadratic
element places a third node on the arc and bends the edge through that
node. The **field order** controls how many values of each field component
the solver advances inside a tetrahedron.

For native solids and ``.geo`` models, ``geometry_order="auto"`` follows
the field degree up to cubic. Both standalone domains and Yee subgrids
use this rule.

.. list-table:: Automatic geometry order for generated meshes
   :header-rows: 1
   :widths: 20 26 27 27

   * - Field order
     - Geometry
     - Nodes per tetrahedron
     - Nodes per triangle
   * - P1
     - Linear
     - 4
     - 3
   * - P2
     - Quadratic
     - 10
     - 6
   * - P3 through P6
     - Cubic
     - 20
     - 10

To study field convergence on a fixed quadratic geometry, keep
``geometry_order=2`` and vary ``field_order``. The following choice
uses ten geometry nodes and twenty values per field component in each
tetrahedron.

.. code-block:: python

   region.add(g.DGTDMesh(max_frequency=7e9, geometry_order=2))
   region.add(g.DGTDSolver(field_order=3))

Gmsh sizes and optimizes the corner mesh before placing the extra nodes
on the CAD. Straight elements retain the affine update. Curved elements
use the mapped volume and surface integrals and can require a shorter
time step. The coupling triangles on the six sides of a Yee subgrid
must stay affine. Check the mesh if a narrow gap or a tight bend produces
a folded tetrahedron. For generated meshes the mesher first tries to
restore a positive Jacobian with the boundary nodes fixed. A remaining
invalid element stops the build. Reduce the local size target or raise
``curvature_points`` to resolve the bend.

For a fixed ``.msh`` file, omit ``DGTDMesh``. The file determines the
geometry order at every field order. Each volume and its labelled surfaces
must use the same degree, and neighboring elements must share all nodes
along their common edges and faces. To require a particular file order,
use, for example, ``DGTDMesh(preset=None, geometry_order=2)``. A mismatch
raises an error. Use the original CAD to change the geometry order.

.. _dgtd-curved-cfl:

Mapped elements and the wave step
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A tetrahedron whose geometry nodes lie at
their affine positions uses the straight-element kernel, even in a
high-order mesh. For the remaining cells, gprMax integrates the volume
mass and derivatives with the local Jacobian of the map. The face
integrals use the physical surface area and outward normal at each
quadrature point. Applying the inverse volume mass to a face integral
distributes that flux over the receiving tetrahedron. These mapped
operators take additional memory and work on each curved cell.

Curvature can also shorten the stable step. Consider a curved element
:math:`K` and the straight tetrahedron :math:`A` with the same corners.
A narrow part of :math:`K` can produce a stronger boundary response or a larger field
gradient than the corner geometry suggests. For each shape, gprMax
computes two bounds over the scalar field space of degree :math:`p` on the
reference tetrahedron. The trace bound measures the field on all four
faces relative to the volume. The gradient bound measures its spatial
variation. In physical coordinates these are

.. math::

   T_K = \max_{u\ne 0}
     \frac{\int_{\partial K}|u|^2\,dS}{\int_K |u|^2\,dV},
   \qquad
   G_K = \max_{u\ne 0}
     \left(\frac{\int_K|\nabla u|^2\,dV}{\int_K |u|^2\,dV}\right)^{1/2}.

The empirical Courant estimate divides the straight-element wave step
by :math:`\max(1,T_K/T_A,G_K/G_A)`. The correction can only shorten
that estimate. Material loss, dispersion, absorbers, terminal loads and
the time integrator can impose further limits. Check convergence with
a smaller ``courant`` for strongly curved or poorly shaped cells.

Preview and mesh data
^^^^^^^^^^^^^^^^^^^^^

Follow the :ref:`monopole mesh preview <dgtd-monopole-preview>` to
inspect a feed in ParaView or Gmsh before running a transient.

Both ``DGTDDomain`` and ``SubGridDGTD`` write a VTKHDF unstructured grid
in global metres with ``geometry_only=True``. To see a PEC object inside
a PEC enclosure, use **Threshold** on ``CellRole`` with both limits set
to **1**. This selects the physical surface triangles. A value of **0**
selects volume tetrahedra and **2** selects the outer computational
boundary, including the Yee coupling surface of a subgrid. The gprMax
ParaView macro hides **Outer boundary** by default. Use its eye icon to
show the enclosure separately.

The macro overlays **DGTD wireframe** on the visible materials. This
layer extracts every tetrahedral edge from the VTKHDF file, including
interior edges. Toggle its eye icon to hide the mesh, or select it and
adjust **Opacity** and **Line Width** in the display properties. The
initial opacity decreases for denser meshes.

Native geometry retains the distinction between the domain boundary
and explicitly modelled walls. Imported subgrids use the resolved
``yee`` boundary assignment. For standalone Gmsh imports the exporter
recognises a complete axis-aligned box by checking the area covered on
all six bounding planes. Other imported surfaces remain visible as
physical surfaces. A wall coincident with a box face cannot be
distinguished from that face by this geometric check.

``CellDimension`` selects tetrahedra (3) or all labelled triangles (2).
``Material`` indexes the resolved material or boundary names in
``material_ids``. ``TagID`` preserves the original physical groups through
``geometry_tag_ids`` and ``geometry_tag_names``. The gprMax ParaView macro
creates named filters for these arrays.

The VTKHDF preview retains all geometry nodes. Quadratic meshes use VTK
quadratic tetrahedra and triangles, and cubic meshes use VTK Lagrange
cells. In ParaView, increase **Nonlinear Subdivision Level** to display
finer subdivisions of curved faces.

The geometry-only MSH contains the physical device and can be reimported
with the same scale and origin. When a port uses a matched guide, the solver
adds the backing tetrahedra after reading this mesh. The HDF5 output includes
the device and all auxiliary guides in global metres. To plot the device, use
the first ``dgtd.attrs["physical_tetrahedra"]`` entries of ``dgtd/tet``.
To plot one guide, use the zero-based ``first_tetrahedron`` and ``tetrahedra``
attributes under ``dgtd/matched_guides/portN`` to slice the same array.
On each DGTD ``eigenmode_ports/portN`` group, the ``Termination`` attribute
is ``"Matched"`` for an auxiliary guide and ``"Domain boundary"`` for a
physical feed.

In the HDF5 group ``/dgtd``, the attributes ``order`` and
``geometry_order`` record the field and geometry degrees. The attribute
``curved_tetrahedra`` counts the cells that need the mapped update.
``vertices`` contains every geometry node. ``tet`` and ``tri`` always
index the corner nodes. To reconstruct a curved element use ``tet10`` and
``tri6`` for quadratic geometry or ``tet20`` and ``tri10`` for cubic
geometry. Each row gives the zero-based indices into ``vertices`` for
one cell. The dataset attribute ``barycentric_nodes`` gives the reference
coordinates in the same order as the columns.

.. _dgtd-mesh-presets:

Mesh sizing presets
^^^^^^^^^^^^^^^^^^^

The preset's **elements per wavelength** sets the target size within a
material. The **interface factor** reduces that size at walls and material
jumps. **Growth** controls how quickly sizes recover away from them.
**Points per circle** controls how finely the mesh follows curvature.
These are sizing targets. A narrow gap can force Gmsh to use smaller elements.

.. list-table:: Physics-controlled presets for the default P2 field
   :header-rows: 1
   :widths: 36 18 18 14 14

   * - Preset
     - Elements per wavelength
     - Interface factor
     - Growth
     - Points per circle
   * - ``extremely_coarse``
     - 2
     - 0.90
     - 1.85
     - 8
   * - ``extra_coarse``
     - 2.5
     - 0.85
     - 1.70
     - 10
   * - ``coarser``
     - 3
     - 0.80
     - 1.60
     - 12
   * - ``coarse``
     - 4
     - 0.70
     - 1.50
     - 16
   * - ``normal`` (default)
     - 5
     - 0.60
     - 1.40
     - 24
   * - ``fine``
     - 6.5
     - 0.55
     - 1.35
     - 28
   * - ``finer``
     - 8
     - 0.50
     - 1.30
     - 32
   * - ``extra_fine``
     - 10
     - 0.45
     - 1.25
     - 40
   * - ``extremely_fine``
     - 12
     - 0.40
     - 1.20
     - 48

``very_fine`` and ``very_coarse`` are aliases for the corresponding ``extra_``
presets. Override ``elements_per_wavelength``, ``interface_factor``, ``growth_rate``
or ``curvature_points`` separately. ``min_size``, ``max_size`` and ``boundary_size``
are in metres. The monopole retains the coarse preset's wavelength target
and requests 20 points per circle to resolve the feed. Set ``max_frequency``
to the highest frequency of interest. Omit ``DGTDMesh`` when importing a fixed
``.msh``.

In a lossy medium you can also set ``elements_per_attenuation_length``.
For example, a value of 4 targets four edges over the distance in which a
wave's amplitude falls to 1/e. The smaller of this target and the wavelength
target determines the bulk size before the other size limits apply.
The material sizing record includes ``attenuation_length_m`` and
``limiting_scale``. An undamped Lorentz pole in the design band makes a
wavelength target undefined for that material. Use a fixed ``.msh`` or
specify the mesh sizes in a ``.geo`` file with ``DGTDMesh(preset=None)``.

For a refinement study, replace the ``DGTDMesh`` declaration inside
``add_monopole(region)`` with the one below. It limits the target near
material jumps and walls to 1 mm while allowing the bulk target to
follow the local wavelength.

.. code-block:: python

   region.add(g.DGTDMesh(preset="fine", max_frequency=7e9, boundary_size=0.001))

Solve
-----

With the mesh settings in place, ``g.run`` builds the model and advances
the electric and magnetic fields. ``TimeWindow(time=1.2e-9)`` records
1.2 ns of the monopole response. The solver chooses its internal time step from the mesh, material
properties and field order. Extending the time window gives a longer
record and more steps. If a changed antenna rings for longer, repeat the
run with a longer window and check that its spectrum has settled.

For a first run, you can omit ``DGTDSolver``. A standalone domain uses
P2 fields, with ten values per component and tetrahedron. On generated
meshes the default :ref:`geometry order <dgtd-geometry-order>` is then
quadratic. For a field convergence study, reuse a fixed ``.msh`` file
and vary ``field_order`` from 1 to 4.

The default ``time_integrator="auto"`` selects third-order Adams–Bashforth
with local time stepping (``"lts-ab3"``). A fine feed gap can then take
several steps while a larger tetrahedron in the surrounding air takes
one. The following declaration makes the standalone defaults explicit.

.. code-block:: python

   domain.add(g.DGTDSolver(field_order=2, time_integrator="lts-ab3", lts_levels=4))

The standalone solver assigns each tetrahedron the largest allowed step
from :math:`h,2h,4h,8h`, subject to its local stability limit. With four
levels (the default for LTS), these are :math:`\Delta t/8,\Delta t/4,\Delta t/2,\Delta t`
relative to the standalone output interval. A mesh can leave some levels
empty. Both sides of each TF/SF or modal launch sheet, the measurement
plane, the active backing PML and all terminal gaps use :math:`h`.
This applies to physical feed sections and matched extensions, hard and
resistive voltage sources, transmission lines and rational loads.
Set ``lts_levels`` from 1 to 4. One level gives uniform AB3. You can
also select ``time_integrator="ab3"`` or fourth-order Runge–Kutta
(``"rk4"``) for a uniform step. The default DG Courant factor is 0.25
for both AB3 methods and 0.75 for RK4. See :ref:`dgtd-curved-cfl` for
the geometric limit and :ref:`dgtd-subgrid-integrator` for a Yee host.

In the standalone HDF5 file, ``/dgtd`` records the fine step in
``integration_dt`` and the output interval in ``dt``. With
``lts_levels=L`` the output interval is :math:`2^{L-1}h` even if all
elements need the fine step. Set ``TimeWindow(time=...)`` to compare
the same physical duration across level counts. Reducing the number
of levels gives more frequent samples for a given fine step.

The ``lts_levels`` attribute records the configured limit for local
stepping. The ``element_time_stride`` dataset lists the actual step
multipliers in mesh order and ``slow_tetrahedra`` counts entries greater
than one. Compare the complex port amplitudes and ``time_loop_seconds``
with the RK4 result on the same mesh. A small slow group may save too
little work to cover the trace and history updates.

Both standalone and subgrid results store the resolved model in
``/dgtd``. Compare ``mesh_sha256``, ``order``, ``geometry_order`` and
``time_integrator`` first. The
``constitutive_axes_xyz`` attribute lists the three material laws and
their poles for each physical volume. The ``boundaries`` attribute maps
surface names to wall or interface IDs. For an impedance wall,
``impedance_sha256`` identifies its fitted model and the
``impedance_models`` dataset contains the coefficients. Changing a fit
can change the response even when the mesh and wall names are identical.
The ``testing/dgtd/compare_integrators.py`` script checks these attributes
and the physical recording window before comparing benchmark outputs.

For a broadband pulse, the standalone solver can check whether a longer
record still changes the measured spectrum. Set a generous maximum
``TimeWindow`` and add a convergence policy to the scene. In this
monopole example, the eigenmode port supplies its analysis band and the
NTFF monitor supplies its three radiation frequencies.

.. code-block:: python

   scene.add(g.Convergence(
       dft_tolerance=1e-3, energy_tolerance=1e-6, consecutive=3))

For a DGTD-only input, ``DGTDSolver(convergence=g.Convergence(...))``
also selects this policy. Use one form per scene. See :ref:`shared-convergence`
for frequency inference and the corresponding Yee outputs.

The solver checks two quantities. It compares the complex DFT at successive
checkpoints for the monitored receiver and terminal traces, port waves and
radiation surfaces. It also integrates electric and magnetic field energy
over the mesh and compares it to the highest energy observed at a checkpoint.
Both ratios must meet their tolerances for the specified number of consecutive
intervals after the drive has decayed. For dipoles and driven terminals,
an explicit stop time delays eligibility through the gate. Otherwise
the solver checks the applied Runge–Kutta stages and Adams–Bashforth
intervals, including pulses between recorded samples. The modal drive check
combines the spatial contributions of each launched mode before estimating
its decay. A weak delayed drive can therefore keep a run active.
A disabled generator leaves its passive load in place without extending
the gate. Each recorded receiver component, terminal voltage and current,
and incident and outgoing mode is checked independently. Hard-terminal
current uses completed samples through the preceding interval.

Passive networks must discharge their capacitor and pole states, even
when the terminal has no output request. Dispersive materials and
impedance walls must also decay. At each checkpoint gprMax compares
each stored state block's squared norm with its own previous maximum.
Use a fixed duration for an active network. A requested snapshot
delays stopping until its output time. The default check interval is one
period of the lowest positive monitored frequency. For a scene with only
receivers or lumped terminals, supply frequencies in Hz on the policy,
for example ``scene.add(g.Convergence(frequencies=(3e9, 4.5e9, 6e9)))``.

In the HDF5 file, ``Iterations`` gives the number of samples actually recorded.
``dgtd/convergence`` records the stop reason, requested and completed sample
counts, checkpoint times, field energy (``field_energy_J`` in 3D or
``field_energy_J_per_m`` in 2D) and both convergence ratios. The final
sample is checked even if it lies between regular checkpoints.
Port spectra and receiver histories use the completed record. A tapered NTFF
window keeps the weights defined by the requested maximum duration. For
bounded transients, a rectangular window makes the convergence comparison
particularly easy to interpret.

To run on CUDA, pass ``gpu=[0]`` to ``g.run`` for device zero.
See :doc:`accelerators` for installation and the :ref:`monopole
<dgtd-monopole-gpu>` for a complete call.

.. _dgtd-terminal-progress:

Reading the terminal output
---------------------------

Pass ``log_level=20`` to ``g.run`` for a summary of each model. Check the
physical bounds in metres, element count, geometry order, field order
and field degrees of freedom after meshing. A matched port may add
elements in its auxiliary guide.
The summary separates those elements from the physical domain. For a
study, the header identifies the active case and reports mesh reuse.

The standalone progress bar counts output samples, including the initial
fields at time zero. With local time stepping, one output interval can
contain several integration steps. The terminal shows the number of fine
steps per output interval and the maximum number over the requested run.
For example, an element with stride
``x4`` advances every four integration steps. The terminal lists how many
elements use each stride. In a coupled simulation the progress bar counts
Yee steps. Each DGTD region reports its own substeps per Yee half step.

When ``Convergence`` ends the run early, the bar closes at the completed
sample count. The summary compares that count with the requested window
and reports the last relative energy and change in the complex DFT.
The ``/dgtd/convergence`` group stores the check history. The
``time_loop_seconds`` attribute on ``/dgtd`` measures stepping time
separately from meshing and file output.

Use ``hide_progress_bars=True`` to keep the log without a live bar.
At log levels above 20, use ``show_progress_bars=True`` to request the
bar independently. Geometry previews and internal refinement pilots
have no transient bar. In a distributed solve only rank zero displays it.

.. _dgtd-domain-metal:

Running on Apple Silicon
------------------------

Install the Metal extra for Apple GPU support. In a source checkout,
use ``python -m pip install -e ".[metal]"``. Pass ``metal=True`` to ``g.run``
and leave ``DGTDSolver(backend="auto")`` at its default or select
``backend="metal"``. See the :ref:`monopole <dgtd-monopole-gpu>` and
:ref:`horn <dgtd-horn>` for both GPU options.

By default Metal advances DGTD fields in single precision with RK4, AB3 or
LTS-AB3. It supports P1 through P6 on straight and curved tetrahedra,
including dispersive materials, impedance walls, Cartesian PML, plane
waves, lumped terminals, rational networks and modal waveguide ports.
The GPU also computes refinement indicators, snapshot interpolation,
field energy, modal spectra and near-to-far-field integrals.

The CPU handles geometry, Gmsh meshing, waveform generation, final port
and study calculations and HDF5 output. Port modes default to CPU. Select
``mode_solver="metal"`` for the :ref:`GPU aperture solver <dgtd-cuda-modes>`.
Metal reduces energy, terminal spectra, modal spectra and radiation tiles
on the device. The CPU combines contributions from separate surface batches.

Check ``backend="Metal"`` and ``field_precision="single"`` in the
``/dgtd`` group of the output file. For double fields, pass
``metal=True, gpu_precision="double"`` to ``g.run``. This selects
``Metal+OpenMP``. The GPU uses integer operations to evaluate binary64
sums and products in triangular sparse operators, affine tetrahedral
volume terms and Runge–Kutta stages. The CPU shares those buffers for
face fluxes, curved elements, material histories, sources and diagnostics.
The cost of emulation and synchronization can exceed a CPU-only solve.
For a native FP64 reference, run the same mesh on CPU or CUDA.
See :ref:`dgtd-subgrid-metal` for a DG region inside a Yee grid.

.. _dgtd-mixed-precision:

Mixed field precision
---------------------

For a standalone CPU, CUDA or Metal solve, select

.. code-block:: python

   region.add(g.DGTDSolver(field_order=2, precision="mixed"))

The solver stores field values and Runge–Kutta residuals in FP32. Geometry,
material and aperture preparation, sparse operator coefficients, local
updates and modal projections use FP64 arithmetic. The default ``"native"``
uses double precision on CPU and CUDA. The mixed option is independent of
the Yee precision settings in ``g.run``. Distributed MPI solves
and DGTD subgrids keep their native precision. With ``metal=True``,
mixed storage selects the hybrid ``Metal+OpenMP`` operators. The
``operator_arithmetic`` attribute records the use of software binary64
on the GPU and FP64 on the CPU.

Mixed precision retains the usual integrator selection. For AB3 and
LTS-AB3 the 3D donor histories use FP32 unless required by dynamic walls.
Planar AB3 stores rate histories and evaluates them in FP64.

For planar runs the sparse operator reads FP32 state directly. On CUDA
and Metal, straight tetrahedra can also load FP32 fields directly for
Runge–Kutta stages and local time predictions. The Metal face and volume
kernels convert each input to binary64 before arithmetic. The AB3 fluxes
use the resulting FP64 interval means.

Check ``mixed_operator_buffer`` on the 3D ``/dgtd`` group before estimating
memory savings. A value of ``"none"`` identifies direct loads. A value of
``"double"`` indicates an additional FP64 field array for OpenMP or for
operators such as mapped elements, dispersive materials, PML, dynamic
walls, voltage constraints and radiation monitors. The ``field_precision`` and
``operator_precision`` attributes distinguish storage and arithmetic.
``final_fields`` is saved as FP32 for mixed solves.

Compare with a native solve on the same mesh, time step and integrator
before relying on small reflected fields or long resonant decays. Repeated
rounding can matter when a field increment is small relative to the stored
field. The CPU, CUDA and Metal comparisons in
``tests/dgtd/test_mixed_precision.py`` cover triangular and tetrahedral
transients, receiver traces and hard voltage constraints.

.. _dgtd-mesh-refinement:

Automatic mesh refinement
-------------------------

To refine a standalone domain or a DGTD subgrid, set
``mesh_refinement=True`` on its ``DGTDSolver``. You can keep the mesh
preset and size limits you already chose. For example, the
:ref:`inset-fed patch <dgtd-inset-refinement>` uses

.. code-block:: python

   # The preset sets the starting sizes across the model.
   region.add(g.DGTDMesh(preset="fine", max_frequency=10e9))
   # True adds one pilot to choose where to request smaller elements.
   region.add(g.DGTDSolver(mesh_refinement=True))

During ``g.run``, the solver builds the requested mesh and runs a short
P1 pilot on the ``extremely_coarse`` preset. The pilot keeps the production
geometry order, CAD and meshing frequency. By default it selects the
strongest 1% of eligible elements, excluding auxiliary guides and the main
DG absorbing layers. A standalone pilot uses RK4. A DGTD subgrid uses
LTS-Verlet on a separate copy of its Yee host, with the same host
excitation and time step.

* In 2D, the pilot tracks the peak gradient of the energy-scaled fields
  across all pilot samples, weighted by the square root of triangle area.
  On curved cells it integrates the squared physical gradient with the
  mapped area weights. A spatially uniform score shows no preferred
  location. A marked triangle at a wall places its target on the wall edge.
* In 3D, the pilot takes the RMS of the indicator over up to 33 field
  samples. The default indicator is magnetic divergence for a standalone
  domain and field gradient for a subgrid. Curved cells use physical
  volume weights for the mapped derivatives. Marks for a curved PEC
  edge or surface use the geometry nodes to follow the wall.
  The pass attribute ``unprojected_marks`` counts marked cells too far
  from the PEC target to contribute a size constraint. When the model
  also has remote dielectric features, choose
  ``indicator="gradient"`` to keep 3D targets at the marked cell centres.

Automatic pilot duration accounts for finite drive gates, sampled
waveform tables and an estimated diagonal transit through the slowest
material. Specify ``pilot_duration`` in seconds for delayed arrivals or
long ringdown. A 3D pilot or an hp pilot first checks the phase coverage
of its evenly spaced samples at known carrier and modal centre frequencies.
It staggers sample times when any phase would capture less than half
the carrier's mean square, when the carrier is unknown, or when drive
gates require additional samples. The HDF5 dataset
``mesh_refinement/pass_1/sample_steps`` records the selected zero-based
step numbers. Each later pass has its own group.

Gmsh regenerates the original CAD with local targets in addition to the
requested production sizes. The solver checks the resulting element count,
stable step and estimated work against the original mesh. It keeps the
last accepted mesh if the pilot has no localized signal, the proposed
mesh is unchanged or a budget is exceeded. The final simulation starts
from zero with the requested field order, time integrator, loads and
monitors. With fixed geometry, subsequent shots reuse that mesh.

The local scores identify field variation. Check convergence of the
quantity you need, such as a complex port response or a radiation pattern.
A short pilot can miss a delayed pulse or an unresolved feature. Increase
the pilot duration or resolution when needed. Use a named terminal gap
and a PML thickness in metres to hold these physical dimensions fixed.
Use a time window in seconds for equal-duration comparisons.

To change the defaults, replace the solver line above with this block.
The :ref:`monopole example <dgtd-monopole-refinement>` shows another
option for standalone models, adding ``DGTDMeshRefinement`` to the scene.
Choose one place to specify refinement.

.. code-block:: python

   # Run up to two 1 ns pilots. Each requests 0.7 mm elements
   # in the highest-ranked 1.5% of eligible cells.
   refinement = g.DGTDMeshRefinement(
       pilot_preset="coarse", pilot_duration=1e-9, max_passes=2,
       fraction=0.015, target_size=0.7e-3, max_work_ratio=2.0,
   )
   region.add(g.DGTDSolver(mesh_refinement=refinement))

Local refinement requires a mesh preset and geometry that Gmsh can
regenerate from native solids, a ``.geo`` file or a STEP model.
A fixed ``.msh`` file and CAD-only sizing cannot be refined. Geometry-only
previews show the requested mesh before the pilot.

In HDF5, ``/dgtd/mesh_refinement`` records the original mesh hash,
element count, smallest integration step, work limit and total
refinement time. Each ``pass_1``, ``pass_2``, … subgroup gives the
acceptance decision and reason. A completed pilot records its elapsed
wall time in ``pilot_seconds`` and stores the marked
cell centres in ``marked_centers`` and their ``scores``. Each row of
``targets`` gives the coordinates followed by the local size, all in
metres. An xy model stores (x, y, size) and a 3D model stores
(x, y, z, size). The mesh arrays directly under ``/dgtd`` belong to
the production solve.

.. _dgtd-mpi:

Distributed time stepping on CPUs and GPUs
------------------------------------------

Run a standalone DGTD scene with ``mpi4py`` and an MPI launcher.
Each rank advances its own elements. For a comparison with a serial
run, see :ref:`the lossy slab example <dgtd-mpi-example>`.

Choose ``DGTDSolver(time_integrator="rk4")`` and pass ``mpi=(2, 1, 1)``
to ``gprMax.run`` on each process. This divides the mesh into two groups
along x. Counts along x, y and z multiply to the number of participating
ranks. Use one partition along the invariant axis for a planar scene.
Set ``OMPThreads`` to the CPU threads available to each process.

For CUDA, give each rank the same list of visible device IDs. For example,
``g.run(scenes=[scene], mpi=(2, 1, 1), gpu=[0, 1])`` uses one GPU per
rank on a two-GPU node. Selection restarts on each node and cycles through
the list in local rank order. With ``gpu=True`` ranks cycle through all
visible devices. If the launcher exposes only one GPU to each rank, use
``gpu=[0]``. Ranks that share a device each need memory for their own
partition and CUDA context.

Rank zero builds the geometry, sorts element centres into balanced groups
and distributes the local operators. Ranks exchange neighbouring trace
values at every Runge–Kutta stage. Only entries needed by probes and
frequency transforms return to rank zero during ordinary time steps.
Snapshots and the final state collect all elements in the original mesh
order. The usual HDF5 result includes ``dgtd/mpi/element_rank`` for the
owner of each element and ``dgtd/mpi/halo_values`` for each rank's number
of incoming scalars per stage. Allow space on rank zero for the full mesh
and assembled output. For large selected absorption volumes, output
communication can account for a substantial share of run time.

For Metal, use ``g.run(scenes=[scene], mpi=(2, 1, 1), metal=True)``.
Each rank on the same Mac uses the default GPU and its own command
queue. Allow space for all partitions that share the device.

On CUDA and single-precision Metal each rank keeps its fields, material
histories and Runge–Kutta work arrays on the GPU. It packs face traces into host
buffers for MPI, so a GPU-aware MPI library is optional. Rank zero
evaluates the global probes on the CPU. The ``backend`` attribute on
``dgtd`` reports ``MPI+CUDA`` or ``MPI+Metal``. The ``cuda_device_ids`` or
``metal_device_ids`` attribute on ``dgtd/mpi`` lists the device for each rank.

For double precision on Apple Silicon, add ``gpu_precision="double"``
to the Metal call. Each rank exchanges double-precision traces and
shares its working arrays between OpenMP and the software binary64
kernels on the GPU. The output reports ``backend="MPI+Metal+OpenMP"``.

Use ``DGTDSolver(precision="native")``, fixed-duration RK4 and an affine
tetrahedral mesh (``geometry_order=1``) or a triangular mesh. The distributed solver
supports electric and magnetic dipoles, homogeneous lossless plane-wave
illumination, bulk poles, PML, receivers, snapshots, frequency-domain
NTFF, SAR and radiometry. It also supports standalone ``GPRStudy`` and
``PlaneWaveStudy`` cases. Ports, magnetic frills, layered illumination,
mixed precision, local time stepping, convergence stopping and coupled
subgrids require another execution mode. For independent scenes consider
the separate MPI task farm.

.. _dgtd-point-dipoles:

Dipoles, receivers and surveys
==============================

Place a ``HertzianDipole`` or ``MagneticDipole`` on a ``DGTDDomain`` or
``SubGridDGTD`` to drive the tetrahedral fields at a point in global metres.
In a coupled model, attach a dipole to the **region** for a DG source or
to the **scene** for a Yee source. Keep each source on its owning mesh for
the entire scan. For infinite lines on a triangular mesh see :ref:`dgtd-2d`.

Choosing the amplitude
----------------------

The DG waveform gives the current moment integrated over space. For a
``HertzianDipole`` this is the electric current times length in A m.
For example, 1 A along 5 mm corresponds to a waveform amplitude of
``0.005``. To match the moment of a Yee Hertzian dipole, multiply its
current amplitude by the Yee cell length along the polarisation axis.
A ``MagneticDipole`` uses a magnetic current moment in V m.
These values apply at every mesh size and field order.

Set ``polarisation`` to ``"x"``, ``"y"`` or ``"z"``. The waveform runs
from local time zero at the optional ``start`` time and is gated off after
``stop``. Both times are in seconds. On a full active interval RK4
evaluates the waveform at each stage. When a gate cuts a step, RK4 uses
the mean over that step so it can capture pulses between stages.
AB3 and Verlet also use interval means. Two-point Gauss quadrature
integrates only the active portion, then divides by the full interval
duration. This rule also applies to resistive voltage sources,
transmission lines and network drives. A hard source still constrains
the endpoint voltage. Source elements advance on the finest local time step.

Each source tests the element basis at its exact position and applies the
inverse physical mass matrix, including the Jacobian of a curved element.
On a shared face, edge or vertex the adjacent elements split the load
equally. Their constitutive laws must agree. Keep dipoles away from
material jumps, walls, PML elements and exterior faces. Place a receiver
away from the singular source to study convergence.

Receiver traces and reciprocity
-------------------------------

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

Standalone scan
---------------

Use ``SrcSteps`` and ``RxSteps`` to move a transmitter and receivers
between shots. See the :ref:`moving dipole <dgtd-moving-dipole>` for a
three-shot scan and the :ref:`buried pipe survey <dgtd-pipe>` for a
B-scan.

The initial shot uses the declared points. Each successive shot adds one
increment to the previous positions. ``SrcSteps`` translates the dipoles,
while ``RxSteps`` translates every ``Rx`` and both ends of each ``RxArray``.
Omit either step to leave those objects fixed. A standalone scan uses
the exact displacement in metres. The step applies independently of
the tetrahedron size. Fixed geometry reuses the mesh and updates the
source and receiver interpolation for each shot.

.. _dgtd-shot-data:

Reading each shot
-----------------

The HDF5 group ``/dgtd/point_sources/src1`` records ``Position``,
``component``, ``waveform``, ``start``, ``stop``, ``normalization`` and
``units``. Its ``elements`` dataset lists the zero-based tetrahedron
indices. Subsequent dipoles use ``src2``, ``src3`` and so on.
Standalone receiver histories are under ``/rxs``. A coupled model writes
host probes to ``/rxs`` and subgrid probes to ``/dgtd/rxs`` for one subgrid
or ``/dgtd/<id>/rxs`` for :ref:`multiple subgrids <dgtd-multiple-subgrids>`.
Each 3D DG receiver group records ``ReceiverTrace`` as ``lowest`` or
``average``. Trace merging requires the same convention across shots.
Older files without this attribute use ``lowest``.
Use the component dataset's ``SampleInterval`` and ``TimeSampleOffset``
in seconds. Coupled DG probes record both electric and magnetic fields
on the host output clock, even when the solver takes multiple internal
steps between samples.
For a B-scan, see :ref:`dgtd-bscan-merge`.

Field probes and snapshots
--------------------------

See :ref:`dgtd-moving-dipole` for a moving magnetic dipole and
receiver arrays in a fixed mesh.

To examine the field at a feed, place an ``Rx`` at its physical coordinates in
metres. DGTD evaluates the element polynomial at that point. On a shared
face, edge or vertex the probe uses the lowest-numbered element by
default. For equal weighting in a homogeneous interior, set
``DGTDSolver(receiver_trace="average")`` as described in :ref:`dgtd-point-dipoles`.
To measure a field jump across a material interface, put one probe on
each side.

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
groups in declaration order. The zero-based ``BuildIndex`` distinguishes
repeated names across runs with the same ``ReceiverLayout``. Check
``InPML`` before interpreting a field inside an absorbing layer.
Field datasets record ``Units`` in V/m or A/m. Electric and magnetic
fields have the same sample times. A snapshot samples the centres of the complete output cells
that fit between its bounds at the requested spacing. Values inside metal cutouts or outside the physical
mesh are NaN. Open the VTKHDF file from the run's ``_snaps`` directory in
ParaView, or select ``fileext=".h5"`` to read component arrays with h5py.

.. _dgtd-terrain:

Building soil, surface water and grass
--------------------------------------

A ground model has two parts. The **geometry** describes where the surface
and buried objects are. The **material law** describes how the electric
field responds in each part. The same shape filled with wetter soil can
produce a different travel time and a weaker echo because the material
stores and dissipates more electrical energy.

For a first model, start with a flat ``Box`` and one measured material.
Use a variable soil when the question involves changes in moisture,
surface texture or clutter. A random realization is a synthetic scenario.
A measured site needs measured parameters and a comparison against data.

Choosing soil materials
^^^^^^^^^^^^^^^^^^^^^^^

Use ``SoilPeplinski`` to assign a range of water fractions to a
``FractalBox``. The :ref:`ground preview <dgtd-ground-preview>` shows
how to create the region and inspect the resulting material assignments.

The material selection can also use ``MaterialList`` for a supplied
collection of media, ``MaterialRange`` for a range of bulk properties
or ``MaterialCrim`` for a mixture with a dispersive component. Use a
single material ID and ``n_materials=1`` to vary only the surface.

The generator builds a smooth spatial pattern from random numbers by
weighting the Fourier components with a power law. The exponent
``frac_dim`` changes the balance of large and small features. The positive
weights change how stretched these features are in each direction.
Neighbouring elements usually have similar moisture. Each triangle or
tetrahedron samples this pattern at its centre and gets one bulk law.
The bin boundaries follow the elements. The soil surface itself is fitted
by Gmsh.

Shape the surface
^^^^^^^^^^^^^^^^^

Use ``AddSurfaceRoughness``, ``AddSurfaceWater`` and ``AddGrass`` on the
same face of a ``FractalBox``. See the :ref:`surface declarations
<dgtd-ground-preview>` for a two-dimensional section.

* Roughness uses a separate random height pattern on one complete box
  face. The limits give absolute coordinates in metres. In 3D a
  triangulated surface joins the height samples. In 2D they form a
  broken line.
* The water level is an absolute coordinate within the roughness limits.
  Water fills depressions up to this level. Exposed high points remain dry.
* Each blade is a flat tapered inclusion extending into the soil. In 3D
  its horizontal orientation is chosen from the grass seed. The grass
  limits give absolute tip coordinates. With a flat surface at 10 cm,
  tips at 12.7 to 15.2 cm give blades 2.7 to 5.2 cm tall. Sites where
  the ground exceeds the maximum tip height are excluded. The roots
  extend up to one quarter of the blade height below it. In 2D each
  blade extends along the invariant axis. The built-in grass and water
  materials each have a Debye relaxation. Grass requires the positive
  side of the box.
* Keep the seeds and ``terrain_intervals`` fixed when refining the DG
  mesh. The default is eight roughness intervals per active direction
  and twice as many intervals in the moisture pattern. A new seed changes
  the arrangement. The DGTD and Yee generators use independent sampling,
  so matching seeds across solvers do not imply identical ground.
* Thin blades and small slivers left by water can control the stable time
  step and mesh cost. Inspect the geometry before a long simulation.
  In a subgrid, keep heterogeneous terrain clear of the coupling shell.
  See :ref:`dgtd-layers` for flat layers crossing that shell.

Illumination of a layered model
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

On CPU, CUDA and Metal, ``DiscretePlaneWaveAxial`` can cross several parallel
layers normal to the propagation direction. For example, with propagation
along x, use planes of constant x. Both sides of the total-field box must
agree on the same one-dimensional profile. A buried target or an irregular
surface can be entirely inside the box. Keep injection faces outside PML.
For an oblique wave use a single isotropic background and specify its
``material_id``.

The waveform specifies the incoming electric amplitude at the upstream
end. The first and last media extend away from the box. For lossy,
dispersive or layered illumination the solver evaluates the complex
impedance and propagation constant of each material, including its
electric poles. A reflection recursion accounts for multiple echoes.
An exponentially windowed inverse transform produces electric and
magnetic time histories at the mesh cuts. These are interpolated at each
field stage with the local first-arrival delay. This stores two histories
per distinct projected depth. A gated source must span at least one
waveform interval. Reduce the time step to check convergence for short
pulses. Incident-flux, scattering-width and RCS normalizations require
a uniform lossless reference medium.

Distinguishing objects made of one material
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Give a bulk solid a ``tag``, for example
``g.Box(p1=lo, p2=hi, material_id="sand", tag="sample")``.
Use names distinct from the material and wall IDs. In 3D the physical
volume name identifies the object, and the ``materials`` mapping gives its
material. In 2D the ``tri_tag`` and ``tri_tag_names`` datasets distinguish
objects that share a ``tri_group``. The preview also includes ``TagID``.
Use tags on filled volumes with one bulk material. Use the physical
surface groups to distinguish walls.

.. _dgtd-feeds:

Antennas and feeds
==================

The :ref:`coaxial monopole <dgtd-antenna>`, :ref:`microstrip patch
<dgtd-microstrip>` and :ref:`WR-90 horn <dgtd-horn>` show how the
feed geometry affects the measured reflection and radiation pattern.

Choosing a feed
---------------

Choose the feed according to where you want to measure reflection. A
short antenna gap gives one voltage and one current. A cross section of
coax or waveguide can carry several modes, each with its own incident
and reflected waves. Moving the reference from the gap to a plane in
the feed line also includes propagation along the intervening line.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 30 42 28

   * - Feed method
     - Use it when
     - Reference
   * - :ref:`Transmission-line port <dgtd-line-feed>`
     - You know the line impedance and incident pulse.
     - Antenna gap
   * - :ref:`Voltage source <dgtd-voltage-feed>`
     - You know the generator voltage and series resistance, or want to prescribe the gap voltage.
     - Antenna gap
   * - :ref:`Network terminal <dgtd-network-feed>`
     - A circuit drives or terminates the gap.
     - Circuit connection
   * - :ref:`Eigenmode port <dgtd-eigenmode-port>`
     - You model the feed geometry and need the fields or scattering amplitudes of individual modes.
     - Guide cross section

Add the feed to the ``DGTDDomain`` or ``SubGridDGTD`` that contains
it. The examples below call that region ``region``. The HDF5 paths below start
at the file root for a standalone run and at ``/dgtd`` for
a subgrid. For illumination from outside the antenna, see
:ref:`dgtd-scattered-plane-wave`.

.. _dgtd-terminal-geometry:

Choosing the feed geometry
^^^^^^^^^^^^^^^^^^^^^^^^^^

``VoltageSource``, ``TransmissionLine`` and ``NetworkTerminal`` use the same
placement rules. Suppose the mesh labels the air between two conductors
``feed_gap``. The conductors face each other along :math:`z`. Define the
waveform once, then choose one of the three feeds below.

.. code-block:: python

   gap = dict(gap="feed_gap", polarisation="z")
   region.add(g.Waveform(id="pulse", wave_type="ricker", amp=1, freq=4.5e9))

DGTD computes :math:`V=-L\langle E_z\rangle` from the gap length
:math:`L` along the polarization axis and the volume average of the field.
The name selects the entire physical group. The polarisation selects
the direction across it. If you also supply ``p1`` or ``p2``, DGTD issues
one warning naming the ignored endpoints and uses the named group.
An empty or unknown name is an error. A named volume keeps the feed cross section fixed during refinement.
The output ``Position`` is now the centroid of the selected region.

If you know the endpoints but have no meshed gap, give the two centres
of the end faces in metres. For example, this feed is 2 mm long.

.. code-block:: python

   gap = dict(p1=(0.040, 0.040, 0.030), p2=(0.040, 0.040, 0.032))

In 3D, DGTD automatically creates a **square current column** between
these points. The segment must be nonzero and parallel to one coordinate
axis. DGTD infers ``polarisation`` and checks any value you supply.
Reversing the endpoints reverses the voltage and current references.
The voltage is the volume average of the axial field times the signed
negative length. DGTD distributes current over the same cross section.

With just ``p1`` and ``polarisation``, DGTD centres a column on ``p1``
and sets its length to **one tenth of the free-space wavelength** at
the design frequency. The direction is the positive coordinate axis.
For example, at 3 GHz the length is 9.993 mm. Both placement methods
use the same rule for the width.

.. math::

   \lambda_0 = c_0/f_{\max},\qquad
   w = \sqrt{\pi}\,\lambda_0/100,\qquad A=w^2.

The square has the area of a circle of radius :math:`\lambda_0/100`.
DGTD limits the width to fit recognised PEC end faces and the spacing
between parallel automatic feeds. The design frequency comes from an
explicit ``DGTDMesh(max_frequency=...)`` or the source band. A standard
waveform contributes four times its carrier frequency. Changing a probe,
DFT bin, mesh preset or pilot resolution leaves the dimensions fixed.
With no available band, a two-point feed uses one quarter of its length
as its width. A one-point feed needs a frequency to define its length.

.. warning::

   DGTD warns when it infers feed dimensions. For a one-point feed the
   assumed length is 1/10 wavelength. A physical feed gap specified with
   ``gap`` and ``polarisation`` is usually preferable because its dimensions
   affect the input impedance. DGTD rejects a column that crosses a wall
   or extends outside the model. It never shortens the specified length
   to fit the mesh.

For native solids the mesh conforms to the column and preserves the
surrounding material definitions. On an imported mesh DGTD integrates
over the parts of tetrahedra inside the column. Affine cuts use polynomial
quadrature on the clipped volume. Curved cuts use deterministic numerical
integration and can require a fitted gap if the integral fails to settle.

The terminal output records ``P1``, ``P2``, their midpoint as ``Position``,
``GapLength``, ``FeedModel``, ``FeedWidth``, ``FeedArea``, ``FeedBounds`` and,
when available, ``FeedFrequency`` in SI units. The endpoint attributes
include both inferred end centres for a one-point feed. These 3D DGTD
rules apply to standalone domains and subgrids. FDTD and planar DGTD
retain their own placement rules.

.. _dgtd-feed-physics:

Why a physical feed needs a cross section
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Two points fix a path and give a direction for measuring voltage. They
do not specify the area carrying the current. Near a long, thin current
filament, Ampère's law gives :math:`H_\phi \simeq I/(2\pi r)`. The
magnetic energy per unit length in an annulus is then proportional to
:math:`\ln(r_{\rm outer}/r_{\rm inner})`. With no physical inner radius,
the computed field close to the source depends on how the mesh represents
the filament. An impedance measured at that same source can change even
when distant fields appear stable.

When the physical dimensions are known, use a **named volume**. For
example, in a vacuum gap between flat conductor faces use

.. code-block:: python

   region.add(g.Cylinder(p1=(0.040, 0.040, 0.030),
                         p2=(0.040, 0.040, 0.032),
                         r=0.001, tag="feed_gap", material_id="free_space"))
   gap = dict(gap="feed_gap", polarisation="z")

Fit the two end faces to the conductors. Preserve the material in the
gap and avoid cutting away metal. Use a tagged ``Box`` for a rectangular
contact, or an existing physical group for an imported mesh. The same
rule applies inside a 3D DGTD subgrid. Keep the whole feed away from the
subgrid boundary. For a 2D voltage terminal the corresponding region is
an area with the solver's extrusion convention.

For an axial prism of length :math:`L` and area :math:`A`, the voltage
and impressed current density use the same spatial weighting,

.. math::

   V = -\frac{1}{A}\int_{\Omega_g} E_z\,d\Omega,\qquad
   \mathbf J_{\rm imp} = \frac{I}{A}\,\hat{\mathbf z},\qquad
   -\int_{\Omega_g}\mathbf E\cdot\mathbf J_{\rm imp}\,d\Omega=VI.

For a uniform round current the magnetostatic field **inside** the
column varies as :math:`I r/(2\pi a^2)` and vanishes on the axis.
This local argument explains the regularisation. The full transient
also includes displacement current, conductor charges and fringing.

**Charge balance.** Current crosses the end faces with opposite outward
signs and has zero normal component on the sides of a straight prism.
The continuity equation :math:`\partial_t\rho=-\nabla\cdot\mathbf J`
still requires the terminal charges and any conductor return current
to balance. A line current can satisfy continuity with appropriate
endpoint charges. A finite area alone proves neither local charge
conservation nor a discrete Gauss law. The work identity above checks
the reciprocal coupling of the circuit and field.

For a tagged axial ``Cylinder`` with **linear** native DGTD geometry,
the mesher extrudes one inscribed polygon with ``curvature_points``
sides. This keeps side facets parallel to the current. A cylinder with
independently triangulated rings can have tilted side facets. Curved
native geometry and imported meshes retain their own geometry maps.
Hold the physical cross section fixed while refining the surrounding
mesh. Then check the circle resolution separately.

Small feeds can require fine elements and higher local field orders.
For standalone DGTD, use ``lts-ab3`` to reduce the impact on the global
step. For a DGTD subgrid, use ``lts-verlet`` to limit the extra work per
Yee step. These are the respective automatic choices. Both allow up to
four time levels. See :doc:`DGTD_feed_resolution` for the effect of
radius and order on accuracy and time steps, and :ref:`cst-feed-study`
for numerical tests and related methods.

.. _dgtd-line-feed:

Transmission-line port
^^^^^^^^^^^^^^^^^^^^^^

Use ``TransmissionLine`` to connect a matched, semi-infinite line
directly to the gap. The waveform gives the incident voltage
:math:`V^+` at the gap. The positive ``resistance`` sets the
characteristic impedance :math:`Z_0` in ohms.

.. code-block:: python

   region.add(g.TransmissionLine(**gap, resistance=50, waveform_id="pulse"))

The reflected voltage is :math:`V^-=V-V^+`. The current into the antenna
is :math:`I=(2V^+-V)/Z_0`. For example, a matched 50 Ω load returns no
wave, so the gap voltage equals the incident pulse.

The first line writes ``Vinc``, ``Iinc``, ``Vtotal`` and ``Itotal``
under ``tls/tl1``. To read its reflection spectrum from an open HDF5
file ``out`` for a standalone run, select the frequencies with adequate
incident signal and mesh resolution.

.. code-block:: python

   line = out["tls/tl1"]
   valid = line["valid_S11"][:].astype(bool)
   frequency = line["frequency"][:][valid]
   s11 = line["S11"][:][valid]

For a subgrid, use ``out["dgtd/tls/tl1"]``. Inspect ``source_valid``
and ``mesh_valid`` separately to see why a frequency was excluded.

When you specify ``start`` and ``stop`` on a transmission line, magnetic
frill or finite-resistance voltage source, the port also records
``Vgenerator_applied`` in volts. Each entry is the mean drive applied
over an integration interval. For a planar resistance this is a half-step.
The dataset's ``SampleInterval`` and ``TimeSampleOffset`` locate each
entry at the interval midpoint. The transform includes only intervals
completed by the final output sample.

``Vgenerator`` and ``Vinc`` retain their instantaneous output samples.
A short pulse can fall entirely between these samples. The incident
and total current spectra use the applied drive and the measured port
response so the pulse still contributes. Check the port attribute
``GeneratorSpectrumSampling="interval_mean"`` for this convention.
The incident signal and mesh validity masks still apply.

For lines, voltage sources and network port outputs, ``spectrum_limit=10``
stops the reported spectrum at the mesh limit for ten samples per shortest
wavelength. Change this number to select a different resolution. Use
``spectrum_limit="nyquist"`` to keep the full FFT including underresolved
frequencies. This leaves the resolution mask in place. Filter impedance
and admittance with ``valid_Zin`` and ``valid_Yin`` respectively.
A passive network can have a measurable impedance without a driven
reflection coefficient.

Magnetic frill on a PEC wall
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For a monopole extending from a PEC plane in the positive axial direction,
use ``MagneticFrillSource`` on a standalone 3D RK4 or AB3 domain.
The following feed sits on the bottom face at z = 0, in air.

.. code-block:: python

   base = (0.015, 0.015, 0)
   region.add(g.ThinWire(p1=base, p2=(0.015, 0.015, 0.016), radius=0.002))
   region.add(g.MagneticFrillSource(
       p1=base, polarisation="z", waveform_id="pulse", zcoax=50
   ))

The wire or axial PEC cylinder sets inner radius :math:`a`. The model
assumes the coax has the same uniform lossless dielectric as the aperture.
It uses :math:`b = a \exp(2\pi Z_0 / \eta)` for the outer radius, where
:math:`\eta` is the intrinsic impedance of that dielectric. The whole
annulus must lie on the fitted PEC wall. The magnetic load uses the
azimuthal field to measure current, with voltage :math:`2 V^+ - Z_0 I`.
Each wall triangle sampled by the aperture uses a centered PEC flux.
The drive itself covers only the annulus. Refine the antenna mesh to
check convergence of the feed current.
Inspect ``frills/frill1`` for both radii, the line traces and S11.
Use ``frill1`` as the port ID for power normalization.

.. _dgtd-voltage-feed:

Voltage source
^^^^^^^^^^^^^^

Use ``VoltageSource`` when the specified waveform is the generator’s
open-circuit voltage :math:`V_g`. With a positive series resistance
:math:`R`, the current into the antenna is :math:`I=(V_g-V)/R`.

.. code-block:: python

   region.add(g.VoltageSource(**gap, resistance=50, waveform_id="pulse", id="feed"))

A 1 V generator with 50 Ω series resistance delivers 0.5 V to a matched
50 Ω load. To reproduce the preceding line drive with this source, double
the waveform amplitude and set :math:`R=Z_0`. This factor of two matters
when comparing absolute fields from the two feeds.

Set ``resistance=0`` to impose the gap voltage during the drive interval.
For this hard source, ``reference_impedance`` sets the wave decomposition
for reporting :math:`S_{11}` and defaults to 50 Ω. A finite-resistance
source uses its series resistance. Read ``Vgenerator``, ``Vtotal``,
``Itotal``, ``Zin`` and ``S11`` under ``ports/feed``. Apply ``valid_S11``
to the reflection spectrum. For a hard source, use ``time_current`` for
the current samples if the run ends before a final current evaluation.

.. _dgtd-network-feed:

Network terminal
^^^^^^^^^^^^^^^^

Use ``NetworkTerminal`` for a frequency-dependent feed or load. In this
example the antenna sees a 50 Ω resistor in parallel with a 1 pF
capacitor. ``RationalNetwork`` defines the admittance and
``NetworkTerminal`` connects it to the gap.

.. code-block:: python

   region.add(g.RationalNetwork(id="rc", conductance=1 / 50, capacitance=1e-12))
   region.add(g.NetworkTerminal(**gap, network_id="rc", id="feed"))
   region.add(g.NetworkExcitation(terminal_id="feed", waveform_id="pulse"))
   region.add(g.NetworkPort(terminal_id="feed", reference_impedance=50))

Omit ``NetworkExcitation`` to leave a passive termination on a second
feed. Include ``NetworkPort`` to record voltage, current and spectra
under ``ports/feed``. Its ``reference_impedance`` sets the reporting
reference. The resistor and capacitor in ``RationalNetwork`` determine
the physical load. ``Inetwork`` is positive into the circuit. The solver
uses the opposite current direction for ``Zin`` and the wave amplitudes
at the antenna. Check ``valid_S11`` before plotting reflection.

.. _dgtd-eigenmode-port:

Eigenmode port
^^^^^^^^^^^^^^

Use ``EigenmodePort`` to excite or measure guided modes. In 3D, the
port solves Maxwell's equations on a triangulated cross section.
In :ref:`2D <dgtd-2d>` the aperture is a line. In both cases the solver
projects the time-domain fields onto the resulting modes. When only
port 1, mode 1 is driven, its reflected amplitude divided by its incident
amplitude gives :math:`S_{11}`.

DGTD solves the aperture at each requested output frequency. The
:doc:`Yee tracking guide <eigenmode_tracking>` describes a different
procedure that interpolates between anchors. For DGTD, see
:ref:`dgtd-open-verification` and :ref:`eigenmode-port-output`.
For large apertures, see :ref:`dgtd-cuda-modes` for the optional CUDA and Metal
mode solvers and their memory requirements.

Coaxial feed in the monopole example
""""""""""""""""""""""""""""""""""""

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
number of propagating modes. A standalone eigenmode port supports RK4,
AB3 and LTS-AB3. A subgrid supports Verlet and LTS-Verlet.

.. _dgtd-coherent-drives:

Driving several modes
"""""""""""""""""""""

A port can launch several of its measured modes at the same time. Declare
one excitation per distinct ``(port, mode)`` pair. For example, to drive
two propagating modes already declared on port 1 in quadrature, use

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
  using a ratio. Restrict power comparisons to ``power_wave_valid_S`` or
  ``power_wave_valid_active_S``. The raw complex ``incident`` and
  ``outgoing`` spectra remain available on every channel.
* For antenna normalization, incident power uses the driven modes only.
  Accepted power includes all propagating channels and their cross terms.
  The ``power_basis_valid`` mask separates transporting modes from
  evanescent diagnostics. Check ``power_matrix_valid`` before using
  ``power_matrix`` and ``electric_cross_power_matrix``. A failed
  verification on a transporting channel invalidates that power calculation.

.. _dgtd-open-verification:

Checking modal convergence and open guides
"""""""""""""""""""""""""""""""""""""""""""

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
:math:`|\Delta\beta|/\max(|\beta|, k_0)`. When modes form a group, the trial solve must recover
the same multiplicity. The solver checks the worst drift after matching
the complex propagation constants and the relative change in the
propagation operator on aligned subspaces. The larger value is reported.
Together these checks distinguish a change of basis from a split pair of
roots. Edge fractions measure the largest fraction of electric or magnetic squared norm on the outermost
elements. Adjust ``verification_overlap``, ``beta_drift_tolerance`` and
``edge_fraction_max`` via ``tracking_config``. Failed checks clear the
power validity mask. Verification solves count towards ``max_solves``.

Aperture mesh and modal order
"""""""""""""""""""""""""""""

Each triangle in the port aperture inherits the permittivity, permeability and electric and magnetic conductivities
of the adjoining volume. Continue the feed's cross section, material
distribution and conducting sidewalls through the backing. At an
impedance wall the aperture solver evaluates the surface admittance at
each frequency. The time-domain guide uses the assigned surface law.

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

On curved triangles the solver maps the transverse Nédélec functions
with the covariant Piola transformation, which preserves tangential line
integrals. It projects the resulting fields onto the DG trace using the
physical area element. The port also uses this area element to compute
modal power and tracking overlap. Impedance walls use the arc length
along the mapped rim.

Launching a higher mode in WR-90
""""""""""""""""""""""""""""""""

For example, a WR-90 guide has a 22.86 mm by 10.16 mm bore. For a straight
guide along +z with its reference plane at 30 mm, the following declarations
measure the first two modes and launch the second. The 15–16 GHz band is above
the first two modal cutoffs in an air-filled guide. The backing extends toward
smaller z. Set the DG mesh size to resolve the transverse field variation as
well as propagation in the guide.

.. code-block:: python

   region.add(g.EigenmodeBand(id="guide", fmin=15e9, fmax=16e9, points=5))
   region.add(g.EigenmodePort(port=1, direction="+", modes=(1, 2),
                              p1=(0, 0, 0.030), p2=(0.02286, 0.01016, 0.030),
                              matched=True))
   region.add(g.EigenmodeExcitation(port=1, mode=2, waveform="auto"))

Matched ports
"""""""""""""

With ``matched=True``, DGTD extrudes the reference triangles behind
the port, copies their material assignments and extends the conducting rim.
Each prism is split into tetrahedra. The extension connects to the device
only at the aperture. It contains a uniform launch section followed by a
Cartesian PML. For the WR-90 port above you can also specify each setting
explicitly. The enclosing port supplies its number.

.. code-block:: python

   region.add(g.EigenmodePort(
       port=1, direction="+", modes=(1, 2),
       p1=(0, 0, 0.030), p2=(0.02286, 0.01016, 0.030),
       matched={"length_cells": 30, "pml_cells": 12, "source_clearance_cells": 6},
   ))

.. note::

   DGTD rejects separate ``VirtualWaveguide`` declarations. When migrating
   from FDTD, move the settings into ``matched`` on the corresponding
   ``EigenmodePort``. The legacy FDTD Python and hash declarations will be
   removed in gprMax 5.0. See :ref:`legacy-virtual-waveguide`.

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

Tracking modes and choosing polarizations
"""""""""""""""""""""""""""""""""""""""""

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

Two checks can insert additional frequencies.

* The squared normalized overlap of the electric and magnetic fields
  tracks the identity of each mode. Both solvers scale the magnetic field
  by the free-space impedance. DGTD integrates these products over the
  aperture. An ambiguous match or a score below ``tracking_overlap=0.8``
  triggers a new solve between the two frequencies.
* At the arithmetic midpoint, the solver interpolates the fields and
  effective index, then checks the Maxwell equations with the materials
  and wall impedances evaluated there. It solves at the midpoint only if
  the residual exceeds ``midpoint_tolerance=3e-4``. A mode must carry
  forward power at both ends of the interval to enter this check.
  Intervals wholly outside the measurement band use ten times the tolerance.

Set ``tracking_config={"midpoint_refinement": False}`` on ``EigenmodePort``
to record the residuals without adding solves for interpolation error.
The overlap check stays active. ``max_solves`` limits additional adaptive
and verification solves. Required initial frequencies do not use this
budget. A loss of mode identity always stops the build.

The launch and ``EigenmodeFieldOutput`` use the complete set of solved
frequencies. S parameters remain on the original ``EigenmodeBand`` bins.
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
An undriven matched port uses the same auxiliary PML.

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
polarization direction selects the TE11 axes while TE21 keeps its angular
basis. A request targeting only TE21 raises a polarization error. Declaring
a pair with ``degenerate`` still requires the same polarization checks.

The default ``symmetry="auto"`` checks rotations and reflections of the
conducting rim, wall laws and material tensors at the solved frequencies.
It checks triangle connectivity and high-order geometry nodes separately.
For example, a rim with 32 identical segments
may have a mesh with only eightfold symmetry. The triangulation can then
give two polarizations slightly different propagation constants. When the
fields transform as a pair, the solver represents the requested polarization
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
also disables polarization selection.

For rotation-only symmetry, specify, for example, ``symmetry="C3"``.
The allowed finite planar groups are C1, Cs, Cn and Cnv for integer n ≥ 2.
An explicit group selects that subgroup of the aperture. Automatic detection
counts the vertices at maximum radius about the rim-vertex centroid and tests
only rotation orders dividing that count. Each possible mirror maps a chosen outer
vertex to a vertex in that same set, including itself.
The detector checks the DG face geometry at its original order, independently
of the FEM field order. A rim represented by a regular polygon has finite
rotational symmetry.

The search window uses the relative separation of the effective indices.
It defaults to ``1e-3`` for first-order ports and ``1e-5`` for higher
orders. For example, if a mesh check on a symmetric square guide shows
a relative split of ``3e-5`` that decreases with refinement, add
``tracking_config={"cluster_gap": 1e-4}`` to the port above. This expands
the list of candidate pairs. The field symmetry check still applies and
the eigenpair residual tolerance remains ``1e-7``.

Use ``degenerate=(1, 2)`` to require that the two requested modes form an
eligible group. If the port rejects the pair, check the cross section,
material axes and mesh resolution. A real material asymmetry can split
the modes even when the mesh is symmetric. To follow the split modes
individually, omit the polarization and group declarations and use
``symmetry=None``. Exactly repeated roots still use a reproducible basis.

Reading modal fields and scattering coefficients
""""""""""""""""""""""""""""""""""""""""""""""""

To inspect the modes on their triangular cross section, add the following
request and run with ``geometry_only=True``. In ``feed.modes.h5``,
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

.. code-block:: python

   region.add(g.EigenmodeFieldOutput(filename="feed", ports=(1,)))

The HDF5 arrays under ``eigenmode_ports/port1`` have one row per requested
mode and one column per frequency. In the WR-90 example, ``S[0]`` measures reflection
from incident mode 2 into mode 1, and ``S[1]`` measures reflection into mode 2.
Excite one port and one mode per run to build successive network columns.
Read ``beta_rad_per_m`` for phase and attenuation, ``tracking_overlap`` for
branch continuity, and ``coefficient_valid_S`` before interpreting a complex
ratio. Use ``power_wave_valid_S`` when interpreting its squared magnitude as a
power fraction. A lossy guide can have a well-defined complex reflection
coefficient and appreciable reactive modal flux. At those frequencies use
the complex coefficient for phase and amplitude comparisons. Leave out
frequencies with a false power flag when reporting reflected power or gain.
The ``mode_impedance`` array reports the transverse field impedance in ohms.
For a two-conductor TEM mode, ``line_impedance`` gives the circuit impedance
used to renormalize coaxial reflection to a specified reference such as 50 Ω.

.. _dgtd-cuda-modes:

GPU mode solves for DGTD ports
-------------------------------

Set ``mode_solver="metal"`` or ``mode_solver="cuda"`` on a DGTD
``EigenmodePort`` to solve the frequency-domain aperture problem on the
GPU. The ``metal`` and ``gpu`` arguments to ``g.run`` control time
stepping separately. The default aperture solver is
``"cpu"``, including when time stepping runs on a GPU. Both the scalar
line problem in 2D and the mixed vector problem in 3D support this option.
The :doc:`FDTD port <eigenmode_port>` uses the same solver with its own
Yee cross-section matrices.

Installation and use
^^^^^^^^^^^^^^^^^^^^

On macOS, the Metal aperture solver uses the default Metal device. It stores
each real and imaginary component as a pair of single-precision values and
keeps the original residual checks in double precision on the CPU. Its
precision is independent of the time-domain setting ``gpu_precision``.

.. code-block:: bash

   python -m pip install ".[metal]"
   python -m pytest tests/dgtd/test_metal_port_modes.py tests/dgtd/test_cuda_port_modes.py tests/dgtd/test_port_dielectric.py -k metal

For CUDA, use the same PyCUDA installation as for CUDA time stepping. The CUDA toolkit
must provide ``nvcc`` and a loadable cuSPARSE library with the generic
``SpSV`` interface. The port solver needs no separate finite-element package.
From a gprMax checkout, install the CUDA extra and run the port tests.

.. code-block:: bash

   python -m pip install ".[cuda]"
   python -m pytest tests/dgtd/test_cuda_port*.py tests/dgtd/test_port_dielectric.py --gpu-device 0

The mode solver follows the time stepper's CUDA device selection. Otherwise
it uses the current PyCUDA context or device 0 if there is no context.
It restores the caller's context on exit. Use ``CUDA_VISIBLE_DEVICES`` to
limit the visible devices. Missing libraries and failed solves raise errors.

In an existing waveguide model, supply the port on a meshed aperture and
keep the usual band, tracking and termination settings. For example,

.. code-block:: python

   region.add(g.EigenmodeBand(id="guide", fmin=9e9, fmax=11e9, points=9))
   region.add(g.EigenmodePort(
       port=1, direction="+", modes=(1,),
       p1=(0, 0, 0), p2=(0.02286, 0.01016, 0),
       element_order=2, matched=True, mode_solver="cuda",
   ))

At each frequency SciPy factors one shifted sparse matrix on the CPU.
gprMax uploads the two triangular factors and their permutations once.
CUDA reuses cuSPARSE solve plans. Metal applies the sparse triangular
factors with one SIMD group per right-hand side. Both reuse the factors
across Arnoldi steps, restarts and candidate expansions. The GPU stores the transverse basis, applies the
operator, reorthogonalizes each new vector and forms the refined trial
loads. The GPU recovers several candidates together before returning the
block of fields. The CPU solves the small projected problems, checks
the residuals of the recovered mixed fields, constructs physical fields
and assigns mode labels. Large line-mode overlap matrices can use either GPU backend.
Sparse triangular solves expose different amounts of parallel work on
different meshes. Even after GPU warm-up the CPU can be faster.
Compare several frequencies on the intended mesh and hardware before
selecting the solver for a long sweep.

Inspect ``CrossSectionModeSolver``, ``CrossSectionModeAlgorithm``, ``CrossSectionUnknowns`` and
``CrossSectionTransverseUnknowns`` in the port output to confirm the
solver, algorithm, mixed dimension and transverse vector length. A repeated eigenvalue
can produce a different basis for the same subspace. Compare propagation
constants, field subspaces and normalized observables.

Why the basis can be smaller
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Shen, Zha and Podilchak, *CUDA-Accelerated Refined Arnoldi Solver for
Periodic Electromagnetic Structures*, use a quadratic pencil for the
periodic 3D field. For their companion form, applying the shift-invert
operator to :math:`[v_1;v_2]` can be done by solving

.. math::

   (A_0 + \sigma A_1 + \sigma^2 A_2) w_1
     &= -(A_1 + \sigma A_2) v_1 - A_2 v_2, \\
   w_2 &= v_1 + \sigma w_1.

This halves the dimension of that sparse factorization. A general
quadratic problem can still have twice as many roots as field unknowns.
Representing both blocks in a shared orthonormal field basis is one way
to reduce Krylov storage.

For a straight DGTD aperture the propagation dependence is known.
With transverse electric field and scaled longitudinal potential the
eigenvalue is already :math:`\lambda=(\beta L)^2`. The mixed matrices are

.. math::

   A=\begin{bmatrix}K&0\\G^T&Q\end{bmatrix},\qquad
   B=\begin{bmatrix}M&G\\0&0\end{bmatrix}=J R,\qquad
   J=\begin{bmatrix}I\\0\end{bmatrix},\quad R=[M\;\;G].

For :math:`S=A-\sigma B`, the GPU solver iterates on transverse loads with
:math:`T=R S^{-1}J`. Given :math:`Ty=\mu y` with :math:`\mu\ne 0`, recover
:math:`x=S^{-1}Jy` and :math:`\lambda=\sigma+1/\mu`. Substitution gives
:math:`Ax=\lambda Bx`. This retains the longitudinal constraint even when
:math:`Q` is singular and avoids a dense Schur complement. The sparse
factorization has the original mixed dimension and the basis has only
the transverse dimension. The residual criterion uses the full equations,

.. math::

   \frac{\|Ax-\lambda Bx\|_2}{\|Ax\|_2+|\lambda|\,\|Bx\|_2}
       \leq \mathrm{residual\_tolerance}.

The usual cutoff checks, weak Gauss diagnostics and mode tracking still
apply. The port model assumes a uniform guide along the propagation axis.
A periodic Bloch cell requires its own volume formulation.

For up to 90 transverse unknowns, the GPU applies the shifted solves
and the CPU diagonalizes the full reduced matrix. Larger cuts use
restarted block Arnoldi. Given :math:`T V_m = V_{m+p} \bar H`, each
refined Ritz vector minimizes :math:`\|(\bar H-\mu \bar I)y\|_2` over
unit vectors :math:`y`, where :math:`\bar I` is the identity padded with
zero rows. The smallest right singular vectors give the coefficients
of the trial loads :math:`V_m y`. A repeated root uses independent
singular vectors so that both polarizations remain available.

Lossy guides can have a dominant mode far from the real axis. The sparse solvers
centre their searches over the material loss range and expand the set of
candidates when the current search radius is too small. Expansion reuses
the sparse factorization and stops with an error if the workspace limit
prevents coverage.

A reactive impedance wall can support a mode concentrated near the wall
whose propagation constant lies well outside the bulk range. On a line
aperture, the GPU solver uses the endpoint terms in the weak form to
enlarge the search interval. On a vector aperture, all iterative solvers
estimate transverse decay at the rim and allow for localization near two
walls at a corner. For strong inductive loading, a small projection of
the constrained operator on the CPU also estimates distant roots. These
estimates guide the choice of shift. Each returned eigenpair still has to
pass the full residual check. A small residual alone cannot establish that
the search found every higher-ranked mode. Check mode order and field
localization as the aperture mesh is refined.

Multiport and array studies
---------------------------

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

.. toctree::
   :hidden:

   DGTD_volume_dft

.. _dgtd-scattering:

Plane waves, absorbers and radiation
====================================

.. _dgtd-scattered-plane-wave:

Plane-wave excitation for scattering
------------------------------------

Place a total-field/scattered-field (TF/SF) box around the object to
illuminate it from a prescribed direction. Inside the box, the solver
advances the total electric and magnetic fields. Outside, it advances the
scattered fields. A closed NTFF surface outside the six injection faces
therefore measures scattering directly. This example illuminates a target
centred at (81, 81, 81) mm and records its bistatic radar cross section
(RCS) at two frequencies. Use a larger domain that leaves room outside
the NTFF surface for the absorbing layer.

.. code-block:: python

   region.add(g.Waveform(wave_type="ricker", amp=1, freq=3.5e9, id="pulse"))
   region.add(g.DiscretePlaneWaveAngles(
       p1=(0.045,) * 3, p2=(0.117,) * 3, theta=70, phi=35, psi=90,
       waveform_id="pulse"))
   region.add(g.NTFFSurface(p1=(0.030,) * 3, p2=(0.132,) * 3, id="scatter"))
   region.add(g.NTFFFrequencyTransform(surface_id="scatter", id="band",
                                        frequencies=[3e9, 4e9]))
   region.add(g.NTFFFarField(transform_id="band", id="cut", theta=[40, 70, 100],
                             phi=[35, 35, 35], outputs=["rcs", "Etheta", "Ephi"]))

The incident electric field follows the selected waveform at the upstream
corner of the box. For a uniform lossless medium the solver delays that
waveform at each surface point by the propagation time. Keep both sides
of each injection face in the same local material and clear of the PML.
For the axial illumination of layered soils and lossy or dispersive
materials on CPU, CUDA and Metal see :ref:`dgtd-terrain`. For RCS use a uniform
lossless isotropic background. Scatterers can use the DG volume and wall materials
described in :ref:`dgtd-geometry`. When building native geometry, Gmsh inserts the six
rectangles before meshing. An imported mesh must already resolve them as
interior triangle faces. The uniform lossless TF/SF source works with every
time integrator available on its region on CPU, CUDA and Metal.
The output ``ntff/scatter/frequency/band/far_field/cut/fields/rcs`` is
in square metres. Its normalization uses the incident spectrum evaluated
at the centre of the TF/SF box with the same window as the surface fields.
Use one plane-wave excitation per RCS run. The closed NTFF box must strictly
enclose the physical scatterers, including conducting sheets and the faces
of excluded PEC, PMC and impedance solids. Keep its integration elements
clear of the domain absorber and any port backing PML.

Both frequency and direct-time observations must strictly enclose
each active TF/SF box. A wave with zero amplitude or zero study
scale retains its original declaration index and is skipped when
choosing an incident reference. If illumination uses a layered or
dispersive profile, you can request raw fields on a suitable exterior
surface. RCS and planar scattering width require a single homogeneous,
lossless reference wave. Symmetry-completed surfaces cannot supply an
RCS reference. Their ``rcs_valid`` entries are false when present.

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
incident electric polarization projected into the observation plane. Along
the incident electric axis, the incident magnetic polarization fixes the
cross-polar axis. The two components sum to total RCS.

The incident mask measures illumination bandwidth. To measure numerical
scattering at a deep null, repeat the run with the target replaced by the
background material and compare both polarizations at the same angles.
The :ref:`sphere driver <dgtd-sphere>` accepts ``--empty`` and records the maximum residual RCS
in each cut pair for every valid frequency.

Absorbing boundaries
--------------------

Add ``PMLThickness`` to a standalone domain to place a **perfectly
matched layer** (PML) around its exterior. Outgoing waves lose amplitude
as they cross the layer. Its thickness is part of the box dimensions
specified by ``DGTDDomain``.

The :ref:`monopole <dgtd-antenna>` uses a 60 mm box with a 9 mm
exterior layer on all six sides. That leaves 21 mm of physical space
on each side of the antenna origin. A six-entry ``thickness_m`` can set
different depths in the order :math:`x_-,y_-,z_-,x_+,y_+,z_+`.

.. code-block:: python

   domain.add(g.PMLThickness(thickness_m=0.009))

To give the top layer a depth of 12 mm in a different model, replace the
scalar with ``(0.009, 0.009, 0.009, 0.009, 0.009, 0.012)`` and check the
clearance from the sampling surface. Specifying metres keeps the absorber
depth fixed when refining the mesh. A matched port has its own absorber in
the auxiliary guide.

.. _dgtd-pml-profiles:

Grading an absorber
^^^^^^^^^^^^^^^^^^^

The native 2D and 3D solvers use Cartesian UPML. The default cubic taper
works with a physical depth in metres. To change the taper, add a
``PMLCFS`` to the DG domain. Omitting ``profile_id`` sets its global
profile. Choose ``constant`` or a polynomial from ``linear`` through
``octic``. The ``forward`` direction increases conductivity towards
the terminating wall. The ``reverse`` direction puts the highest
conductivity near the entrance. A smooth rise from zero usually gives a
smaller reflection from the discretized layer.

.. code-block:: python

   domain.add(g.PMLFormulation("UPML", id="feed"))
   domain.add(g.PMLCFS(
       profile_id="feed",
       alphascalingprofile="constant", alphascalingdirection="forward",
       alphamin=0, alphamax=0,
       kappascalingprofile="constant", kappascalingdirection="forward",
       kappamin=1, kappamax=1,
       sigmascalingprofile="quartic", sigmascalingdirection="forward",
       sigmamin=0, sigmamax=None,
   ))
   domain.add(g.EigenmodePort(
       port=1, p1=(0, 0, 0), p2=(0.02286, 0.01016, 0), direction="+", modes=1,
       matched={"pml_profile": "feed"},
   ))

Put the matched port's profile
on the DG region that owns it, including in a coupled run. A named guide
can use a different taper from the exterior.

``sigmamin`` and ``sigmamax`` are in S/m. The corresponding stretch rate
is :math:`\sigma/\epsilon_0`. With zero minimum and automatic maximum
(``None``), changing polynomial order preserves the integral of the
continuous damping profile. Stronger damping may reduce the time step.
DGTD accepts one term per profile, with :math:`\alpha=0` and
:math:`\kappa=1`. Shifted or multipole RIPML belongs to the Yee solver.

Fitted interior slabs
^^^^^^^^^^^^^^^^^^^^^

A standalone domain may also place a one-axis absorber inside the
physical region. This example creates a load open at ``x=0.030`` m,
with its strongest damping at ``x=0.045`` m. The slab is filled by the
materials already present.

.. code-block:: python

   domain.add(g.PMLSlab(
       p1=(0.030, 0.015, 0.015), p2=(0.045, 0.045, 0.045),
       maximum_face="xmax", profile_id="feed", id="load",
   ))

Native CAD imprints the entrance and adds PEC plates on the four sides
and far end. In 2D use an infinite upper extent along the invariant
axis. The planar slab then has two sides and one far end. For imported
Gmsh geometry or a supplied mesh use ``build_pec=False``, supply the
enclosure and ensure that facets conform to the slab bounds. Exposed
sides can cause reflection or instability. Slabs must fit wholly in the
physical mesh and cannot overlap each other or another PML. Keep probes,
sources and measuring surfaces clear of all absorbing elements. Check
the mesh resolution in the direction of damping and compare a thicker
or more finely meshed slab when measuring small reflections.

HDF5 stores custom profiles under ``dgtd/pml``. For this example
``dgtd/pml/slabs/load/elements`` identifies the triangles or tetrahedra
in the absorber. Each terminated modal port stores its resolved grading
under ``pml``.

.. _dgtd-ntff-flux:

Far field
---------

The monopole example uses a near-to-far-field (NTFF) transform to
calculate its radiation pattern from fields on an ``NTFFSurface``.
Each active rectangle of the box must follow interior mesh faces. With
native solids and STEP geometry, gprMax fits the rectangles during mesh
generation. For imported Gmsh geometry,
partition the air at the observation box before meshing. The
:download:`horn CAD file <../../examples/dgtd_subgrid/horn/dgtd_horn.geo>`
shows how to add an interior shell. If a fixed mesh lacks matching
triangles, the error identifies the face and its covered area.

Each triangle contributes once. At each synchronized sample the solver
matches the nodes on both sides and forms equivalent electric and
magnetic currents. Let :math:`\mathbf n` point out of the box, let
:math:`\langle u\rangle` denote the arithmetic mean of the two traces
and let :math:`[u]=u_\mathrm{inside}-u_\mathrm{outside}`. With local wave
impedance :math:`Z` the standalone upwind currents are

.. math::

   \mathbf J^* = \mathbf n \times \langle\mathbf H\rangle -
                  \frac{[\mathbf E_t]}{2Z}, \qquad
   \mathbf M^* = -\mathbf n \times \langle\mathbf E\rangle -
                  \frac{Z[\mathbf H_t]}{2}.

Only tangential field jumps contribute. A DGTD subgrid uses the
centered currents, retaining the two cross products alone. In 2D the
same choice of trace supplies the scalar and its normal derivative on
each contour edge.

Place the closed ``NTFFSurface`` in a homogeneous, lossless region between
the antenna and the exterior absorber. Put every active point source
strictly inside the box, including driven network terminals. Check
the full source path when scanning. A source on the box is ambiguous.
The monopole's box has a half-width
of 18 mm, leaving 3 mm to the inner PML edge. The example inserts a vacuum
box of half-width 20 mm before adding the conductors. This partitions the
mesh so that the tetrahedra on both sides of the observation surface
stay clear of the absorber.

``NTFFFrequencyTransform`` samples the surface fields. ``NTFFFarField``
specifies angular cuts and field components. Here :math:`\phi=0^\circ` and
:math:`\theta` runs from the positive to the negative antenna axis.

.. literalinclude:: ../../examples/dgtd/coaxial_monopole/monopole.py
   :language: python
   :pyobject: add_radiation_cut

To request a second cut at :math:`\phi=90^\circ` from the same surface
transform, add a second far-field object with its own ID. Both cuts then
use the same phase origin and frequency samples.

.. code-block:: python

   theta = np.arange(0, 181, 5)
   region.add(g.NTFFFarField(id="cut_yz", transform_id="ff", theta=theta,
                             phi=np.full(theta.shape, 90.0), outputs=("Etheta", "Ephi")))

The equivalent-current transform accumulates four tangential components
per face node and frequency. CUDA uses complex doubles and Metal uses
compensated complex single-precision sums. For a P2 triangle with six
nodes, either backend uses 384 bytes per frequency for these sums.
Additional angular cuts share the same transform. The frequency group
records the spatial ``trace``, ``sample_count``, ``sampling_interval``,
``sampling_offset`` and ``accumulator_bytes``. This byte count excludes
mesh data, projection buffers and other device allocations.

For 3D directivity or efficiency requests, the far-field group includes
``radiated_power``, ``maximum_directivity``, ``maximum_directivity_dbi`` and
the corresponding ``maximum_directivity_theta`` and
``maximum_directivity_phi`` angles in degrees. As in FDTD, the peak at
each frequency includes the spherical quadrature and the directions in
that request. A peak can lie outside the plotted cut. Only the quadrature
contributes to radiated power. Its orders and the enclosure radius are
stored as attributes. A zero-power pattern has no defined peak or angles.

.. _dgtd-radiation:

Time histories, finite-distance receivers and saved surfaces
------------------------------------------------------------

A tetrahedral domain or subgrid can place several radiation requests on
the same box. Keep it clear of sources, absorbing layers and walls. For
a homogeneous exterior, enclose every scatterer and material contrast.
For a layered exterior, the material on the box and outside it must follow
the declared stack. A face may cross layer interfaces but should never
lie along one.

An equivalent-current frequency transform with an explicitly omitted
face warns about incomplete radiation data. An external feed must lie
beyond an omitted face and fit within its transverse bounds. Keep the entire
automatic feed volume or named gap on the same side of the opening. Symmetry images and a specified terminating PEC plane provide
their own closure.

In this example a source near the origin radiates into a homogeneous
background. Coordinates are global metres. The finite-distance receiver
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

The Kirchhoff surface integral (KSIR) uses the arithmetic mean of each
field and the mean of its two normal derivatives. The solver
differentiates each element polynomial separately and uses the same
outward box normal on both sides, including on curved elements. The
frequency group reports ``normal_derivative_jump_rms``, the area-weighted
root mean square of the difference for each frequency and field
component. With ``save_surface_dft=True``, inspect
``surface_dft/normal_derivative_jump`` for the signed difference at every
quadrature point. Large jumps indicate where to check mesh convergence.

Place every receiver strictly outside a closed box. For points very close
to a face, check convergence under mesh refinement because the Green
function varies rapidly. Use ``KSIRFrequencyRxArray`` and
``KSIRTimeRxArray`` for Cartesian samples or ``KSIRFrequencyRxSpherical``
and ``KSIRTimeRxSpherical`` for radius and angles relative to the box
origin. Finite-distance outputs keep the physical spreading and delay.
``NTFFTimeFarField`` and its array variant report range-normalized
waveforms using the equivalent currents on the closed surface.

The fields share the DG output clock. With CUDA or native Metal, the GPU
projects both traces and, for KSIR, their outward derivatives.
It keeps a short history and deposits delayed contributions into the
receiver or far-field time bins, including layered far fields. The host
reads the completed signals. Allow time for the pulse
to cross the box and for any internal reflections to decay. Check
``terminal_decay_ok`` in the output before interpreting the final samples.

Under ``ntff/box`` the example writes ``time_far_field/pulse``,
``time/rx1``, ``frequency/scan/receivers/rx1`` and
``frequency/scan/far_field/cut``. Each contains a ``fields`` group.
Time series use receiver or direction as the first dimension and time as
the second. Add each receiver's ``time_origins`` offset to ``times``
when using ``first_arrival``. Frequency results have shape
``(frequency, point)`` or ``(frequency, direction)``. Prefix paths
with ``dgtd/`` for a DG region coupled to a Yee host.

Checking antenna power
^^^^^^^^^^^^^^^^^^^^^^

For gain or efficiency, associate every measured port, including passive
loads, with ``NTFFAntennaPorts`` or ``KSIRAntennaPorts`` and use a rectangular
window. Use one ``NetworkPort`` per excited network terminal. Exclude
additional dipoles, plane waves and external drives from this calculation.
Raw far fields and directivity can be requested independently.

The far-field group's ``port_power`` arrays identify each port and give
its incident and signed accepted powers at the transform frequencies.
A passive load can absorb power and thus contribute negative accepted
power. Only active feeds contribute external incident power. Inspect
``mesh_valid``, ``terminal_valid`` and ``source_valid`` before comparing
``gain_valid`` and ``realized_gain_valid``. The incident reference includes
the peak of each driven terminal's stored spectrum, even for a single
requested frequency. When a gated feed stores ``Vgenerator_applied``,
the antenna and absorption calculations use that history and its fine
sample times to include pulses between output samples. The solver evaluates each
terminal's wavelength resolution at the requested frequencies, including
between native FFT bins. A near-zero net accepted power can invalidate
gain while realised gain remains defined.

With ``save_surface_dft=True`` on a closed homogeneous box, the frequency
group stores ``net_surface_power`` in W s². This is the integral of the
real outward Poynting flux from the sampled field phasors, including
their common pulse-transform scale. The far-field group reports
``radiated_minus_surface_power`` when it integrates the pattern, and
``port_power/surface_minus_accepted_power`` when it computes gain or
efficiency. On a lossless antenna these differences help locate a
power imbalance. Test longer records and mesh refinement. In a lossy
antenna the region inside the box can absorb part of the accepted power.

Layered radiation
^^^^^^^^^^^^^^^^^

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

Reevaluating the angular grid
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

With ``save_surface_dft=True``, choose new directions or a new phase
origin after a run. Frequencies are fixed by the saved transform.
For a coupled simulation with a single DG region, pass ``"dgtd/ntff/scan"``.
With multiple regions, include the region ID, for example
``"dgtd/right/ntff/scan"``. Older 3D DGTD files may need an explicit
``origin`` in metres.

.. code-block:: python

   result = g.evaluate_saved_surface_dft("run.h5", "scan", [15, 45], [0, 90])
   ez = result.range_normalized_fields["Ez"]  # two frequencies, four directions

The result contains Cartesian E and H for the Cartesian product of the
angles in degrees. A 3D equivalent-current, KSIR or layered transform uses
the range factor :math:`r\exp(+j k r)` with the observation wave number.
The 2D cylindrical transform uses :math:`\sqrt{r}\exp(+j k r)` and
requires directions in the active plane. The other features in this
section require a tetrahedral model.

Completing a symmetry-reduced box
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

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
RCS normalization needs a full model. For a layered transform, use
reflection planes perpendicular to the material interfaces.

.. _dgtd-hp:

Local field order and hp refinement
===================================

Use smaller elements (h) to fit a short geometric feature or resolve a
rapid field variation. Use a higher polynomial degree (p) on larger
elements that still have a smooth but under-resolved field. Keep the
geometry order (q) fixed when comparing field orders on a curved boundary.

For a model whose ``DGTDDomain`` or ``SubGridDGTD`` is named ``region``,
replace its mesh and solver declarations with these settings to
compare against a uniform P3 reference.

.. code-block:: python

   import gprMax as g

   region.add(g.DGTDMesh(preset="normal", max_frequency=3e9, geometry_order=2))
   region.add(g.DGTDSolver(
       field_order=3,
       hp_refinement=g.DGTDHPRefinement(min_order=2, refine_fraction=0.35),
   ))

This chooses P2 or P3 on the original mesh. Add
``mesh_refinement=True`` to the same solver to allow local remeshing.
The two decisions share one short P2 pilot per pass. Use only
``mesh_refinement=True`` for the original P1 pilot and uniform production
degree. Neither pilot advances the production clock. The final mesh and
degrees stay fixed throughout the transient.

A pilot samples up to 33 field states. It measures the energy lost by
projecting P2 fields onto P1 in each physical cell, and the jumps of
tangential electric and magnetic fields on shared faces. The jump
integral uses physical edge lengths in 2D and face areas in 3D, with
mapped tangents and normals on curved elements. gprMax divides each
cell's sum by its perimeter or surface area. Normal field jumps at
dielectric interfaces do not enter this jump term. A large
unresolved fraction flags a cell for possible h refinement. Among
smoother cells, the selection favors a large inradius relative to the
local wavelength and a strong residual. Results transfer to the
nearest pilot element of the same material. Quiet or unsampled regions
use the optical size estimate. The scores are heuristics. Check the
quantity of interest against a finer reference over the same physical
time and frequency band.

The :ref:`buried-pipe comparison <dgtd-hp-examples>` measures how
the minimum field order affects the received echo.

.. _dgtd-hp-settings:

DGTDHPRefinement
----------------

``hp_refinement=True`` is shorthand for ``g.DGTDHPRefinement()``.
``field_order`` sets the maximum polynomial degree. Standalone CPU,
CUDA and Metal runs accept P1 through P6. Yee subgrids support P1 through P4.
Use the following controls to adjust the policy.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 25 16 59

   * - Argument
     - Default
     - Meaning
   * - ``min_order``
     - ``None``
     - Automatic selection uses P2 for a P3 through P6 ceiling and P1 otherwise. Explicit maps allow P1 by default.
   * - ``refine_fraction``
     - ``0.2``
     - Fraction of unprotected cells eligible for promotion to the maximum degree, rounded up. A frequency constraint can raise more cells.
   * - ``smoothness_threshold``
     - ``0.1``
     - Maximum unresolved energy or jump fraction for promotion. Higher values allow less smooth cells to receive a higher order.
   * - ``max_dof_ratio``
     - ``1.0``
     - Upper bound on active field unknowns divided by those of the uniform maximum order on the same mesh. The budget includes protected cells. It excludes auxiliary histories and workspace.
   * - ``resolve_frequency``
     - ``None``
     - Optional positive frequency in Hz for automatic selection. Require ten polynomial intervals per wavelength using local edge lengths and material properties at this frequency. Check other frequencies separately in dispersive media.
   * - ``pilot``
     - ``True``
     - Set to ``False`` for geometry and wave-speed ranking alone. A separately requested mesh refinement still uses its P1 pilot.
   * - ``orders``
     - ``None``
     - Integer vector in physical mesh order, or a callable returning that vector. Supplying it disables automatic degree selection. Use a callable if the mesh may change.
   * - ``protect``
     - ``None``
     - Optional callable returning one boolean per physical element. True forces the maximum degree, including for explicit maps.
   * - ``selector``
     - ``"legacy"``
     - Keep the original optical-size and residual ranking or choose ``"cost"`` for estimated squared error reduction per unit of work. The latter requires automatic orders.
   * - ``max_work_ratio``
     - ``None``
     - For ``selector="cost"``, a positive fraction up to one of the estimated uniform maximum-degree work on this mesh. Omit it to match the legacy work estimate.
   * - ``cost_profile``
     - ``None``
     - Measured compact CUDA or Metal profile for affine, native-precision 3D runs. Match the file to RK4 or LTS-AB3. Requires ``selector="cost"``.
   * - ``auto_lts_levels``
     - ``False``
     - For a calibrated LTS-AB3 run, pick the cheapest predicted time-tier limit up to ``lts_levels`` after allocating degrees.
   * - ``neighbor_weight``
     - ``None``
     - Nonnegative multiplier on mixed-order face transfers. The default is one with a profile and zero otherwise. Set one without a profile to count trace arithmetic.
   * - ``work_reference``
     - ``"legacy"``
     - Set ``"arithmetic"`` to match the original cost selector under the new prices and include its map among the candidates. Use this instead of an explicit work ratio.
   * - ``pilot_cache``
     - ``None``
     - Directory for reusable forward pilot energies across independent solves. Requires automatic orders and an enabled pilot.
   * - ``pilot_group``
     - ``None``
     - Explicit name for a representative pilot shared across different excitations. Requires a cache directory. Omit for exact reuse.
   * - ``goal``
     - ``None``
     - With ``selector="cost"``, weight the estimate for ``"receivers"``, ``"ports"``, ``"s_parameters"`` or ``"all"`` (receivers and ports).
   * - ``goal_radius``
     - ``None``
     - Positive length in metres controlling the spread of observation sensitivity. The default is twice the median longest physical element edge.
   * - ``goal_strength``
     - ``8.0``
     - Positive multiplier for the normalized observation sensitivity. The largest multiplier on the squared error estimate is one plus this value.

Both callbacks receive an array of shape ``(K, 3)`` containing mapped
element centres in metres. In a 2D model the invariant coordinate is
zero. For example, to choose the degree explicitly and protect a feed
neighbourhood in the xy plane, use

.. code-block:: python

   import numpy as np

   def order_map(xyz):
       return np.where(xyz[:, 0] < 0.04, 2, 3)

   def near_feed(xyz):
       return np.linalg.norm(xyz[:, :2] - [0.03, 0.05], axis=1) < 0.01

   policy = g.DGTDHPRefinement(orders=order_map, protect=near_feed)
   region.add(g.DGTDSolver(field_order=3, hp_refinement=policy))

The solver reserves the maximum degree on Yee contacts, virtual
guides, absorbing layers and selected boundary or port cells. The
standalone planar solver projects voltage terminal rows and their
current lifts together. An infeasible degree budget or frequency floor
raises an error. When reducing an automatic map to meet a budget, the
solver demotes lower priority cells first. The separate
``DGTDMeshRefinement.max_work_ratio`` limits estimated work per physical
second, accounting for local step levels. If this rejects a candidate
mesh, the pilot still chooses p on the last accepted mesh.
Use ``indicator="auto"`` for a joint field pilot.

On a fixed imported ``.msh`` use the p policy alone. For CAD models,
including STEP solids, a joint pilot can request a new conforming mesh.
For a scan with ``geometry_fixed=True``, the first shot determines the
mesh and order map. Protect the whole scan path or select a map from a
representative run if the first shot illuminates only part of the scene.
Keep terrain seeds fixed. A remesh can reassign heterogeneous material
bins because the cell centres move.

Choosing orders by estimated error reduction
--------------------------------------------

For a standalone model, start with a matched comparison on the same
mesh. Keep the pilot, order limits and promotion fraction identical.

.. code-block:: python

   policy = g.DGTDHPRefinement(
       selector="cost", min_order=2, refine_fraction=1 / 3,
   )
   region.add(g.DGTDSolver(field_order=6, hp_refinement=policy))

This policy first computes the legacy map including protected elements,
the wavelength floor and the DOF limit. Its predicted work sets the budget.
To set a different budget, add ``max_work_ratio=0.30`` to the hp policy.
This example then allows 30% of estimated uniform P6 work, including
mandatory cells. A very tight budget can be infeasible. The separate
mesh policy limits the growth in work, cell count and step count from
the starting mesh. A proposed remesh that cannot meet the hp work limit
is rejected. An infeasible starting mesh raises an error.

The error estimate uses the first omitted Taylor term for a smooth wave.
The phase across half the longest edge comes from ``resolve_frequency``
when supplied. Otherwise, the longest optical transit time sets a scale
of one radian. The squared term is weighted by element volume or area.
Pilot data additionally weight it by the local residual energy density
and the fraction attributed to smooth fields. A background weight of
1% of mean residual density retains some coverage outside a pulse.
A completely quiet pilot uses geometry alone. With joint remeshing,
rough cells are ranked by estimated benefit of halving h, discounted
where a degree increase offers a cheaper improvement.

The selector tries several global step limits. At each one it ranks
successive degree increases by the estimated reduction in squared error
per extra unit of work. Work counts volume derivatives, face lifts and
updates per simulated second, using local time tiers where applicable.
It recomputes the actual limiting clock of each trial map before checking
the budgets. The feasible map with the lowest estimated error wins.
The legacy map is also a candidate if it fits.

The search is greedy. Both error and work are estimates. Check a receiver
trace or the field against a reference, especially near a sharp front.
The work model omits pilot and setup time, backend padding, auxiliary
histories, host time-step rounding and device overhead. A lower estimate
can still give a slower run, particularly with expanded field storage.

GPU calibration and mixed faces
--------------------------------

To measure native RK4 kernels on the GPU you intend to use, run
the calibration driver from the repository root. Choose a quiet device
and repeat after changing hardware or the compact Maxwell kernels.

.. code-block:: console

   python -m testing.dgtd.hp_refinement.optimization.calibrate --gpu 0 --output runs/hp/device.json

The JSON profile contains timings for P1 through P6, an overhead for
each active degree, and the incremental cost of each directed trace
transfer. Inspect the accompanying validation CSV before relying on
the predicted times. Tiny batches are particularly sensitive to launch
overhead. The command above times FP64 kernels using CUDA graphs.
On Apple GPUs replace ``--gpu 0`` with ``--metal`` to measure FP32 kernels
using GPU timestamps on completed command buffers. Each profile identifies
its backend and device. Reading a profile on a CPU allows a numerical
cross-check of the selected space.

.. code-block:: python

   region.add(g.DGTDSolver(
       field_order=6, time_integrator="rk4",
       hp_refinement=g.DGTDHPRefinement(
           selector="cost", cost_profile="runs/hp/device.json",
           work_reference="arithmetic", refine_fraction=1 / 3,
           pilot_cache="runs/hp/pilots",
       ),
   ))

This setting computes the previous arithmetic-based map from the same
pilot, prices it using the measured profile and retains it as a fallback.
The selected map meets its predicted work budget without increasing the
estimated error. Check the actual timing and accuracy separately.
Use a profile only with compact-compatible physics. Leave it unset for
planar, curved, mixed-precision and coupled problems. LTS-AB3 uses a
separate profile as described below.

For a hardware-independent alternative, set ``neighbor_weight=1``
and omit the profile. The selector prices a change on both sides of
each shared face at the receiving cell's update frequency, including
different local time tiers. It can move work towards cells that match
their neighbours. The time integrator and numerical flux are unchanged.
HDF5 records ``mixed_faces``, ``legacy_mixed_faces``, ``face_work`` and
``face_work_total`` when this term is active. With a profile, work has
units of microseconds per simulated second. ``launch_work`` includes
one fixed cost per active degree at each RK stage for RK4.

Calibrated LTS-AB3
------------------

Generate the profile on the target GPU. The driver measures Maxwell
kernels, history updates and trace exchange in isolation and then
validates them on complete AB3 schedules. For Metal, replace ``--gpu 0``
with ``--metal`` in this command.

.. code-block:: console

   python -m testing.dgtd.hp_refinement.lts.calibrate_lts --gpu 0 --output runs/hp/lts.json

.. code-block:: python

   region.add(g.DGTDSolver(
       field_order=6, time_integrator="lts-ab3", lts_levels=4,
       hp_refinement=g.DGTDHPRefinement(
           selector="cost", min_order=2, refine_fraction=1 / 3,
           cost_profile="runs/hp/lts.json", work_reference="arithmetic",
           auto_lts_levels=True,
       ),
   ))

The model charges one Maxwell launch for each active degree on each
tier. History prediction and advancement run at the tier's rate.
Slow donors predict at the fast rate. Fast donors accumulate at that
rate and publish at the slow rate. The model counts a donor node only
once per receiving tier, even when several faces share that node.
Setting ``neighbor_weight=0`` disables the degree transfer increment.
Exchanges across time tiers still count.

The degree selector prices the nominal CFL schedule. It includes
new or retired launches and tier changes when repricing a candidate.
The production solver then rounds the time step to fit the requested
window and pins sources to the fine clock. With ``auto_lts_levels=True``
it compares every cap from one through ``lts_levels`` on that schedule.
It may shorten local steps when avoiding extra launches is cheaper.
The fine step, output times and degrees stay fixed. A cap of one
updates every cell on the fine clock. Equal estimates keep the larger cap.
The estimate covers steady stepping. RK startup, auxiliary physics,
the pilot, compilation and output can affect the measured runtime.

The ``hp`` HDF5 group stores ``predicted_stride``, ``history_work``,
``exchange_work`` and ``element_launch_work`` for the nominal allocation.
The array ``level_work`` gives the estimated microseconds per simulated
second for caps 1 through the configured maximum at the rounded clock.
The attributes ``selected_lts_levels`` and ``scheduled_work`` describe the
chosen cap. Inspect ``dgtd/element_time_stride`` for the actual strides.
Compare both field and probe error, especially near a point source.

Pilot reuse and observation goals
---------------------------------

Set ``pilot_cache`` to reuse a compatible forward pilot across independent
runs. The solver rebuilds the pilot mesh and operator to check compatibility,
then skips the pilot time integration on a hit. It stores energy summaries,
recomputes h marks and orders for the current objective, and starts the
production solve from zero. The pass metadata include ``pilot_cache_hit``,
``pilot_cache_same_excitation``, ``pilot_advance_seconds`` and
``pilot_saved_seconds``. A callable without a stable sample table or
an independently evolving additional Yee subgrid can bypass reuse.
Use a fresh directory after changing the pilot implementation.

Exact reuse includes the excitation. To use one representative shot
across several source positions or drives, give them the same explicit
``pilot_group`` name. Run the intended representative first. Mesh,
material, load and timing checks still apply. Validate the most distant
shots against fresh pilots because the representative may miss a feature.
With ``geometry_fixed=True`` the existing first-shot degree map remains
fixed for the scan.

To concentrate work around a measurement, enable the appropriate goal
on the DGTD region containing that measurement.

.. code-block:: python

   policy = g.DGTDHPRefinement(
       selector="cost", goal="receivers", goal_radius=0.025,
       neighbor_weight=1, pilot_cache="runs/hp/pilots",
   )

The selector forms a source from the observation rows or modal cuts
and solves the adjoint of a scalar screened diffusion model on the
cell graph. Material transmission and loss affect how sensitivity
spreads through the mesh. The resulting weight acts on both p gains
and h marks. Inspect ``goal_seed`` and ``goal_weight`` under ``hp`` and
``hp_goal_weight`` in the pilot report. The S-parameter goal uses
reference-plane support and impedance-weighted voltage sensitivities.
This approximation omits Maxwell phase, modal conversion and frequency
cancellation. Check the actual waveform or complex S-parameter against
a reference, especially near a resonance.

Higher orders in smooth regions
--------------------------------

For a wave crossing a large homogeneous region on a graded mesh, try
P5 with P6 on the largest smooth elements. To reproduce a geometry-only
selection on a mesh already known to carry a smooth field, use

.. code-block:: python

   region.add(g.DGTDSolver(
       field_order=6,
       hp_refinement=g.DGTDHPRefinement(
           min_order=5, refine_fraction=1 / 3, pilot=False,
       ),
   ))

Leave the pilot enabled if smoothness is unknown. Compare the result
with uniform P4 and P5 runs over the same physical time. Each P6
tetrahedron carries 84 nodes, compared with 56 for P5 and 35 for P4.
The local step limit also falls as the degree rises. A region full of
tiny protected elements, including PML or feed cells, can set the
cost of the entire run. Geometry still uses at most cubic maps. The
port eigenproblem supports orders up to four. Select ``element_order="auto"``
or an explicit order up to four on a P5 or P6 model.

See the :ref:`graded cavity <dgtd-hp-examples>` for the effect of
placing P6 on the largest tetrahedra.

When updating an existing source checkout, rebuild the Cython extensions
with ``python setup.py build_ext --inplace --force`` before using P5 or P6.

Storage, performance and diagnostics
-------------------------------------

Both sides of a mixed interface share the same physical geometry and
flux. Let :math:`B` interpolate a local polynomial onto the maximum-order
nodes and :math:`M` be the physical element mass matrix. The restriction

.. math::

   R = (B^T M B)^{-1} B^T M

is the mass adjoint of the inclusion. The compact planar operator is
:math:`R A B`. The expanded form projects the rate with :math:`B R`
after source and material contributions. The two forms agree for
fields in the selected polynomial space. Local stability limits are
computed after choosing degrees and before assigning time tiers.

* Standalone 2D time stepping uses a compact sparse operator and compact
  field storage. Assembly still constructs the maximum-order operator.
* Standalone native-precision CUDA and Metal runs on affine tetrahedra store the
  active fields, rates, RK residual and any AB predictors and histories
  at their local degree. Each degree uses its own reference tables. Across
  a degree change, the neighbour trace is oriented and transferred onto
  the receiving face by interpolation or mass projection. The linear
  affine flux and this projection commute. PML and incident sheets
  retain the maximum degree. Dipoles, probes and terminal rows use the
  same local space as the associated fields.
* Mapped cells, eigenmode ports, far-field surfaces, snapshots, SAR,
  radiometry and convergence monitoring use expanded tetrahedral fields.
  Native CUDA and Metal pack RK residuals and AB histories in these cases
  when there are no dynamic walls. CPU tetrahedra, coupled regions,
  mixed precision and dynamic wall histories use expanded fields.
* CPU, CUDA and Metal support the policy in single-process runs.
  :ref:`Several coupled regions <dgtd-multiple-subgrids>` share one pilot
  per pass. Distributed domain decomposition requires uniform degree.
  Allow for pilot, assembly and transfer costs when
  measuring runtime. Fewer active unknowns need not reduce elapsed time.

Geometry-only output shows provisional ``FieldOrder`` and
``OrderProtected`` cell arrays in VTKHDF. Boundary facets have order zero.
This preview skips the field pilot and any remeshing. In the solution
file inspect ``hp`` under the DGTD output group. For a standalone run use

.. code-block:: python

   import h5py

   with h5py.File("model.h5") as f:
       hp = f["dgtd/hp"]
       print(np.unique(hp["orders"][:], return_counts=True))
       print(hp.attrs["storage"], hp.attrs["dof_ratio"])

``node_offsets`` counts active nodes before each element and includes
the final total. ``priority``, ``smoothness`` and ``protected`` describe
the selection. Higher ``smoothness`` values indicate a less resolved
field. Explicit policies leave both score arrays at zero.
``final_fields`` always uses the maximum-order interpolation nodes.
``order_floor`` and ``order_ceiling`` record the allowed range.
``min_order`` and ``max_order`` are the actual extremes.

For ``selector="cost"``, compare ``predicted_work``, ``legacy_work`` and
``uniform_work`` with ``work_budget``. The ratio ``work_ratio`` uses uniform
work as its denominator. The corresponding ``predicted_error``,
``legacy_error`` and ``uniform_error`` are dimensionless ranking estimates
on this mesh. Compare them only for a common pilot and normalization.
The arrays ``legacy_orders``, ``element_work``, ``squared_error`` and
``gain_per_work`` give cell-level diagnostics. The last array estimates
the benefit of one further degree before eligibility and budget checks.
``priority`` normalizes it by the largest value. VTKHDF preview adds
``LegacyOrder`` and ``EstimatedWork``. Reused scans preserve the original
selection and record ``current_element_work``, ``current_work``,
``current_uniform_work``, ``current_work_ratio`` and ``current_over_budget``
for the new shot. A moving dipole can change the time tiers.

``active_dofs`` and ``full_dofs`` count field components. The planar
output also records sparse operator bytes and auxiliary DOFs. Where
packed CUDA histories are available, ``volume_bytes`` and
``full_volume_bytes`` compare the volume vectors with a uniform
maximum-degree allocation. These include ``history_bytes`` and
``full_history_bytes``. In compact mode ``maxwell_table_bytes`` counts
geometry, index and operator tables, including the face transfer data
reported as ``transfer_bytes``. In expanded mode ``transfer_bytes``
counts the history transfer tables. Compact AB runs also report
``tier_bytes`` for step indices and ``register_bytes`` for fine-to-coarse
integrals. These counters exclude material, absorber, monitor and
driver allocations.
A field pilot adds residuals, jump fractions and sample locations to
``mesh_refinement/pass_1`` and any subsequent passes.

.. _dgtd-examples:

Examples
========

.. contents:: In this section
   :local:
   :depth: 2

Run the ``examples.*`` commands from the directory containing ``examples/``.
Use a source checkout or create a writable copy once.

.. code-block:: console

   python -m gprMax.examples copy dgtd-work
   cd dgtd-work

Commands using ``testing/`` reproduce validation or performance studies
and require the root of a source checkout.

.. _dgtd-planar-pulse:

Measure travel time between two probes
--------------------------------------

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

.. _dgtd-buried-cylinder:

A buried conductor beneath a soil interface
-------------------------------------------

This comparison uses a different shot from the :ref:`first A-scan
<dgtd-ascan>`. The transmitter and receiver are 100 mm apart and 40 mm
above the soil. The source launches a 1 GHz pulse. A disk in this plane
represents a cylinder extending along the invariant direction.

.. code-block:: python

    from math import inf

    import gprMax as g

    scene = g.Scene()
    scene.add(g.DomainMode(mode="TM"))
    scene.add(g.TimeWindow(time=3e-9))
    scene.add(g.Material(id="soil", er=4, mr=1, se=0.01, sm=0))

    dg = g.DGTDDomain(p1=(0, 0, 0), p2=(0.36, 0.36, inf))
    # Fit the cylinder with cubic edges and let a pilot choose local sizes.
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

.. _dgtd-cylinder-comparison:

Reproducing the cylinder comparison
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

From the directory containing ``examples/``, run the TE case and the
comparison across solvers.

.. code-block:: console

    python -m examples.dgtd.buried_cylinder.dgtd_cylinder_2d --solver subgrid --mode TE
    python -m examples.dgtd.buried_cylinder.dgtd_cylinder_2d --compare --output cylinder_2d

Append ``--gpu 0`` for CUDA or ``--metal`` for Apple Silicon.
The three Yee cells between the subgrid and lower PML allow ``"compact"``
matching. Add ``--interface-matching none`` to run the geometric control.
The comparison subtracts a separate background run for each discretization,
including the empty subgrid in the coupled control. It aligns the physical
coordinates of the Yee cell-centred Hz samples and accounts for the
magnetic half-step. For the axial electric drive the same amplitude works
on both grids. The axial magnetic Yee dipole moment is the integrated DG
strength multiplied by the invariant cell spacing.

The script extends the 3 ns demonstration to 4.6 ns and uses the ``fine``
mesh preset for the standalone reference. It keeps P3 fields, Q3 geometry
and adaptive mesh refinement. In TE the physical source and receiver
positions move by 2.5 mm along both x and y to align with the 5 mm grid's
cell centres. The comparison reports
relative L2 differences for 1 mm FDTD, 5 mm FDTD and the 5 mm Yee grid with
a P2 Q2 DGTD subgrid. The difference plots use the peak absolute reference
echo for each polarization. The analytic infinite-cylinder test in
``tests/dgtd/test_ports2d.py`` provides a separate check in free space.

.. _dgtd-moving-dipole:

Move a magnetic dipole and two probes
-------------------------------------

This example moves a magnetic dipole and a pair of probes together
through a 20 mm air-filled PEC cavity. Gmsh meshes the box once for
the scan.

.. code-block:: python

   import gprMax as g

   scene = g.Scene()
   scene.add(g.TimeWindow(time=0.5e-9))
   scene.add(g.Waveform(wave_type="ricker", amp=1.0, freq=6e9, id="pulse"))
   scene.add(g.SrcSteps((0.0011, 0, 0)))
   scene.add(g.RxSteps((0.0011, 0, 0)))
   box = g.DGTDDomain((0, 0, 0), (0.02, 0.02, 0.02))
   box.add(g.DGTDMesh(preset="coarser", max_frequency=6e9))
   box.add(g.MagneticDipole((0.007, 0.01, 0.01), "x", "pulse"))
   box.add(g.RxArray((0.012, 0.01, 0.01), (0.015, 0.01, 0.01), (0.003, 0, 0)))
   scene.add(box)
   g.run(scenes=[scene], n=3, geometry_fixed=True, outputfile="cavity")

Inspect ``cavity1.h5`` through ``cavity3.h5`` using the
:ref:`per-shot metadata <dgtd-shot-data>`. The three source positions
are 7.0, 8.1 and 9.2 mm along x.

.. _dgtd-pipe:

Locate a buried pipe
--------------------

Run from the directory containing ``examples/``. Use a fresh output
directory for each run. A single transmission gives an A-scan. Moving
both antennas along a line gives a B-scan. The 1.5 GHz pulse illuminates
a conducting pipe whose crown lies 60 mm below the soil surface.

.. code-block:: console

   python -m examples.dgtd.buried_pipe.run --single --output runs/centre
   python -m examples.dgtd.buried_pipe.run --output runs/pipe

Use ``trace.png`` to identify the positive return in the 1.65–2.40 ns gate.
The second command saves the centre trace in ``center_trace.csv`` and the
picks for all nine shots in ``picks.csv``.

.. figure:: ../../examples/dgtd/buried_pipe/results/scan.png
   :alt: Standalone triangular mesh survey with centre trace and nine-position radargram

   Standalone DGTD. The earliest gated return occurs at a midpoint of
   180 mm, directly above the pipe. Its crest arrives at 1.850 ns.

Subtract the delay to the peak of the source pulse before interpreting
the time as travel time. Compare with the :ref:`same pipe in a DGTD
subgrid <dgtd-subgrid-pipe>`. The two models use different spatial sampling
and time integration. Compare the arrival and position first. Refine
the meshes before comparing absolute amplitudes.

.. _dgtd-ground-preview:

Inspect a soil surface with water and grass
-------------------------------------------

With the DGTD dependencies and Matplotlib installed, run this command
from the directory containing ``examples/``.

.. code-block:: console

   python -m examples.dgtd.ground.dgtd_ground --seed 42 --output ground

Open ``ground.png`` to see the actual triangle assignments written to
``ground.h5``. This short run illustrates the geometry. It has reflective
walls and a four-sample time window. For a radar trace, choose a pulse,
absorbing boundaries and a time window long enough for the return.

The example uses five material bins with volumetric water fractions of
7, 11, 15, 19 and 23 percent. These are the midpoints of equal intervals
spanning 5 to 25 percent. The Peplinski model converts texture, density and
moisture into the electrical parameters of each bin.

For this texture and density, the real part of the soil's relative
permittivity at 1 GHz rises from 6.01 in the driest bin to 16.20 in
the wettest. A pulse generally travels more slowly in the wetter
patches. The model also changes the conductivity and includes a
frequency-dependent response for water. The colours show which law
each element uses. They do not indicate the strength of a radar echo.

The following declarations build the soil in the
:ref:`ground model <dgtd-terrain>`. Keep the seed fixed when comparing
mesh settings.

.. code-block:: python

   from math import inf
   import gprMax as g

   region = g.DGTDDomain((0, 0, 0), (0.40, 0.18, inf))
   region.add(g.DGTDMesh(max_frequency=1.3e9, max_size=0.006, terrain_intervals=32))
   region.add(g.SoilPeplinski(
       id="soil", sand_fraction=0.50, clay_fraction=0.20,
       bulk_density=1.5, sand_density=2.66,
       water_fraction_lower=0.05, water_fraction_upper=0.25,
   ))
   region.add(g.FractalBox(
       id="ground", p1=(0, 0, 0), p2=(0.40, 0.10, inf), mixing_model_id="soil",
       n_materials=5, frac_dim=1.5, weighting=(1, 1, 1), seed=42,
   ))

Apply the roughness, water and grass to the upper face of the same box.

.. code-block:: python

   face = dict(p1=(0, 0.10, 0), p2=(0.40, 0.10, inf), fractal_box_id="ground")
   region.add(g.AddSurfaceRoughness(
       **face, frac_dim=1.3, weighting=(1, 1), limits=(0.082, 0.118), seed=43,
   ))
   region.add(g.AddSurfaceWater(**face, depth=0.099))
   region.add(g.AddGrass(
       **face, frac_dim=1.5, limits=(0.127, 0.152), n_blades=15, seed=44,
   ))

.. _dgtd-step-preview:

Preview a probe-fed STEP assembly
---------------------------------

Install the :ref:`STEP reader <dgtd-step>` before running these previews.

From the directory containing ``examples/``, choose a solid assembly,
sheet model or coupled TE cross-section.

.. code-block:: bash

   python -m examples.dgtd.step_assembly.dgtd_step --output patch
   python -m examples.dgtd.step_assembly.dgtd_step --sheets --output thin
   python -m examples.dgtd.step_assembly.dgtd_step --coupled --mode TE --output section

The example uses ``PROBE_FED.stp`` and ``materials.csv`` from
``gprMax/toolboxes/STEPtoVoxel/examples/patch_antenna``. Its materials are
illustrative. To build the complete antenna in a standalone air box use

.. code-block:: python

   from pathlib import Path
   import gprMax as g

   folder = Path(g.__file__).parent / "toolboxes/STEPtoVoxel/examples/patch_antenna"
   scene = g.Scene()
   scene.add(g.TimeWindow(iterations=2))
   region = g.DGTDDomain((0.020, 0.020, 0.020), (0.044, 0.044, 0.028))
   region.add(g.STEPGeometry(
       folder / "PROBE_FED.stp", folder / "materials.csv",
       origin=(0.032, 0.032, 0.024), cache_dir=".mesh-cache",
   ))
   region.add(g.DGTDMesh(max_frequency=12e9, max_size=0.002, geometry_order=2))
   region.add(g.DGTDSolver(field_order=2, time_integrator="rk4"))
   scene.add(region)
   g.run(scenes=[scene], outputfile=Path("patch"), geometry_only=True)

Open ``patch.dgtd.vtkhdf`` in ParaView to check the placement in metres.
``patch.dgtd.msh`` contains the named physical groups and placed coordinates
in millimetres. To reuse this fixed mesh with ``GmshGeometry`` use
``length_scale=1e-3`` and leave its origin at zero. Supply the material
definitions separately and use the same exterior boundary conditions.

Inspect ``patch.dgtd.step.json`` before a long run. It records the part IDs,
material priorities, bounds, marker positions, CAD area or volume by
material, element count and smallest Gmsh Jacobian determinant in SI units.
``min_det_jac_element`` is a Gmsh tag. ``limiting_cell_index`` indexes the
solver's element array from zero. These can identify different cells.
``integration_dt_s`` is the selected fine step. In a subgrid, multiply
``substeps_per_half_step`` by two to obtain the fine steps per Yee period.
Time-domain output includes ``step_assembly`` (JSON) and ``step_cache_hit``
on the ``/dgtd`` group.

.. _dgtd-impedance-cylinder:

Measure scattering from an impedance cylinder
---------------------------------------------

Illuminate a cylinder with a pulse and compare its 1.1 GHz scattering
width in metres with a cylindrical harmonic solution at five observation
angles. The analytic solution uses the same :ref:`wall impedance
<dgtd-impedance2d>` at that frequency, including the fitted frequency
dependence for copper.

.. code-block:: console

    python -m examples.dgtd.impedance_cylinder.dgtd_impedance_2d --mode TM --output cylinder_resistive
    python -m examples.dgtd.impedance_cylinder.dgtd_impedance_2d --mode TE --coupled --output cylinder_coupled
    python -m examples.dgtd.impedance_cylinder.dgtd_impedance_2d --mode TM --copper --output cylinder_copper

The first two cases use a constant 188 Ω wall. The third fits copper.
Compare the simulated and analytical widths printed for each angle.

.. _dgtd-sphere:

Measure the scattering from a conducting sphere
-----------------------------------------------

The PEC sphere driver uses an axial wave travelling along +x with electric
polarization along +z. Its 40 mm TF/SF box encloses the 32 mm diameter
sphere. A concentric 42 mm NTFF box records the scattered field for
comparison with :ref:`Mie theory <dgtd-mie-reference>`.

Run these commands from the workspace containing ``examples/``. The
solver saves the complex fields and the shared plotter compares both
principal cuts with the Mie series at 3.5 GHz.

.. code-block:: console

   python -m examples.dgtd.pec_sphere.run_dgtd --output runs/sphere
   python -m examples.dgtd.pec_sphere.plot_rcs runs/sphere/dg_p2_coarse.h5

Open ``runs/sphere/rcs.png``. Zero degrees points along the incident wave.
The last sample is backscatter. For the same sphere surrounded by a Yee
grid, see :ref:`dgtd-subgrid-plane-wave`.

.. figure:: ../../examples/dgtd/pec_sphere/figures/rcs.png
   :alt: Two cuts through the standalone sphere scattering pattern

   Standalone DGTD samples the upwind flux just outside the plane-wave
   injection surface. On the 8,083-element P2/Q2 mesh, the relative
   :math:`L^2` errors against Mie theory at 3.5 GHz were 0.182% in the
   H plane and 0.186% in the E plane.

.. _dgtd-sphere-orders:

Comparing field and geometry orders
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. figure:: ../../testing/dgtd/pec_sphere/figures/meshes.png
   :alt: The same conducting sphere represented by three Yee grids and by three fitted DG surface meshes.

   The same geometry decision is visible on a sphere. The top row shows
   sections through occupied Yee cells. The bottom row shows the triangular
   surface of the excluded metal volume. The panels show the effect of
   changing the surface resolution. The :ref:`fixed-spacing study
   <dgtd-mie-reference>` uses these straight-sided meshes for both P1 and
   P2 fields. For scattering errors with curved elements, see
   :ref:`solver-sphere-comparison`.

From the directory containing ``examples/``, run the command below for
P2 fields on quadratic geometry with an 8 mm bulk mesh cap. It writes
``runs/pec_sphere/dg_p2_8mm.h5``. Pass ``--geometry-order 1`` with a new
``--output`` directory for a straight-sided control. To vary only the field
order, keep ``--geometry-order`` fixed for both runs.
The :download:`DGTD sphere driver <../../examples/dgtd/pec_sphere/run_dgtd.py>` sets
up the source and geometry. The :download:`sampling code <../../examples/dgtd/pec_sphere/sampling.py>`
defines both observation planes and reads the RCS in square metres.
For a DGTD subgrid inside a Yee host, see :ref:`dgtd-subgrid-plane-wave`.

.. code-block:: console

   python -m examples.dgtd.pec_sphere.run_dgtd --size-mm 8 --gpu 0

The order study in ``testing/dgtd/pec_sphere`` starts from the coarse mesh
preset and runs P1 through P4. Each run uses the default refinement pilot
and LTS-AB3 with up to four levels. Add ``--linear-controls`` for Q1 controls
and ``--no-refinement`` to hold the corner mesh fixed. Use a fresh output
directory for each study and omit ``--gpu 0`` for OpenMP.

.. code-block:: console

   python -m testing.dgtd.pec_sphere.run_orders --modes standalone --gpu 0 --output runs/pec_sphere/orders
   python -m testing.dgtd.pec_sphere.plot_orders --mode standalone --runs runs/pec_sphere/orders --output runs/pec_sphere/figures

Check ``manifest.json`` for completed cases, field and geometry orders,
the number of curved cells, local step counts, solve time and RCS error
against Mie theory. The companion study in ``testing/dgtd/subgrid_pec_sphere``
compares the same geometry choices in a Yee host.

.. figure:: ../../testing/dgtd/pec_sphere/figures/orders.png
   :alt: Angular RCS errors and local step populations for field orders one through four

   Over seven frequencies from 2 to 5 GHz, the RMS angular RCS error
   fell from 5.323% at P1/Q1 to 0.264% at P2/Q2. On the same 8,096-element
   cubic mesh, P3/Q3 gave 0.143% and P4/Q3 gave 0.056%. The right panel
   counts tetrahedra at each occupied step size.

Download the :download:`mesh counts, errors and timings <../../testing/dgtd/pec_sphere/results/orders.csv>`
and the :download:`angular RCS samples and Mie reference <../../testing/dgtd/pec_sphere/results/orders_rcs.csv>`.

.. _dgtd-antenna:

A coax-fed monopole with a radiation pattern
--------------------------------------------

The example models a coaxial feed passing through a metal ground disk.
Its centre conductor extends 12 mm above the disk to form the monopole.
The two outputs are the reflection at the feed from 3 to 6 GHz and the
radiation pattern at 3, 4.5 and 6 GHz. Run the baseline first, then
:ref:`refine the mesh <dgtd-monopole-refinement>` and check how much
the reflection changes.

The :ref:`standard installation <installation-pypi>` includes Gmsh for
DGTD meshing on x86-64 Linux and Windows and on Intel and Apple Silicon
Macs. Run the baseline on the CPU from the directory containing
``examples/``.

.. code-block:: console

   python -m examples.dgtd.coaxial_monopole.monopole

You can also
:download:`download monopole.py <../../examples/dgtd/coaxial_monopole/monopole.py>`
and run ``python monopole.py`` in its directory. Either command writes
``monopole.h5`` to the working directory. To see the mesh before running
the time steps, use the :ref:`mesh preview <dgtd-monopole-preview>`.

Read the script from ``make_scene()``. It sets the recording time and the
outer box. ``add_monopole(domain)`` puts the conductors, source, measuring
surface and mesh settings into that box. Finally, ``g.run`` builds the
mesh and advances the fields. Within ``add_monopole``, ``region`` is the
domain passed in. All gprMax coordinates are in metres. The helper
``point(x, y, z)`` accepts drawing coordinates in millimetres measured
from the centre of the ground disk and translates them into global metres.

.. literalinclude:: ../../examples/dgtd/coaxial_monopole/monopole.py
   :language: python
   :start-at: import numpy

To inspect this run, go to :ref:`dgtd-read-monopole`. To build your own
model, first define the materials. Draw each solid or sheet and assign
its material by ID. Add the feed, the absorbing layers and the surfaces
where you want to record fields. With those features in place,
``DGTDMesh`` sets the element sizes and ``g.run`` calls Gmsh to mesh the
geometry before the time integration begins. The earlier sections on
materials and meshing use this model for their code fragments.

.. _dgtd-monopole-preview:

Check the coaxial mesh
^^^^^^^^^^^^^^^^^^^^^^

Save a :ref:`geometry preview <dgtd-first-mesh>` for Gmsh and ParaView
without advancing any fields.

.. code-block:: console

   python -m examples.dgtd.coaxial_monopole.monopole --geometry-only --output monopole_preview

Open ``monopole_preview.dgtd.vtkhdf`` in ParaView and click **Apply**.
Choose **Surface With Edges** and use **Slice** through the feed axis.
Alternatively, open ``monopole_preview.dgtd.msh`` in Gmsh.
Look for a continuous ring of vacuum elements around the pin at
the port and an opening into the air above the disk, as in the monopole
mesh figure. A closed opening or a missing ring indicates a geometry or
material assignment to fix before solving.

.. figure:: ../../images_shared/dgtd_coax_monopole_mesh.png
   :alt: Axial sections of the straight coax mesh and the finite-ground monopole mesh. Orange segments mark the reference planes.

   Sections through the physical meshes. Orange lines mark the port
   reference planes. The matched guides beyond those planes are omitted.
   In the left panel the annulus carries the wave between the two ports.
   In the right panel the annulus opens at the ground disk and the mesh
   continues into the radiation region. The white conductors contain
   no field elements.

.. _dgtd-monopole-refinement:

Refining the monopole mesh
^^^^^^^^^^^^^^^^^^^^^^^^^^

Keep ``monopole.h5`` as a reference. Build a fresh copy of the scene
and add ``DGTDMeshRefinement`` before calling ``g.run``. This keeps the
same feed, coarse mesh preset, P2 fields and 1.2 ns recording window.
Run both snippets in the directory containing ``monopole.h5``.
If you downloaded only the example file, use
``from monopole import make_scene`` instead.

.. code-block:: python

   import gprMax as g
   from examples.dgtd.coaxial_monopole.monopole import make_scene

   scene = make_scene()
   # One pilot marks the top 1% and limits estimated work to twice the baseline.
   scene.add(g.DGTDMeshRefinement(
       fraction=0.01, max_passes=1, max_work_ratio=2.0,
   ))
   g.run(scenes=[scene], outputfile="monopole_refined")

These are the defaults for one pass. A short P1 simulation ranks the
tetrahedra by the RMS divergence of the magnetic field, excluding the PML
and the auxiliary matched guide from the ranking. The top 1% guide local
sizing in Gmsh. With ``max_work_ratio=2.0``, the solver rejects a mesh
that more than doubles the element count, the number of fine steps per
second of simulated time or the estimated work. The final simulation
starts with zero fields. A geometry-only preview skips the pilot.

To run on the first CUDA device, add ``gpu=[0]`` to ``g.run`` in both
the baseline and refined runs.

Check the decision and compare the reflection at 6 GHz on both meshes.
The port stores additional frequencies for mode tracking, so select the
frequency by value and check the validity flags.

.. code-block:: python

   import h5py
   import numpy as np

   for name in ("monopole", "monopole_refined"):
       with h5py.File(name + ".h5", "r") as out:
           mesh = out["dgtd"]
           if "mesh_refinement" in mesh:
               trial = mesh["mesh_refinement/pass_1"]
               print("Pass 1", trial.attrs["reason"])
               if trial.attrs["accepted"]:
                   print("Marked", len(trial["marked_centers"]), "of", trial.attrs["eligible"])
                   print("Local target in metres", trial["targets"][0, 3])
           port = out["eigenmode_ports/port1"]
           i = np.flatnonzero(np.isclose(port["frequency"][:], 6e9)).item()
           if not (port["power_wave_valid_S"][0, i]
                   and port["coefficient_valid_S"][0, i]):
               raise ValueError(f"Invalid reflection at 6 GHz in {name}")
           s11_db = 20 * np.log10(abs(port["S"][0, i]))
           print(name, mesh.attrs["physical_tetrahedra"], out.attrs["Iterations"],
                 f"{s11_db:.3f} dB")

On an NVIDIA TITAN RTX with Gmsh 4.15.2, the pilot marked 28 of
2,800 eligible tetrahedra and set a 2 mm local size on nearby conductor
surfaces. The solver accepted this mesh. Both runs used 12,240 additional
tetrahedra in the matched guide.

.. list-table:: Matched monopole over 1.2 ns
   :header-rows: 1

   * - Mesh
     - Physical tetrahedra
     - Output samples
     - Stepping time
     - :math:`S_{11}` at 6 GHz
   * - Baseline
     - 22,118
     - 15,779
     - 304.08 s
     - −8.146 dB
   * - One pass
     - 22,076
     - 16,793
     - 294.94 s
     - −8.150 dB

Local refinement changed the mesh around the conductors. Remeshing the
whole domain gave 42 fewer physical tetrahedra, yet the smaller stable
step required 6.4% more samples. The pilot and remeshing took another
21.30 s. These timings are single runs on a shared machine.

Across the :download:`seven samples at the native port impedance <../../examples/dgtd/coaxial_monopole/results/monopole_refinement.csv>`
from 3 to 6 GHz, the largest change in reflection magnitude was
0.0041 dB at 6 GHz. This measures sensitivity to one refinement pass.
Check the radiation pattern separately if it determines your design.

To reproduce the mesh sections and CSV from a source checkout, keep
the two monopole outputs in the repository root. Run the
:ref:`through-line control <dgtd-coax-reference>` and then the
:download:`plotting script <../plots/coaxial_monopole.py>`.

.. code-block:: console

   python -m examples.dgtd.coaxial_monopole.run_dgtd --through
   python -m docs.plots.coaxial_monopole

Increase ``fraction`` to mark more of the pilot mesh or set ``target_size``
in metres to control the local size. Increase ``max_passes`` to repeat
the procedure. If a candidate exceeds ``max_work_ratio``, the solver
keeps the last accepted mesh. The ratio limits estimated work, so time
the complete run including the pilot when comparing costs. See
:ref:`dgtd-mesh-refinement` for the indicators and per-pass diagnostics.

.. _dgtd-monopole-gpu:

Run the monopole on CUDA or Metal
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The following call runs the :ref:`monopole <dgtd-antenna>` on CUDA
with its default P2 solver. Use the CUDA installation described in :doc:`accelerators`.
On CPU, omit ``gpu=[0]``. To try
P3 on the same quadratic geometry, set ``geometry_order=2`` in the
existing ``DGTDMesh`` declaration and add
``domain.add(g.DGTDSolver(field_order=3))`` inside ``make_scene`` before
returning the scene.

.. code-block:: python

   import gprMax as g
   from examples.dgtd.coaxial_monopole.monopole import make_scene

   g.run(scenes=[make_scene()], outputfile="monopole_cuda", gpu=[0])

On Apple Silicon, install the :ref:`Metal extra <dgtd-domain-metal>`.
Use ``metal=True`` for a single-precision run.

.. code-block:: python

   import gprMax as g
   from examples.dgtd.coaxial_monopole.monopole import make_scene

   g.run(scenes=[make_scene()], outputfile="monopole_metal", metal=True)

.. _dgtd-results:

Antenna reflection and radiation patterns
-----------------------------------------

Start with the :ref:`monopole <dgtd-antenna>`. To inspect the archived
data before running a full model, use ``python -m examples.dgtd.coaxial_monopole.plot``
from the directory containing ``examples/``. The first calculation below
uses your own HDF5 output.

.. _dgtd-read-monopole:

Inspect the monopole output
^^^^^^^^^^^^^^^^^^^^^^^^^^^

The run writes the port response and radiation cuts to ``monopole.h5``.
For reflection, read the complex :math:`S_{11}` at frequencies where the port
has a propagating mode and enough incident signal for a meaningful ratio.
Check both ``power_wave_valid_S`` and ``coefficient_valid_S``. For radiation, read
the two polarization components, combine their magnitudes and scale each
angular cut to its own peak.

.. code-block:: python

   import h5py
   import numpy as np

   with h5py.File("monopole.h5") as out:
       mesh = out["dgtd"]
       print(mesh.attrs["order"], mesh.attrs["geometry_order"], mesh.attrs["time_integrator"])
       print(mesh.attrs["tetrahedra"], mesh.attrs["curved_tetrahedra"], mesh.attrs["mesh_sha256"])
       port = out["eigenmode_ports/port1"]
       freq = port["frequency"][:]
       keep = (freq >= 3e9) & (freq <= 6e9)
       keep &= port["power_wave_valid_S"][0, :].astype(bool)
       keep &= port["coefficient_valid_S"][0, :].astype(bool)
       keep &= np.isfinite(port["S"][0, :])
       s11 = port["S"][0, :][keep]
       print(np.column_stack((freq[keep] / 1e9, 20 * np.log10(abs(s11)))))
       transform = out["ntff/box/frequency/ff"]
       cut_freq = transform["frequencies"][:]
       cut = transform["far_field/cut"]
       theta = cut["theta"][:]
       field = np.hypot(abs(cut["fields/Etheta"][:]), abs(cut["fields/Ephi"][:]))
       pattern = field / field.max(axis=1, keepdims=True)

The supplied example requests seven reflection samples and a ``pattern``
array of shape ``(3, 37)``. A CUDA run of this example with automatic
mode tracking used 22,118 physical tetrahedra and 12,240 in the matched
guide. It recorded 15,779 samples over 1.2 ns. All seven requested
frequencies passed both validity checks, with :math:`S_{11}` of −8.146 dB
at 6 GHz. The exact mesh and time step may vary with the Gmsh version.

The separate :download:`monopole benchmark <../../examples/dgtd/coaxial_monopole/run_dgtd.py>`
uses a matched coaxial feed and :ref:`mesh refinement <dgtd-monopole-refinement>`.
The accepted mesh has 22,076 physical tetrahedra and 12,240 in the matched
guide. The run recorded 16,793 samples. The near-to-far-field transform
used the upwind flux across 924 interior faces. At 6 GHz the reflection
is −8.15 dB at the numerical port impedance and −8.16 dB at 50 Ω.
The latter corresponds to 15.3% of the incident power returning to the
feed, since the reflected power fraction is :math:`|S_{11}|^2`.

If a requested frequency is missing, inspect its validity flag, the incident
pulse spectrum and the modal propagation constant in ``beta_rad_per_m``.
An evanescent mode or weak incident signal can invalidate a power ratio.
Mode tracking can add samples outside the measurement band. For example,
the 18 GHz sample in this benchmark fails the power check. All seven
requested frequencies from 3 to 6 GHz pass both masks.

To view the pattern from the arrays above, plot one curve per frequency.
Zero dB marks the strongest direction of each cut. This plot compares
pattern shape. Absolute gain requires a power normalization.

.. code-block:: python

   import matplotlib.pyplot as plt

   for f, amplitude in zip(cut_freq, pattern):
       plt.plot(theta, 20 * np.log10(np.maximum(amplitude, 1e-6)), label=f"{f/1e9:g} GHz")
   plt.xlabel("Polar angle from +z (degrees)")
   plt.ylabel("Normalized field magnitude (dB)")
   plt.ylim(-40, 1)
   plt.legend()
   plt.show()

The printed reflection uses the numerical port impedance. The archived
comparison below uses a common 50 Ω reference for all three solvers. COMSOL uses
quadratic Nédélec fields and cubic geometry. A boundary mode analysis
at 6 GHz supplies the fundamental TEM mode of the coax to its Numeric
waveguide port. The gprMax solvers compute their own port modes.
gprMax FDTD maps the same conductor dimensions to a 0.5 mm Yee grid.
The FDTD comparison drivers for the monopole, patch and horn retain
:ref:`the legacy guide declaration <legacy-virtual-waveguide>` to reproduce
the archived reference models. For a new model, use ``matched=True``
on ``EigenmodePort``.
The Yee driver uses 1–18 GHz for automatic tracking. A mode ambiguity
below 1 GHz can then be trimmed from the lower spectral guard while
retaining broadband coverage of every comparison frequency.
Across seven frequencies, the largest differences from COMSOL in
:math:`|S_{11}|` expressed in dB are 4.55 dB for FDTD and 0.065 dB for
DGTD. Each radiation cut is normalized to its own maximum. At 3, 4.5
and 6 GHz the relative :math:`L^2` errors in linear cut amplitude are
14.59%, 27.14% and 9.31% for FDTD and 0.173%, 0.257% and 0.176% for DGTD.
The :download:`mesh comparison <../../examples/dgtd/coaxial_monopole/results/summary.json>`
records three adaptive refinements at 6 GHz and checks at all three
radiation frequencies.

.. figure:: ../../examples/dgtd/coaxial_monopole/figures/monopole_s11.png
   :alt: Magnitude and unwrapped phase of monopole S11 from 3 to 6 GHz.

   Monopole :math:`S_{11}` at the 50 Ω feed plane. The seven frequencies
   are identical for COMSOL, gprMax FDTD and gprMax DGTD.

.. figure:: ../../examples/dgtd/coaxial_monopole/figures/monopole.png
   :alt: Normalized monopole patterns from COMSOL, gprMax FDTD and gprMax DGTD.

   Normalized electric-field magnitude in the :math:`\phi=0^\circ`
   plane at 3, 4.5 and 6 GHz.

Inspect the :download:`complex reflection samples <../../examples/dgtd/coaxial_monopole/results/monopole_s11.csv>`,
:download:`angular samples <../../examples/dgtd/coaxial_monopole/results/monopole_patterns.csv>`
and :download:`exported COMSOL reflection and field samples <../../examples/dgtd/coaxial_monopole/results/comsol_monopole_cut.csv>`.

.. _dgtd-microstrip:

A microstrip patch antenna on a finite substrate
------------------------------------------------

The :download:`microstrip model <../../examples/dgtd/microstrip_patch/run_dgtd.py>`
adds a lossy dielectric substrate between a finite PEC ground plane and a
rectangular PEC radiator. A coaxial probe connects to the radiator through
the substrate. COMSOL and gprMax DGTD build the antenna from the same
:download:`solid dimensions <../../examples/dgtd/microstrip_patch/geometry.json>`.
gprMax FDTD maps those dimensions to a 0.5 mm Yee grid. The feed
cross-sections show how the three solvers represent the circular bore.
All three solvers excite the fundamental coaxial mode. COMSOL uses
a Numeric waveguide port with a boundary mode analysis at 3.7 GHz.
We convert the reflected wave ratios to a common 50 Ω reference.
The pilot refined the P2/Q2 model from 42,104 to 46,877 tetrahedra,
including 5,922 curved elements. The LTS-AB3 solve used four local
step sizes over 5 ns.

To view the saved comparisons, run
``python -m examples.dgtd.microstrip_patch.plot``. Open
``figures/microstrip_patch/mesh.png`` to inspect the feed, then check
``reflection.png`` and ``patterns.png``. To regenerate the results, run
both solvers and plot their outputs. Omit ``--gpu 0`` for CPU runs.

.. code-block:: console

   python -m examples.dgtd.microstrip_patch.run_dgtd --gpu 0
   python -m examples.dgtd.microstrip_patch.run_fdtd --gpu 0
   python -m examples.dgtd.microstrip_patch.plot --runs runs/microstrip_patch

.. figure:: ../../examples/dgtd/microstrip_patch/figures/mesh.png
   :alt: Antenna plan and the COMSOL, gprMax FDTD and gprMax DGTD port cross-sections.

   The feed lies at the cross in the top view. The circles in the three
   port views mark the specified radii of the pin and shield bore.
   The COMSOL view joins the corner vertices of the cubic mesh.
   The DGTD view traces the quadratic edges of the solved mesh.

.. figure:: ../../examples/dgtd/microstrip_patch/figures/reflection.png
   :alt: Input reflection for COMSOL, gprMax FDTD and gprMax DGTD across 3 to 5.5 GHz.

   The solvers report reflection at the same feed plane and 50 Ω
   reference impedance. The lowest sampled reflection is −35.36 dB at
   3.700 GHz in COMSOL, −20.93 dB at 3.700 GHz in gprMax FDTD and
   −28.39 dB at 3.725 GHz in gprMax DGTD. Over all 23 frequencies
   the RMS difference in complex reflection from COMSOL is 0.0761
   for gprMax FDTD and 0.0972 for gprMax DGTD.

COMSOL used 145,023 tetrahedra after three refinements at 3.7 GHz.
Repeating six samples on the preceding mesh gave a maximum change
in complex :math:`S_{11}` of 0.00084 near the minimum and a change of
0.01170 at 5.5 GHz.
The :download:`mesh comparison <../../examples/dgtd/microstrip_patch/results/summary.json>`
lists each check.

.. figure:: ../../examples/dgtd/microstrip_patch/figures/patterns.png
   :alt: Principal-plane radiation patterns from all three solvers at three frequencies.

   Total far-field magnitude in the xz and yz planes. Each pair of cuts
   shares a normalization at a given frequency. At 3.75 GHz the relative
   :math:`L^2` difference from COMSOL over both cuts is 1.69% for gprMax
   FDTD and 0.45% for gprMax DGTD. The
   :download:`angular samples <../../examples/dgtd/microstrip_patch/results/patterns.csv>`
   contain eleven frequencies. The
   :download:`complex reflection samples <../../examples/dgtd/microstrip_patch/results/s11.csv>`
   include the finer sweep around resonance.

.. _dgtd-patch-2450:

Check time and mesh convergence on a 2.45 GHz patch
---------------------------------------------------

The separate :download:`2.45 GHz model <../../examples/dgtd/patch_2450/run.py>`
uses :download:`the same geometry <../../examples/dgtd/patch_2450/geometry.json>`
for a PEC patch on a lossless substrate and a copper patch on a lossy
substrate. Both use a matched coaxial feed. The model records 51 uniform
reflection samples from 1.715 to 3.185 GHz. Two additional samples allow
power normalization at exactly 2.205 and 2.695 GHz. The far field uses
the upwind trace at both frequencies and at 2.45 GHz. The volume monitor
records complex electric and magnetic fields at 2.45 GHz.

.. code-block:: console

   python -m examples.dgtd.patch_2450.run copper --gpu 0
   python -m examples.dgtd.patch_2450.run copper --passes 1 --gpu 0
   python -m examples.dgtd.patch_2450.report runs/patch_2450/copper_p1_pass0.h5 runs/patch_2450/copper_p1_pass1.h5 --output runs/mesh

In an exploratory P1/Q1 calculation the copper transient met the stopping
criteria after 11.082 ns. A longer run on the same mesh to 16.914 ns
changed complex reflection by at most 0.0000443. One accepted refinement
pass changed it by 0.0115. For PEC the corresponding mesh change was
0.0890. All sampled minima remained at 2.4206 GHz with 29.4 MHz spacing.
The time checks alone do not establish spatial convergence.

The exploratory solves used fast feed checks. On a separate subdivided
aperture the P1/Q1 squared overlap of 0.985416 fell below the full
verification threshold of 0.999. Both P2/Q2 transients with
``--order 2 --verify-feed`` passed the full feed checks at all 53
frequencies with minimum squared overlap 0.999788. The PEC case
converged in time at 13.411 ns and the copper case at 11.662 ns.

.. figure:: ../../examples/dgtd/patch_2450/figures/comparison.png
   :alt: P2/Q2 patch reflection and normalized pattern cuts with and without material losses

   At 2.4794 GHz both models reached their lowest sampled 50 Ω
   reflection, −24.35 dB for PEC and −20.22 dB for copper. This is
   two frequency intervals above the P1/Q1 minima. At 2.45 GHz the
   ratio of radiated to accepted power was 96.66% for PEC and 71.73%
   for copper. The lossless model still has a 3.34% power deficit.

See the :download:`run instructions <../../examples/dgtd/patch_2450/README.md>`
and :download:`comparison script <../../examples/dgtd/patch_2450/report.py>`
for the raw spectra, time history and validity checks.

.. _dgtd-inset-refinement:

Refine the mesh around an inset feed
------------------------------------

Compare a fine mesh with the same model after :ref:`automatic refinement
<dgtd-mesh-refinement>`. Two narrow slots flank the feed strip. Check
where the pilot adds resolution and how the local changes affect the
smallest stable time step.

.. figure:: ../../examples/dgtd/mesh_refinement/figures/pilot.png
   :alt: Inset-fed patch, pilot marks and selected open PEC edges

   The pilot found both inner ends of the feed slots. The dashed boxes
   count hits after the solve.

.. figure:: ../../examples/dgtd/mesh_refinement/figures/mesh.png
   :alt: Original and automatically refined meshes around the two slots

   In this archived example the local element count more than tripled.
   The entire mesh grew by 5.7% and the smallest step decreased from
   0.0314 to 0.0186 ps.

To repeat the comparison on CUDA, run both commands from the
directory containing ``examples/``.

.. code-block:: console

   python -m examples.dgtd.mesh_refinement.run_dgtd --gpu 0
   python -m examples.dgtd.mesh_refinement.plot --runs runs/mesh_refinement

.. _dgtd-horn:

Check a WR-90 horn
------------------

The standalone driver in ``examples/dgtd/horn/run_dgtd.py`` defines a
22.86 × 10.16 mm air-filled rectangular feed and a 30 mm linear flare ending
at a 42 × 32 mm aperture. The dominant mode propagates along +z,
with its E-plane in yz and H-plane in xz. The DGTD eigenmode port solves the aperture on its triangular mesh
and uses a matched guide for termination. These commands run the broadband 3 ns models and
store complex feed reflection from 8 to 12 GHz and full-sphere patterns at
8, 9, 10, 11 and 12 GHz. Omit ``--gpu 0`` for Cython/OpenMP.

.. code-block:: console

    python -m examples.dgtd.horn.run_dgtd --gpu 0 --output runs/horn
    python -m examples.dgtd_subgrid.horn.dgtd_horn --gpu 0 --hybrid --output horn_five_band_hybrid
    python -m examples.dgtd.horn.run_fdtd --gpu 0 --output runs/horn

On Apple Silicon, run the standalone and embedded DGTD horns with Metal.

.. code-block:: console

    python -m examples.dgtd_subgrid.horn.dgtd_horn --metal --output horn_metal
    python -m examples.dgtd_subgrid.horn.dgtd_horn --hybrid --metal --output horn_hybrid_metal

The standalone and embedded models fit the PEC walls with Gmsh triangles.
The embedded model couples the DG air box to a 2 mm Yee host. The full Yee
reference uses 0.635 × 0.635 × 1 mm cells and a staircase flare. Its open
aperture at the last axial cell is 41.91 × 31.75 mm. Its legacy
``VirtualWaveguide`` clears the feed-width column behind the port.
In the DG and FEM models
the finite feed has a PEC back and exterior air behind it. These differences
matter when comparing a deep reflection minimum or a rear radiation null.

The archived Yee reference uses automatic tracking with midpoint
refinement. The solver added 16 mode solves and kept 24 propagating
anchors. All 41 reflection samples passed the coefficient and power
checks. The lowest sampled :math:`S_{11}` occurs at 8.4 GHz in all three
solvers, with −40.61 dB for FDTD, −40.20 dB for DGTD and −39.34 dB for
COMSOL.

The COMSOL RF reference uses quadratic Nédélec fields, cubic geometry
and a spherical PML. Adaptive refinement at 8.4 GHz sets the mesh for
the ten-frequency sweep. The comparison uses absolute directivity and
the common feed reference plane. See ``examples/dgtd/horn`` for the 5°
cuts, complex reflection, mesh checks and solve times.

See :ref:`dgtd-subgrid-horn` to measure radiation on the surrounding
Yee mesh. For coaxial feeds, compare the :ref:`monopole <dgtd-results>`
and :ref:`microstrip patch <dgtd-microstrip>`.

.. _dgtd-mpi-example:

Distribute a lossy slab simulation across two ranks
---------------------------------------------------

A pulsed dipole illuminates a conductive slab. With an MPI runtime and
``mpi4py`` installed, run the serial case and a :ref:`distributed solve
<dgtd-mpi>` on the same mesh.

.. code-block:: console

   python -m examples.dgtd.mpi.dgtd_mpi --output serial
   mpiexec -n 2 python -m examples.dgtd.mpi.dgtd_mpi --output sample

For two GPUs on a single node run

.. code-block:: console

   mpiexec -n 2 python -m examples.dgtd.mpi.dgtd_mpi --output sample_gpu --gpu 0 1

Compare ``rxs/rx1/Ez`` in ``serial.h5`` and ``sample.h5``. Inspect
``dgtd/mpi/element_rank`` in ``sample.h5`` to see how the two ranks
divide the tetrahedra.

.. _dgtd-hp-examples:

Compare local field orders in a pipe survey and a cavity
--------------------------------------------------------

Use :ref:`hp refinement <dgtd-hp>` to vary the polynomial degree
across a mesh. The first comparison checks the echo from a buried pipe.
The second checks field accuracy and cost in a smooth cavity mode.

.. figure:: ../../testing/dgtd/hp_refinement/ground/results/ground.png
   :alt: P2 and P3 triangles around a pipe and the background-subtracted receiver signal

   A 1.5 GHz buried-pipe experiment with a 1.60 to 2.50 ns receiver gate.
   Keeping at least P2 reduced the relative echo error from 13.93% to
   0.90% against the same P4 reference. The P2–P3 run used 11,892 active
   field unknowns. Uniform P3 used 13,680 and gave a smaller error of
   0.19%. The P3 cells around the outside cover the absorbing layer.

Reproducible cavity, scattering, antenna and ground experiments are in
``testing/dgtd/hp_refinement``. The buried-pipe figure can be regenerated
from the repository root with

.. code-block:: console

   python -m testing.dgtd.hp_refinement.ground.run --output runs/pipe --cases hp_floor
   python -m testing.dgtd.hp_refinement.ground.plot_ground runs/pipe/hp_floor_present.h5

.. figure:: ../../testing/dgtd/hp_refinement/high_order/results/high-order.png
   :alt: Field error and CUDA time for uniform and locally promoted orders on a graded cube

   In a smooth cavity mode on 1,296 tetrahedra, both mixed maps had
   508,032 field unknowns. Putting P6 on the largest third reduced the
   relative field error from 5.72 × 10⁻⁷ to 7.48 × 10⁻⁸ and took 377 RK
   steps instead of 513. Uniform P6 had lower error and used 653,184
   unknowns. The timings exclude setup and file output.

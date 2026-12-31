********************
Using a DGTD subgrid
********************

Choose a subgrid when a local feature needs a fitted mesh and most
of the domain can stay Cartesian. The first example measures how much
a fitted subgrid reduces the error in a buried-target echo and how much
CPU time it costs. To adapt an existing model, see :ref:`dgtd-migration` and
the :ref:`command table <solver-commands>`.

The Yee grid surrounds a rectangular subgrid of triangles in 2D or
a box of tetrahedra in 3D. A source or probe belongs to the region
that contains it. Both grids use the same global coordinates. The
host owns the outer absorbing layers and the output clock. You can
place :ref:`several subgrids on one host <dgtd-multiple-subgrids>`.

After the first run, :ref:`compare accuracy and runtime <dgtd-targets-comparison>`
for the same two targets on three grids. To adapt the model, check the
:ref:`box placement <dgtd-subgrid-box>`, :ref:`interface material
<dgtd-subgrid-media>` and :ref:`matching profile <dgtd-interface-matching>`.
See :ref:`dgtd-subgrid-output` to locate the traces from each grid.

Worked examples include a :ref:`buried pipe survey <dgtd-subgrid-pipe>`,
a :ref:`horn antenna <dgtd-subgrid-horn>` and a :ref:`plane-wave
scattering calculation <dgtd-subgrid-plane-wave>`.
See the :ref:`SubGridDGTD arguments <dgtd-args-subgrid>` in
:ref:`dgtd-api-reference` for subgrid settings and
:doc:`DGTD_subgrid_theory` for the field exchange and energy balance.

.. contents:: On this page
   :local:
   :depth: 1

.. _dgtd-targets:

First run with two buried targets
=================================

Keep the antennas and the ground surface on 5 mm Yee cells. Fit one
subgrid with a triangular mesh around a perfectly conducting (PEC)
cylinder and an air-filled void. Both cylinders extend along z. The
transmitter (Tx) and receiver (Rx) stay in air, 20 mm above the soil.
One 1.5 GHz Ricker pulse gives a 3.2 ns A-scan of the axial field
:math:`E_z`.

.. figure:: ../../examples/dgtd_subgrid/buried_targets/figures/targets_mesh.png
   :alt: A Yee grid covers air and soil. One orange rectangle in the soil encloses a triangular mesh around a metal cylinder and an air void.

   The subgrid spans x = 100–260 mm and y = 60–150 mm, one ninth of the
   domain area. The 20 mm radius conductor is centred 70 mm below the
   surface. The 15 mm radius void is centred 90 mm below it. Crosses
   show where the pilot requested extra resolution.

Save the block below as ``targets.py`` or download
:download:`targets.py <../../examples/dgtd_subgrid/buried_targets/targets.py>`.
Run ``python targets.py`` in a writable directory with gprMax and Gmsh
installed. The run writes the subgrid mesh and receiver trace to
``targets.h5``.

.. code-block:: python

   from math import inf
   import gprMax as g

   # Build the 5 mm Yee grid and fill the lower half with soil.
   scene = g.Scene()
   scene.add(g.Domain((0.36, 0.36, inf)))
   scene.add(g.DomainMode("TM"))
   scene.add(g.Discretisation((0.005,) * 3))
   scene.add(g.TimeWindow(time=3.2e-9))
   scene.add(g.OMPThreads(2))
   scene.add(g.PMLThickness(thickness_m=0.040))
   scene.add(g.Material(id="soil", er=4, se=0.01, mr=1, sm=0))
   scene.add(g.Box(p1=(0, 0, 0), p2=(0.36, 0.18, inf), material_id="soil"))

   # Keep the transmitter and receiver on the Yee grid.
   scene.add(g.Waveform(wave_type="ricker", amp=1, freq=1.5e9, id="pulse"))
   scene.add(g.HertzianDipole((0.16, 0.20, inf), "z", "pulse"))
   scene.add(g.Rx((0.20, 0.20, inf), outputs=["Ez"]))

   # Place the subgrid corners on Yee grid planes. Match the soil on
   # both sides of the boundary before adding the metal and air cylinders.
   lower = (0.10, 0.06, 0)
   upper = (0.26, 0.15, inf)
   subgrid = g.SubGridDGTD(p1=lower, p2=upper, id="targets")
   subgrid.add(g.Box(p1=lower, p2=upper, material_id="soil"))
   subgrid.add(g.Cylinder(p1=(0.15, 0.11, 0), p2=(0.15, 0.11, inf),
                          r=0.020, material_id="pec"))
   subgrid.add(g.Cylinder(p1=(0.21, 0.09, 0), p2=(0.21, 0.09, inf),
                          r=0.015, material_id="free_space"))

   # Start with a coarse mesh and quadratic edges around both targets.
   subgrid.add(g.DGTDMesh(preset="coarse", max_frequency=2.4e9, geometry_order=2))

   # With mesh_refinement=True, a short P1 pilot chooses where to refine
   # and how small to make the triangles. The Yee spacing stays at 5 mm.
   # Set it to False to skip the pilot and use the starting mesh.
   subgrid.add(g.DGTDSolver(field_order=2, mesh_refinement=True))
   scene.add(subgrid)

   g.run(scenes=[scene], outputfile="targets", cpu_precision="double")

**What belongs on each grid?** The host owns the source, receiver,
air–soil interface and 40 mm outer PML. Fill the subgrid with the same
soil before adding the targets. This leaves continuous soil across
all four coupling faces. The automatic matching policy selected
``broadband`` here. It had four clear exterior Yee rows even at the
bottom of the subgrid, the side closest to the PML.

**What runs automatically?** The :ref:`coarse preset <dgtd-mesh-presets>`
sets the starting sizes. With ``mesh_refinement=True``, a P1 pilot
driven by a copy of the Yee host picks the top 1% of eligible triangles
by field variation and chooses local sizes for Gmsh.
With Gmsh 4.15.2 the subgrid mesh grew from 266 to 275 triangles. The production
solve used quadratic geometry and fields with 12 local Verlet substeps
per Yee half step. Check ``interface_matching`` and
``substeps_per_half_step`` in the ``/dgtd`` attributes of ``targets.h5``.

.. figure:: ../../examples/dgtd_subgrid/buried_targets/figures/targets_ascan.png
   :alt: Total electric field at the air receiver with an early minimum near 1 ns and a later crest near 1.77 ns.

   The air receiver records 273 samples on the host clock in this run.
   The later crest near 1.77 ns contains the combined response of the
   buried objects. One trace alone cannot separate their contributions.

Run this block beside ``targets.h5`` to inspect the fitted mesh and
the A-scan. The mesh coordinates are global. The triangles surround
the metal cylinder and fill the air void. The receiver uses the host
clock, even when the subgrid takes several steps per host update.

.. code-block:: python

   import h5py
   import matplotlib.pyplot as plt
   import numpy as np
   from matplotlib.collections import PolyCollection

   fig, (mesh, trace) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
   with h5py.File("targets.h5") as out:
       dg = out["dgtd"]
       points = 1000 * dg["vertices"][:, :2]
       cells = dg["tri6"][:][:, [0, 3, 1, 4, 2, 5]]
       materials = dg["tri_names"].asstr()[:][dg["tri_group"][:]]
       colours = np.where(materials == "soil", "wheat", "lightblue")
       mesh.add_collection(PolyCollection(points[cells], facecolors=colours,
                                          edgecolors="teal", linewidths=0.5))
       mesh.autoscale_view()
       mesh.set(aspect="equal", xlabel="x (mm)", ylabel="y (mm)")
       print("Matching profile", dg.attrs["interface_matching"])
       print("Substeps per half step", dg.attrs["substeps_per_half_step"])

       ez = out["rxs/rx1/Ez"]
       t = ez.attrs["TimeSampleOffset"] + np.arange(ez.size) * ez.attrs["SampleInterval"]
       trace.plot(1e9 * t, ez[:])
       trace.set(xlabel="Time (ns)", ylabel="Ez (V/m)")
   plt.show()

For the annotated figures above, save the optional
:download:`plotter <../../examples/dgtd/_shared/plot_ascan.py>`
beside the output and run ``python plot_ascan.py targets.h5``.

.. _dgtd-targets-comparison:

How do accuracy and runtime compare?
------------------------------------

Repeat **the same two-target shot** with three discretisations.
The plain Yee model represents the circular boundaries on 5 mm cells.
The coupled and full DGTD models both start with the coarse preset at
2.4 GHz, P2 fields, Q2 geometry and automatic mesh refinement. Only
the full DGTD model meshes the air, soil and absorbing layers with
triangles.

.. figure:: ../../examples/dgtd_subgrid/buried_targets/figures/comparison.png
   :alt: Compared with full P4 DGTD, the subgrid reduces the relative echo error from 18.32 to 2.74 percent. Full P2 DGTD gives 1.02 percent at higher cost.

   The upper traces nearly coincide. The lower panel shows the
   difference from the refined reference. The bars compare the error
   over the full record and elapsed time for one shot.

.. list-table:: Two-thread CPU results for this scene
   :header-rows: 1

   * - Model
     - DGTD triangles
     - Relative echo error
     - Median time
   * - 5 mm FDTD
     - 0
     - 18.32%
     - 0.19 s
   * - 5 mm FDTD with a DGTD subgrid
     - 275
     - 2.74%
     - 4.46 s
   * - Standalone DGTD
     - 1,216
     - 1.02%
     - 19.70 s

FDTD gives the quickest first look. Adding the subgrid reduced the
relative error by more than a factor of six and took 23% of the full
DGTD time. Full P2 DGTD gave the closest agreement of the three.
Subgrid size, mesh resolution and host spacing all affect that balance.

**Reference check.** The CPU comparison uses two archived CUDA echoes
from full-domain DGTD with fourth-order fields (P4), cubic geometry
(Q3) and automatic refinement. The ``extra_fine`` preset at 3 GHz
produced 11,554 triangles. Repeating with the
``finer`` preset and 7,239 triangles changed the echo by 0.00033% in
relative :math:`L^2` norm. This checks sensitivity to mesh refinement.
Both references share the same solver, domain and absorbing layers.

**Error and timing.** Each model has a soil-only control, including the
empty subgrid for the coupled model. Linearly interpolate all traces onto
a common 2 ps grid over their shared duration. Subtract the control to
reduce the direct and ground returns. For echo :math:`e` and reference
:math:`r`, report :math:`100 \lVert e-r \rVert_2 / \lVert r \rVert_2`
without fitting a delay or amplitude. This measures agreement over the
whole record. The target and control can have different meshes and time
steps, so the difference includes residuals from remeshing and interpolation.

The times are medians of three double-precision ``g.run`` calls with
two OpenMP threads on a shared Intel Xeon Silver 4210.
They include meshing, pilot work, time stepping and output. Soil-only
controls and both P4 references are excluded from the three CPU times.

The :download:`timings and errors <../../examples/dgtd_subgrid/buried_targets/results/summary.csv>`
and :download:`echoes <../../examples/dgtd_subgrid/buried_targets/results/echoes.csv>`
contain the data behind the plot. See :ref:`dgtd-repeat-comparison`
to run all five models and their controls.
To refine the starting mesh while keeping the physical pulse fixed,
change ``preset="coarse"`` to ``preset="normal"`` in the first
script's ``DGTDMesh`` call.

.. _dgtd-subgrid-box:

Placing and meshing the box
===========================

#. Add each DGTD subgrid to the main Yee scene with a distinct ID. Align every box
   face with a host grid plane. In the :ref:`first model <dgtd-targets>` the subgrid spans
   x planes 20 to 52 and y planes 12 to 30 on the 5 mm host grid.
#. Use either a homogeneous isotropic background or
   :ref:`layers separated by parallel grid planes <dgtd-layers>`
   at the interface. Electric and magnetic conductivities must be finite
   and nonnegative. For a dispersive background use the same material
   law on all DG elements touching a coupling face. Inside the box
   the DG mesh supplies the material.
   A Yee solid inside the box cannot define a DG scatterer.
   Keep Yee sources, modal apertures, conductor surfaces and PMLs clear
   of the box and its exterior layer. In the first model the bottom of
   the subgrid is 60 mm above the domain boundary. The 40 mm PML leaves
   20 mm of soil, enough for four rows of 5 mm cells.
#. Declare the object and its material on the DGTD subgrid. Gmsh labels
   the exterior faces of a native box ``yee``. For imported geometry,
   assign the physical surface name ``yee`` to all six sides or supply
   a ``GmshGeometry(boundaries=...)`` mapping. Enclosed ideal walls
   use ``pec`` or ``pmc``. For a surface impedance boundary condition
   (SIBC), assign the wall the ID of a registered ``SurfaceImpedance``.
#. For a ``.geo`` file or native geometry, use ``DGTDMesh`` to select the
   resolution. By default a triangle may intersect several Yee face tiles.
   With ``match_yee=True``, Gmsh splits each tile into two triangles.
   Each matched coupling surface needs four straight Cartesian edges.
   The interior mesh follows the material geometry in either case.

For a generated mesh, ``DGTDMesh(geometry_order="auto")``
gives quadratic geometry with P2 fields. On generated meshes P1 uses linear
geometry and P3 or P4 uses cubic geometry. Choose ``geometry_order=1``,
``2`` or ``3`` to control the fit independently of the field order. A saved
``.msh`` keeps its own order. The object can have curved faces while every
triangle touching the Yee host must retain its affine map. This keeps
the electric projection and magnetic return on the same planar
triangles. See :ref:`dgtd-geometry-order` for import and validation.

For :ref:`dgtd-mesh-refinement`, set ``mesh_refinement=True`` on the
subgrid solver. A separate Yee model drives a short P1 LTS-Verlet pilot,
including sources outside the DGTD region. The main Yee grid spacing,
host time step, geometry order and ``match_yee`` choice stay fixed. The accepted mesh
has its own DGTD substep count. The production run starts with fresh
fields and material, port and PML histories. The additional pilot host
requires memory and setup time, even for a small DGTD region.
The :ref:`two-target model <dgtd-targets>` enables this pilot on the subgrid.
Set ``mesh_refinement=False`` on its solver to compare the initial
mesh with the accepted one. To set your own fraction or target size,
replace ``True`` with a :ref:`DGTDMeshRefinement <dgtd-args-refinement>`
object, as in the :ref:`standalone cylinder example <dgtd-ascan>`.

For :ref:`dgtd-hp`, also set ``hp_refinement=True`` on the solver. One
P2 pilot then guides the mesh and the local polynomial degrees. The
Yee interface stays at the maximum field order. Choose refinement
independently on each subgrid.

Inspecting a mesh
-----------------

Run ``g.run`` with ``geometry_only=True`` to export the initial mesh.
Open the ``.dgtd.vtkhdf`` file in ParaView and choose **Surface With Edges**.
For a 3D box, use **Threshold** on ``CellDimension`` with both limits
set to 3 to isolate the tetrahedra, then use **Clip** to see the interior.

Select the VTKHDF reader and run the gprMax ParaView macro. The blue
**DGTD wireframe** shows the tetrahedra. The amber **FDTD wireframe**
shows the full Cartesian host grid up to the subgrid interface. Toggle
each layer with its eye icon or adjust its **Opacity** in the display
properties. **Outer boundary** contains the Yee coupling triangles and
is hidden initially.

The macro reconstructs the host lattice from ``yee_grid_size``,
``yee_grid_spacing``, ``yee_subgrid_lower`` and ``yee_subgrid_upper`` in
the subgrid file. These describe the host cell counts, spacing in metres
and the two interface corners in Yee grid indices. No MSH file is needed.
Use a separate host ``GeometryView`` for Yee materials, sources or receivers.
Older subgrid previews need a new geometry-only export to include the host grid.

To inspect a PEC object directly, use **Threshold**
on ``CellRole`` with both limits set to 1. Set both limits to 2 to inspect the
coupling triangles. For a dielectric volume, select its ``Material`` instead.

.. _dgtd-multiple-patches:
.. _dgtd-multiple-subgrids:

Several subgrids on one Yee grid
--------------------------------

Add one ``SubGridDGTD`` per region to the same scene. Give each
subgrid a distinct ID so that its receivers and refinement diagnostics
are easy to identify. See :ref:`dgtd-two-inserts` for the declarations
and measured arrival times.

During each host step, every subgrid takes enough local steps to reach
the same magnetic and electric exchange times.
Different meshes, field orders and local step counts can share this clock.
If a subgrid has no design frequency from its own settings or the host,
it can infer one from a waveform declared on another subgrid.
Leave a gap larger than the sum of the two selected exterior widths,
including the matching rows. Use ``interface_matching="none"`` for a
one-cell exterior on each side when wider matching profiles would overlap.

With several subgrids the HDF5 groups are ``/dgtd/<id>``, for example
``/dgtd/near/rxs/rx1/Ez``. Pass that grid path to the trace reader.
Geometry previews have names such as ``run.dgtd.near.vtkhdf``. Omitted IDs
receive the next available name in the sequence ``dgtd``, ``dgtd2``, ``dgtd3``,
in declaration order. Check ``[p.id for p in scene.resolve_dgtd_regions()]``
to see the names before running. Use explicit unique names to keep paths
stable when reordering subgrids. A single subgrid retains the original
``/dgtd`` group and filenames.

When any subgrid requests mesh or hp refinement, each pass runs on one
fresh copy of the host with all subgrids present. This lets a source on
one subgrid illuminate the others. The pilot runs through the longest
requested duration. Each subgrid samples its own interval and applies
its own work budget. A subgrid that has finished refining still exchanges
fields during subsequent passes. A pilot shared by several subgrids
bypasses the hp cache used for a single subgrid. Inspect the decisions
for each subgrid in ``/dgtd/<id>/mesh_refinement``.

For ``EigenmodeStudy``, keep the excitation and all eigenmode ports on
one grid. Any subgrid can own them. The other subgrids may contain passive
scatterers and receivers.

.. _dgtd-2d-coupling:

Four-sided Yee coupling
=======================

Use an ordinary 2D FDTD scene with ``Domain`` and ``Discretisation``.
Add ``SubGridDGTD`` to the scene and declare its interior geometry on the subgrid.
The :ref:`two-target example <dgtd-targets>` fills the subgrid with the
same soil as the host before placing either object. See
:ref:`dgtd-one-insert` for a single conductor in a smaller subgrid.

Place all four sides on Yee grid lines. The adjacent DG elements and
exterior Yee halo must agree locally. Use a passive isotropic medium or
:ref:`layers separated by parallel grid lines <dgtd-layers>`. The host owns the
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

For the equations behind the planar trace, see :ref:`dgtd-2d-transfer`.
For an end-to-end comparison, see :ref:`dgtd-cylinder-comparison`.

.. _dgtd-subgrid-media:

Material interfaces and dispersive media
========================================

Conductivity, anisotropy and electric dispersion
-------------------------------------------------

The DG volume accepts finite nonnegative ``se`` in S/m and ``sm`` in
Ω/m. To give a material a frequency-dependent permittivity, define
its high-frequency ``er`` and attach one or more Debye, Lorentz or
Drude poles. Assign one material ID for an isotropic medium or three
IDs in global x, y, z order for diagonal anisotropy.

In a 3D subgrid, give the z component a separate material ID to make
only the axial response dispersive. Here ``lower`` and ``upper`` are
opposite corners of an inclusion inside the subgrid.

.. code-block:: python

   region.add(g.Material(id="transverse", er=3, mr=1, se=0, sm=0))
   region.add(g.Material(id="axial", er=2.2, mr=1, se=0.005, sm=0))
   region.add(g.AddDebyeDispersion(poles=2, er_delta=[0.8, 0.4],
                                   tau=[40e-12, 100e-12], material_ids=["axial"]))
   region.add(g.Box(p1=lower, p2=upper,
                    material_ids=["transverse", "transverse", "axial"]))

For an imported physical group named ``dielectric``, pass
``materials={"dielectric": ("transverse", "transverse", "axial")}``
to ``GmshGeometry``. The :ref:`material argument tables <dgtd-args-material>`
list the pole parameters. A DG material can extend to a coupling face.

For a homogeneous conductive background, define the material on the
host and fill the subgrid with the same material ID. Insert any targets
after the background box. Keep the target surface clear of the coupling
faces. To add dispersion, attach poles to the host material before
using it on both grids. In this fragment the high-frequency relative
permittivity is 4 and the static value is 6.

.. code-block:: python

   scene.add(g.Material(id="soil", er=4, mr=1, se=0.05, sm=0))
   scene.add(g.AddDebyeDispersion(poles=2, er_delta=[1.2, 0.8],
                                  tau=[30e-12, 200e-12], material_ids=["soil"]))

Experimental support covers one family of Debye, Lorentz or Drude
electric poles per homogeneous background. The high-frequency permittivity,
permeability, conductivities and all pole parameters must agree across
every face. A scatterer wholly inside the DG volume can have a different
law. With a :ref:`stack of layers <dgtd-layers>`, match the full law
separately on each slab and keep host material averaging enabled.
For a dispersive background both ``"auto"`` and ``"none"`` retain geometric
Whitney coupling and advance polarization on each shared electric edge.
The fitted spatial profiles exclude dispersive media, even when ``er``
and ``se`` coincide with a conductive calibration.

For the background assumptions used by the source and the observation
surface see :ref:`dgtd-scattered-plane-wave`.

Driving a dispersive material from a terminal
---------------------------------------------

Place the waveform and voltage source on the region containing the
feed. Use the global coordinates of a point inside that material.

.. code-block:: python

   region.add(g.Waveform(id="pulse", wave_type="ricker", amp=1, freq=6e9))
   region.add(g.VoltageSource(p1=feed_point, polarisation="z",
                              resistance=500, waveform_id="pulse", id="feed"))

For a rectangular current sheet add :ref:`DGTDSheetGap <dgtd-args-sheet>`
to the subgrid, then specify its name in ``gap`` with an in-plane
``polarisation``. Keep both sides inside the DGTD region, away from
the coupling interface. Subgrids use the central electric trace.
See :ref:`dgtd-sheet-theory` for the voltage and current convention.

See :ref:`dgtd-voltage-feed` for the voltage and current conventions.
The 500 Ω source uses a finite-radius line centred on ``feed_point``.
Its length is 1/10 of the free-space wavelength at the design frequency.
With ``p1`` and ``p2`` their separation gives the length. Voltage sources,
transmission lines and network terminals take ``radius="auto"`` by default
or a positive radius in metres. The warning gives the resolved radius.
Keep the complete numerical support inside the patch. The coupled mesh
pilot preserves the physical dimensions. Use a named volume ``gap`` with
``polarisation`` for higher accuracy.

Read the terminal voltage from ``/dgtd/ports/feed/Vtotal``. The terminal
attributes ``FeedRadius``, ``FeedSupportRadius`` and ``FeedCompensation``
describe the regularization. Both Verlet methods advance any series
compensation with the load. See :ref:`dgtd-terminal-geometry` and
:ref:`dgtd-line-theory` for the geometry and circuit model.

To compare the same contacts inside the patch, reuse the
:ref:`lumped-port example <dgtd-lumped-examples>`. Place both conductors
and any tagged volume in the ``SubGridDGTD`` object using global
coordinates. For example, if ``feed_point`` lies midway between two
contacts separated by 4 mm along :math:`z`, replace the voltage source
above with the following incident-wave drive. Define ``pulse`` with
half the voltage-source amplitude for the same generator voltage.

.. code-block:: python

   x, y, z = feed_point
   region.add(g.TransmissionLine(p1=(x, y, z - 0.002),
                                 p2=(x, y, z + 0.002), radius=0.0004,
                                 resistance=500, waveform_id="pulse"))

For a fitted volume, replace ``p1``, ``p2`` and ``radius`` with
``gap="feed_gap", polarisation="z"`` after adding the tagged solid to
the patch. Read the line traces from ``/dgtd/tls/tl1``.

The solver updates the current, conductivity and polarization together
at the electric midpoint. Set ``resistance=0`` to impose the waveform
at each active fine-step endpoint. Voltage and current are recorded at
the same host times, including the final sample. Both subgrid methods
default to P2 and a DG Courant factor of 0.75.

.. _dgtd-layers:

Crossing an air–soil boundary with a DGTD subgrid
-------------------------------------------------

A shallow target can lie too close to the surface to fit a subgrid
entirely in the soil. In 3D and in both 2D modes (TM and TE), several
parallel material boundaries can cross the subgrid. Each must coincide
with a Yee grid plane strictly inside the box. Layers may be lossy or
electrically dispersive.
For rough terrain inside a subgrid, see :ref:`dgtd-terrain`.

Keep the soil on the main grid, including inside the footprint of the
subgrid. Add the part of the soil inside the box to the DGTD geometry
as well. The rest defaults to free space. See :ref:`dgtd-shallow-subgrid`
for a buried cylinder and a control run with the cylinder omitted.

Interface checks
^^^^^^^^^^^^^^^^

* Use passive isotropic media with positive permittivity and
  permeability and finite nonnegative conductivities. Keep material
  averaging enabled on the host. For dispersive soils enable
  ``g.DispersiveAveraging(True)`` and match the pole laws on each side.
* Extend each layer through the one-cell exterior of the subgrid.
  Keep other targets, sources and PMLs out of that exterior. Targets
  inside the subgrid must leave the coupling boundary intact.
* Split the DG boundary at the plane. Each coupling triangle or edge
  must lie in one layer and its element must match the local host
  material. Other mesh vertices can be independent of the host grid.
* Use ``"auto"``, ``"auto-scan"`` or ``"none"`` for ``interface_matching``.
  All three select geometric Whitney coupling here. The fitted homogeneous
  profiles cannot cross a material boundary.

Shared samples use the local Yee material. At the plane, tangential
electric and normal magnetic samples use the host's mixed material,
including its magnetic averaging rule. Because the plane lies strictly
inside the box, clipping a dual cell at the exterior removes equal
fractions from its two layers. The same remaining volume multiplies
storage and conductivity. The exchange keeps the power-adjoint pairing
and uses a midpoint loss update for each distinct local rate. A transverse
edge on a dispersive interface carries the oscillators of each adjacent
material, weighted by its share of high-frequency electric storage.

Inspect the ``/dgtd`` HDF5 attributes ``yee_layer_axis``,
``yee_layer_index`` and ``yee_layer_materials`` to verify the inferred
planes. The index counts grid intervals from the origin. It is a scalar
for a single plane and an ordered vector for a stack. The JSON array
of material IDs lists the lower-coordinate side first.
``yee_electric_loss_rate`` and ``yee_magnetic_loss_rate`` contain the
sorted distinct rates in inverse seconds on the shared samples. They
remain scalars for a homogeneous exterior.

.. _dgtd-subgrid-integrator:

Time steps and field order
==========================

The :ref:`first model <dgtd-targets>` uses the default full host Courant step.
The DG solver scales its own stability estimate by the ``courant`` argument
of ``DGTDSolver`` (default 0.75). It takes an integer number of fine
substeps in each Yee half step. Smaller elements, a higher polynomial
order, port backing or faster material response can increase that count.
On curved tetrahedra
the empirical :ref:`wave step estimate <dgtd-curved-cfl>` also accounts
for increases in the trace and gradient bounds. Choose P1 through P4
with ``field_order``. The default is P2.

The solver also checks how fast the shared electric edges can
oscillate. For example, a high-permittivity dielectric can slow waves
inside the box while the surrounding Yee cells remain in vacuum. In
that case the edge limit can require extra substeps. The ``/dgtd``
attributes ``edge_dt_limit`` and ``element_dt_limit`` give the interface
and minimum element limits in seconds. The actual
substep ``dt`` can be shorter to satisfy the other limits and divide
the Yee half step evenly.

``DGTDSolver(time_integrator="auto")`` selects local time stepping with
Störmer–Verlet (``"lts-verlet"``) for every DGTD subgrid. For a uniform
DG step, select ``"verlet"``. Both methods support all interface matching
profiles and the same materials, sources, ports, walls and monitors.
Both use alternating fluxes on the four sides of a planar subgrid or the
six faces of a box. The interior DG flux is centred. In 3D a modal
port's backing PML adds local jump damping. A :ref:`planar matched
port <dgtd-2d>` uses a lossless, nondispersive guide fill with the
port line inside the subgrid. The main grid controls the run duration
through ``TimeWindow``.

The first example enables mesh refinement and sets the field order.
To specify the integrator and number of levels explicitly, replace
its ``DGTDSolver`` call with this one.

.. code-block:: python

   subgrid.add(g.DGTDSolver(field_order=2, time_integrator="lts-verlet",
                            lts_levels=4, mesh_refinement=True))

The default four levels allow DG electric fields and their polarization
states to advance at :math:`h,2h,4h,8h`. Here :math:`h` is the fine DG
step. The longest local step must fit inside a **Yee half step**.
Choose ``lts_levels`` from 1 to 4. Changing it leaves the host step
and output times unchanged. One level gives uniform Verlet.

The shared electric edges and adjacent exterior magnetic samples use
the fine clock. All tetrahedra or triangles sharing a dipole also use
this clock. Moving the source in a scan updates that selection for
each shot, even when the mesh is reused. Magnetic updates include
contributions from all electric groups that touch a face.
Each terminal, including a hard source or a
rational load, keeps its whole gap on the fine step. Both sides of a
local plane-wave sheet also use the fine step. A modal port keeps its
backing and reference plane on this step. The solver includes the face
neighbours of magnetic loss, impedance walls and port backings in the
fine group so each magnetic history advances exactly once per update.

For LTS-Verlet, ``/dgtd/element_time_stride`` gives each element's
electric step multiplier. The ``lts_levels`` attribute gives the configured
limit. The number of elements with a multiplier greater than one is
``slow_triangles`` in 2D and ``slow_tetrahedra`` in 3D. Some levels
may be empty. The solver rounds the fine step count per Yee
half step up to a multiple of the largest active stride. With only
one group the solver uses ordinary Verlet. Neighbor updates and this
rounding can cost more than the larger steps save. Compare accuracy
and elapsed time against ``"verlet"`` on the same mesh.

At large host steps, fast oscillations at the interface can appear at
lower frequencies in the recorded fields. As the estimated interface
bandwidth rises above the host Nyquist frequency, Verlet gradually
increases the filter strength in both directions of the exchange.
The ``exchange_filter_s2`` attribute on ``/dgtd`` records the
coefficient in seconds squared. Zero indicates
that the filter is inactive. See :doc:`DGTD_subgrid_theory` for the
criterion. Validate at the production step. When investigating a suspected
time alias, a supplementary time-step comparison can distinguish a folded
frequency from a physical resonance by changing the sampling frequency.

Selecting a backend and reading the output
==========================================

On CPU and CUDA the DGTD fields use double precision. The Yee fields
follow ``cpu_precision`` or ``gpu_precision`` in ``g.run`` and default to
single precision. Use ``cpu_precision="double"`` or ``gpu_precision="double"``
for a double-precision host. Pass ``gpu=[0]`` to ``g.run`` to select
CUDA device 0. At ``log_level=20``, the solver reports the selected
matching profile, its exterior width and the number of substeps per
Yee half step.

For a planar subgrid, CUDA and native Metal apply the port and plane-wave loads at
each local substep. The GPU samples receivers and accumulates modal and
radiation spectra. Requesting a snapshot transfers the
interpolated samples. A P1 pilot transfers the peak refinement scores
once at the end of the pilot.

.. _dgtd-subgrid-metal:

Running on Apple Silicon
------------------------

Pass ``metal=True`` to ``g.run``. Leave ``DGTDSolver(backend="auto")``
at its default or specify ``backend="metal"``. Omit ``subgrid=True``,
which enables HSG subgrids. The GPU advances both grids in single
precision and transfers fields across the interface. The ``/dgtd`` group
records ``backend="Metal"`` and ``field_precision="single"``.

For double precision, pass ``metal=True, gpu_precision="double"`` to
``g.run``. Both triangular and tetrahedral regions share their fields
with OpenMP. The GPU uses software binary64 arithmetic for the Verlet
updates, including nested local steps. OpenMP evaluates face fluxes
and the Yee interface. Expect extra synchronization and compare run
times on the same mesh. The ``/dgtd`` attributes report
``backend="Metal+OpenMP"``, ``field_precision="double"`` and
``operator_arithmetic="software binary64 + CPU FP64"``.

Metal supports straight and curved tetrahedra, impedance walls,
conductive and dispersive bulk materials, and all interface matching
profiles with Verlet or LTS-Verlet. :ref:`DGTD hp refinement <dgtd-hp>`
supports P1 through P4 in triangular and tetrahedral subgrids. Elements
at the Yee interface retain the maximum order. For a standalone tetrahedral model,
see :ref:`dgtd-domain-metal`.

.. _dgtd-subgrid-output:

Measurements on the two grids
------------------------------

A host receiver writes to ``/rxs/rx1``. A receiver declared on a single
subgrid writes to ``/dgtd/rxs/rx1``. Both sample at the host interval.
Read the individual dataset's ``SampleInterval`` and ``TimeSampleOffset``
when comparing traces. See :ref:`dgtd-coupled-scan` for both receivers
in one model.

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
``yee_electric_poles`` gives the largest number of electric polarization
poles on any shared edge. The material parameters appear in
``constitutive_axes_xyz``.

Add a ``HertzianDipole`` or ``MagneticDipole`` to the subgrid to drive
the DG fields at a point. See :ref:`dgtd-point-dipoles` for the source units
and a scan using ``SrcSteps``.

Add ``Rx``, ``RxArray`` or ``Snapshot`` to the subgrid to sample its
element polynomials. Place probes on either side of a discontinuity to
resolve both traces. A point exactly on an interface uses the first
containing tetrahedron.

A subgrid-owned ``NTFFSurface`` follows paired interior faces in 3D or
edges in 2D. The subgrid uses a **centered trace**. It averages the
electric and magnetic fields on the two elements at each matched node
and uses these averages to form equivalent currents. Both traces are
sampled together once per Yee time step, including with local time
stepping. The frequency group records ``trace="centered"``. For KSIR,
both normal derivatives use the same outward box normal before averaging.
See :ref:`dgtd-radiation` for the derivative jump diagnostic.

Keep both adjacent elements clear of ports, walls, absorbing layers and
the coupling boundary. For a homogeneous transform use a single lossless
material. Native CAD generation fits the active rectangles automatically.
With imported geometry, partition the mesh at the requested surface as
in the :download:`horn example <../../examples/dgtd_subgrid/horn/dgtd_horn.geo>`.
A normalized scattering measurement needs one active plane wave across
the entire model.
Disable additional drives in the host and every other subgrid. Passive
probes can remain in place.

For gain and efficiency, associate all port outputs on the measuring
subgrid. The host and other subgrids must have no active sources.
With ``save_surface_dft=True``, compare the net spectral flux on a
closed homogeneous box with the antenna's accepted power and the
integrated far field. The centered electric and magnetic traces use
the same synchronized time, including in a subcycled model.
See :ref:`dgtd-radiation` for the power diagnostics.

**Find a snapshot.** With ``outputfile="scan"``, the host writes
``scan_snaps/field.h5`` for a snapshot named ``field``. A subgrid with
``id="near"`` writes ``scan_snaps/near/field.h5``. The same directory
rule applies to triangular and tetrahedral subgrids and to VTKHDF.
Each snapshot uses its filename's basename in the assigned directory.

.. _dgtd-interface-matching:

Reducing reflection at the interface
=====================================

This section describes the six faces of a 3D box. For TM and TE in a
plane see :ref:`dgtd-2d-interface-matching`.

Even in vacuum, the same tangential electric field can produce different
magnetic responses on the two grids. This mismatch reflects part of the
incident wave. To reduce the return, gprMax adjusts electric and magnetic
masses in the Yee cells next to each face. Set ``interface_matching``
on ``SubGridDGTD`` to choose the correction. The separate
``DGTDMesh(match_yee=...)`` setting controls boundary triangulation.

.. list-table:: Available matching options
   :class: api-parameters
   :header-rows: 1
   :widths: 26 11 15 15 16 17

   * - Profile
     - Yee rows
     - Impedance matching
     - Transverse correction
     - Edge and corner matching
     - Transmission phase correction
   * - ``"auto"``
     - 1–4
     - Automatic
     - Automatic
     - Automatic
     - —
   * - ``"auto-scan"``
     - 1–4
     - Common
     - Common
     - Common
     - —
   * - ``"none"``
     - 1
     - —
     - —
     - —
     - —
   * - ``"compact"``
     - 3
     - ✓
     - —
     - —
     - —
   * - ``"broadband"``
     - 4
     - ✓
     - ✓
     - ✓
     - —
   * - ``"broadband-phase"``
     - 4
     - ✓
     - ✓
     - ✓
     - ✓

In vacuum the default ``"auto"`` tries ``"broadband"`` first, then ``"compact"``,
then ``"none"``. It checks all six faces and uses one profile for the
whole box. A moving source can change the selection between shots on
a reused mesh. Use ``"auto-scan"`` to :ref:`choose a common profile across
shots <dgtd-scan>`. For a controlled comparison, request a profile explicitly.
The solver then reports an error if that profile cannot be used.

.. code-block:: python

   region = g.SubGridDGTD(
       p1=(0.036,) * 3, p2=(0.048,) * 3, interface_matching="broadband"
   )
   region.add(g.DGTDMesh(max_frequency=8e9, match_yee=False))
   region.add(g.DGTDSolver(field_order=2))

* Use ``"none"`` for the geometric Whitney reference. Even this option
  requires one eligible exterior layer.
* Use ``"compact"`` when only three rows are available. It adjusts the
  diagonal masses and keeps the original Whitney trace.
* Use ``"broadband"`` for general scattering. It also corrects the
  tangential fields passed to Whitney interpolation and the magnetic
  return, with separate weights for face interiors, edges and corners.
  One fixed set of coefficients covers the pulse. The calibration
  targets 6–10 Yee cells per wavelength. Reflection can still increase
  near a deep angular minimum.
* Use ``"broadband-phase"`` to reduce the phase advance through a finite
  box for near-axial waves. It applies an additional delay to the mean
  and two slopes of each tangential field over a group of samples on
  the face. Samples within each group interact in one host step. For
  oblique incidence or backscatter, compare with ``"broadband"`` on the
  same mesh. The phase correction can increase the error and is never
  automatic.

The matching network works with both Verlet methods. Under LTS-Verlet,
the shared electric edges and adjoining magnetic samples still exchange
fields at every fine step. The remaining exterior rows keep the host
step. A slower tetrahedron inside the box does not change the matching
profile. The two automatic choices are independent. ``time_integrator``
selects the DG stepping method and ``interface_matching`` selects the
profile allowed by the Yee host.

Matching requires a cubic, nondispersive Yee host at the full 3-D
Courant step. For a reduced host step, ``"auto"`` selects ``"none"``.
For the explicit matched profiles, leave the indicated number
of homogeneous, lossless, isotropic cells with :math:`\epsilon_r=\mu_r=1`
between every box face and the boundary or PML.
A material with these properties can have any name. A dielectric target
can sit inside the DG box. Keep Yee sources, ports, TF/SF and NTFF
surfaces, impedance surfaces, SAR samples and Yee subgrids clear of
the matched layers. The solver checks the surrounding solid cells,
staggered material IDs and the samples read by the outermost curls.

For electric conductivity, ``"auto"`` looks up a spatial calibration in
``gprMax/dgtd/material_matching.py``. The keys are relative permittivity,
conductivity times cell width in siemens, and the cube width in cells.
The experimental entries apply to P2 cubes four or six cells wide with
:math:`\mu_r=1`, zero magnetic conductivity and the same medium touching
the interface on both sides. For example, 0.01 S/m at 3 mm has the same
key as 0.015 S/m at 2 mm. The selection tries an eligible four-row fit,
then an eligible three-row fit, subject to the same clearance checks.
Missing entries, failed calibration comparisons and insufficient clearance
give geometric Whitney coupling. There is no interpolation or runtime
optimisation. The one-cell exterior must still be valid. The calibration
uses homogeneous subgrids. Accuracy with other meshes, targets and sources
can differ from the measured results.

The CPU, CUDA and Metal bulk updates use a private copy of the material index
array. Physical material IDs remain unchanged. The modified masses enter
the usual exchange bound, so the exchange coefficient and fine step count
can change. Interference between faces and the target can still increase the error of a finite
scattering calculation. Place field probes beyond all matched rows when
comparing with an unmodified Yee field. Within those rows the conserved
magnetic flux uses the local mass weights.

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

.. _dgtd-subgrid-examples:

Examples
========

.. contents:: In this section
   :local:
   :depth: 2

Run the ``examples.*`` commands from the directory containing ``examples/``.
Use a source checkout or create a writable copy once.

.. code-block:: console

   python -m gprMax.examples copy coupled-work
   cd coupled-work

Commands using ``testing/`` reproduce validation studies. Run those
from the root of a source checkout.

.. _dgtd-repeat-comparison:

Repeat the two-target accuracy and timing comparison
-----------------------------------------------------

Use the same pulse, antenna positions and soil as in the
:ref:`first A-scan <dgtd-targets>`. The comparison script constructs a
soil-only control for each model and records the cost of the target runs.

To reproduce the comparison, allow time for the two P4 calculations
and their controls. The default uses the CPU throughout. Append
``--reference-gpu 0`` to use CUDA for the P4 runs only, as in the
published comparison on a TITAN RTX.

.. code-block:: console

   python -m examples.dgtd_subgrid.buried_targets.compare --output comparison

Compare ``comparison/summary.csv``, ``comparison/echoes.csv`` and
``comparison/comparison.png`` with the :ref:`published results
<dgtd-targets-comparison>`. To rerun just the coupled shot and generate
the two annotated figures, use the following commands.

.. code-block:: console

   python -m examples.dgtd_subgrid.buried_targets.run
   python -m examples.dgtd._shared.plot_ascan targets.h5

.. _dgtd-one-insert:

Fit one subgrid around a buried conductor
-----------------------------------------

To adapt the :ref:`buried conductor <dgtd-buried-cylinder>`, use a
360 mm square Yee domain with 5 mm cells and a 45 mm outer PML.
Keep the source, receiver and soil on the host. Fill the subgrid with
that same soil before placing the cylinder. The following fragment
assumes that ``scene`` already contains the host and the ``soil`` material.

.. code-block:: python

    from math import inf

    a, b = (0.135, 0.060, 0), (0.225, 0.150, inf)
    subgrid = g.SubGridDGTD(p1=a, p2=b, id="target", interface_matching="auto")
    subgrid.add(g.Box(p1=a, p2=b, material_id="soil"))
    subgrid.add(g.Cylinder(p1=(0.18, 0.105, 0), p2=(0.18, 0.105, inf),
                           r=0.02, material_id="pec"))
    subgrid.add(g.DGTDMesh(max_frequency=2e9, geometry_order=2, match_yee=False))
    subgrid.add(g.DGTDSolver(field_order=2, time_integrator="lts-verlet"))
    scene.add(subgrid)

Run the coupled model with a 1 GHz pulse and compare the echo with
the :ref:`standalone and Yee results <dgtd-cylinder-comparison>`.

.. code-block:: console

   python -m examples.dgtd.buried_cylinder.dgtd_cylinder_2d --solver subgrid --mode TM

.. _dgtd-two-inserts:

Follow a pulse through two subgrids
-----------------------------------

Add one ``SubGridDGTD`` per region to the same scene. For example, on
a TM grid spanning 240 mm by 120 mm with 5 mm cells, add two subgrids
that each record the axial electric field.

.. code-block:: python

   from math import inf

   for name, x in (("near", 0.06), ("far", 0.16)):
       subgrid = g.SubGridDGTD((x - 0.01, 0.05, 0), (x + 0.01, 0.07, inf), id=name)
       subgrid.add(g.DGTDMesh("coarser", max_frequency=6e9))
       subgrid.add(g.Rx((x, 0.06, inf), id="middle", outputs=["Ez"]))
       scene.add(subgrid)

Run the complete model with the following command.

.. code-block:: console

   python -m examples.dgtd_subgrid.multiple_subgrids.dgtd_subgrids

The example writes ``two_subgrids.h5``. Append ``--refine`` to run a shared
refinement pilot and write ``two_subgrids_refined.h5`` instead.
Over the 1.5 ns record, the absolute field peaks at about 0.55 ns in
the near subgrid, 0.90 ns in the far subgrid and 1.06 ns at the Yee receiver.

.. _dgtd-shallow-patch:
.. _dgtd-shallow-subgrid:

Place a shallow cylinder below an air–soil boundary
----------------------------------------------------

The 3D version uses a 160 mm cube with a 5 mm Yee lattice. The soil
fills the lower half up to y = 80 mm, on plane 16. The subgrid spans
60 to 100 mm along each axis, so the surface passes through its centre.
The TM and TE versions use the same cross-section in the x–y plane
and extend the cylinder along z. The :ref:`layer checks <dgtd-layers>`
apply to both media.

.. code-block:: python

   scene.add(g.Material(id="soil", er=4, mr=1, se=0.01, sm=0))
   scene.add(g.Box(p1=(0, 0, 0), p2=(0.16, 0.08, 0.16), material_id="soil"))
   lo, hi = (0.06,) * 3, (0.10,) * 3
   subgrid = g.SubGridDGTD(p1=lo, p2=hi, id="shallow")
   subgrid.add(g.Box(p1=lo, p2=(0.10, 0.08, 0.10), material_id="soil"))
   subgrid.add(g.Cylinder(p1=(0.08, 0.07, 0.07), p2=(0.08, 0.07, 0.09),
                          r=0.005, material_id="pec"))
   subgrid.add(g.DGTDMesh(preset="coarse", max_frequency=4e9))
   subgrid.add(g.DGTDSolver(field_order=2, time_integrator="lts-verlet"))
   scene.add(subgrid)

The cylinder belongs only to the DG mesh. To run the complete example,
choose a mode and compare the coupled model to a full Yee grid. Start
with the cylinder omitted to isolate the effects of the interface.

.. code-block:: console

   python -m examples.dgtd_subgrid.layers.dgtd_layers --mode TM --empty
   python -m examples.dgtd_subgrid.layers.dgtd_layers --mode TM --empty --yee
   python -m examples.dgtd_subgrid.layers.dgtd_layers --mode TM
   python -m examples.dgtd_subgrid.layers.dgtd_layers --mode TM --yee

The first receiver records the transmitted pulse in soil. The peak
absolute ``rxs/rx1/Ez`` fell from about 1,275 V/m in
``coupled_TM_layers.h5`` to 502 V/m in ``coupled_TM_target.h5``.
At the second receiver in air, subtract the empty trace from the
target trace to isolate the cylinder response. Use the corresponding
Yee control for ``yee_TM_target.h5``. A 5 mm grid represents the
10 mm diameter with just two cells, so check mesh convergence before
interpreting differences between the two echoes.

Replace ``--mode TM`` with ``--mode TE`` to record ``Hz`` or with
``--mode 3D`` to model a finite cylinder and record ``Ez``.

.. _dgtd-subgrid-cad:

Compare interface matching and material loss on an imported mesh
----------------------------------------------------------------

The supplied CAD model loads ``dgtd_sphere.geo``. A Yee dipole
illuminates a dielectric sphere inside a 12 mm subgrid. One probe
lies inside the target and a second measures transmission on the host.
The default run uses 200 host samples, quadratic fields and curved
tetrahedra. Use the same mesh and pulse for each comparison.

Run the lossless sphere with automatic matching, geometric masses and
phase correction, then give the sphere an electric conductivity of
0.005 S/m. Each comparison uses LTS-Verlet. The default backend is
Cython/OpenMP. With the corresponding accelerator installed, append
``--gpu 0`` for CUDA or ``--metal`` for Apple Metal.

.. code-block:: console

   python -m examples.dgtd_subgrid.dielectric_sphere.dgtd_sphere --integrator lts-verlet --output sphere
   python -m examples.dgtd_subgrid.dielectric_sphere.dgtd_sphere --integrator lts-verlet --interface-matching none --output sphere_unmatched
   python -m examples.dgtd_subgrid.dielectric_sphere.dgtd_sphere --integrator lts-verlet --interface-matching broadband-phase --output sphere_phase
   python -m examples.dgtd_subgrid.dielectric_sphere.dgtd_sphere --integrator lts-verlet --conductivity 0.005 --output sphere_lossy

The CPU and CUDA commands use double precision on both grids.
For a single-precision run on Apple Silicon, use the following command.

.. code-block:: console

   python -m examples.dgtd_subgrid.dielectric_sphere.dgtd_sphere --metal --output sphere_metal

Read the two probes
^^^^^^^^^^^^^^^^^^^^

The first CPU command in the matching comparison writes ``sphere.h5``.
For the Metal run, change the filename below to ``sphere_metal.h5``.
The ``/dgtd`` group contains the mesh, integration settings and
measurements owned by the subgrid. Read the two z components at the
host sampling interval.

.. code-block:: python

   import h5py
   import numpy as np

   with h5py.File("sphere.h5") as out:
       dg = out["dgtd"]
       print(dg.attrs["coupling"], dg.attrs["time_integrator"])
       print(dg.attrs["order"], dg.attrs["geometry_order"], dg.attrs["curved_tetrahedra"])
       print(np.unique(dg["element_time_stride"][:], return_counts=True))
       print(dg.attrs["interface_matching"], dg.attrs["interface_matching_reason"])
       print(dg.attrs["interface_matching_rows"], dg.attrs["phase_correction"])
       print(dg.attrs["tetrahedra"], dg.attrs["substeps_per_half_step"])
       for field in (dg["rxs/rx1/Ez"], out["rxs/rx1/Ez"]):
           peak = np.argmax(np.abs(field[:]))
           time = field.attrs["TimeSampleOffset"] + peak * field.attrs["SampleInterval"]
           print(field.name, abs(field[peak]), "V/m at", time * 1e9, "ns")

With automatic matching, the internal and downstream probes reach
their largest absolute fields at about 0.28 ns and 0.35 ns. Compare
``sphere.h5`` with ``sphere_unmatched.h5`` and ``sphere_phase.h5`` to
see how the coupling changes the transmitted pulse. Compare only
``sphere.h5`` and ``sphere_lossy.h5`` to isolate the effect of conductivity.

Inspect the imported mesh
^^^^^^^^^^^^^^^^^^^^^^^^^^

To inspect the matched mesh before solving, run the following command.

.. code-block:: console

   python -m examples.dgtd_subgrid.dielectric_sphere.dgtd_sphere --match-yee --geometry-only --output sphere

Open ``sphere.dgtd.vtkhdf`` in ParaView, click **Apply** and choose
**Surface With Edges**. Use **Threshold** on ``CellDimension`` with both
limits set to 3 to isolate the tetrahedra, then use **Clip** to see the
interior. The subgrid uses global metres and aligns with a separate
``GeometryView`` of the Yee host.

Open ``sphere.dgtd.msh`` in Gmsh. It retains the original CAD units. Reimport it with the same
``length_scale`` and ``origin`` as the CAD model, omitting ``DGTDMesh``.
In this example one CAD unit is a millimetre. An imported geometry can
supply the bounds when ``p1`` and ``p2`` are both omitted.

.. figure:: ../../images_shared/dgtd_physics_sphere_section.png
   :alt: Two tetrahedral meshes of a dielectric sphere embedded in a Cartesian Yee grid.

   The sphere facets can be refined independently of the rectangular
   coupling mesh. The illustration uses a 1 mm Yee lattice.

.. _dgtd-empty-profile:

Choosing a profile for a finite box
-----------------------------------

The archived empty subgrid test used uniform Verlet. It compares
the complex electric field with a
uniform Yee run at seven frequencies spanning 6–10 cells per wavelength.
Two upstream planes measure the relative field difference. It includes
returns from the far face, edges and corners. Two downstream planes
measure the transmission phase relative to the Yee field.

.. figure:: ../../testing/dgtd/subgrid_interface_matching/figures/comparison.png
   :alt: Upstream field residuals and transmission phase errors at normal and 45 degree incidence for each matching profile.

   The vacuum subgrid spans 8 by 10 by 10 Yee cells and contains 4,800
   P2 tetrahedra. The automatic setting selected broadband matching
   at both angles.

At normal incidence, ``"broadband"`` reduced the RMS upstream residual
from 11.340% with Whitney coupling to 3.160%. Adding the phase correction
reduced the RMS transmission phase error from 3.774° to 0.235° and
raised the upstream residual slightly to 3.261%. At 45°,
``"compact"`` gave the lowest upstream residual (0.730%) and
``"broadband"`` gave the smallest phase error (0.079°).

.. code-block:: console

   python -m testing.dgtd.subgrid_interface_matching.compare --gpu 0 --output runs/subgrid_interface_matching/comparison
   python -m testing.dgtd.subgrid_interface_matching.plot --runs runs/subgrid_interface_matching/comparison --output runs/subgrid_interface_matching/comparison

.. _dgtd-subgrid-surveys:

Scanning over a subgrid
-----------------------

.. _dgtd-subgrid-pipe:

Locate a buried pipe
^^^^^^^^^^^^^^^^^^^^

Keep the antennas on a 5 mm Yee grid and fit the conducting pipe
inside a triangular mesh. The boundary between the grids is entirely
in soil. The first command records a single A-scan over the pipe.
The second moves both antennas through nine positions.

.. code-block:: console

   python -m examples.dgtd_subgrid.buried_pipe.run --single --output runs/coupled_centre
   python -m examples.dgtd_subgrid.buried_pipe.run --output runs/coupled_pipe

Inspect ``trace.png`` in the first directory. Look for the positive
return in the 1.65–2.40 ns gate. In the second directory, compare
``picks.csv`` with the apex of the reflection in ``scan.png``.

.. figure:: ../../examples/dgtd_subgrid/buried_pipe/results/scan.png
   :alt: Antennas on the Yee grid above a triangular region containing the pipe

   FDTD with a DGTD subgrid. Only the neighbourhood of the pipe uses
   triangles. At the midpoint of 180 mm, the crest arrives at 1.852 ns.

The :ref:`standalone pipe survey <dgtd-pipe>` gives 1.850 ns. The
difference is small for these particular models. Refine the meshes
before interpreting the amplitudes. To isolate a reflection from
the interface, repeat the survey without the pipe and keep the
subgrid in place.

.. _dgtd-scan:

Previewing the matching profile for a scan
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Moving a transmitter closer to a DGTD box can leave too few unaffected
Yee rows for a fitted interface. The default ``interface_matching="auto"``
chooses a profile independently for each shot. To check the entire
trajectory before solving, use ``geometry_fixed=True`` and
``geometry_only=True`` with two or more shots.

.. code-block:: python

   import json
   from math import inf
   from pathlib import Path

   import gprMax as g

   def scene(matching="auto"):
       model = g.Scene()
       model.add(g.DomainMode(mode="TM"))
       model.add(g.Domain(p1=(0.12, 0.12, inf)))
       model.add(g.Discretisation(p1=(0.005,) * 3))
       model.add(g.PMLThickness(thickness=3))
       model.add(g.TimeWindow(time=1.5e-9))
       model.add(g.Waveform(wave_type="ricker", amp=1, freq=3e9, id="pulse"))
       model.add(g.HertzianDipole(p1=(0.025, 0.035, inf), polarisation="z",
                                 waveform_id="pulse"))
       model.add(g.SrcSteps(p1=(0.005, 0, 0)))
       model.add(g.Rx(p1=(0.09, 0.06, inf), outputs=["Ez"]))

       subgrid = g.SubGridDGTD(p1=(0.05, 0.05, 0), p2=(0.07, 0.07, inf),
                               interface_matching=matching)
       subgrid.add(g.DGTDMesh(preset="coarser", max_frequency=6e9))
       subgrid.add(g.DGTDSolver(field_order=2, time_integrator="lts-verlet"))
       model.add(subgrid)
       return model

   g.run(scenes=[scene()], outputfile="survey", n=3,
         geometry_fixed=True, geometry_only=True)
   report = json.loads(Path("survey.dgtd.scan.json").read_text())
   for shot in report["shots"]:
       print(shot["shot"], shot["nearest_source"], shot["clear_rows"], shot["profile"])

The source moves one cell towards a vacuum subgrid between shots.
To preview the same positions with a magnetic dipole in TE or an
electric dipole in 3D, run the commands below. Add ``--common`` to
select one matching profile for the entire scan.

.. code-block:: console

   python -m examples.dgtd_subgrid.scan.dgtd_scan --mode TE --preview
   python -m examples.dgtd_subgrid.scan.dgtd_scan --mode 3D --preview

.. list-table:: Expected profile choices
   :header-rows: 1

   * - Shot
     - Clear rows
     - ``"auto"``
     - ``"auto-scan"``
   * - 1
     - 4
     - ``broadband``
     - ``none``
   * - 2
     - 3
     - ``compact``
     - ``none``
   * - 3
     - 2
     - ``none``
     - ``none``

Holding the profile fixed
~~~~~~~~~~~~~~~~~~~~~~~~~

Choose ``interface_matching="auto-scan"`` when comparing shots that should
share one coupling stencil. The solver takes the widest eligible
automatic profile that fits every requested position. In the example
only the one-row geometric profile fits shot 3. Requesting only the
first two shots would allow the three-row compact profile for both.

.. code-block:: python

   g.run(scenes=[scene(matching="auto-scan")], outputfile="common",
         n=3, geometry_fixed=True)

Compare ``rxs/rx1/Ez`` in ``common1.h5`` through ``common3.h5``. Over the
1.5 ns record, the largest absolute field moves from 0.672 ns to 0.660 ns
and then to 0.637 ns as the transmitter approaches the receiver. A
physical time window also captures the pulse in the 3D example, where a
shorter Yee time step gives more samples over the same duration.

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
``survey.dgtd.scan.json`` in the example above. With two subgrids named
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

A driven antenna inside the subgrid
-----------------------------------

The coupled monopole example places a coaxial feed, ground disk, pin
and near-to-far-field monitor on the subgrid. A native eigenmode port
launches a pulse up the coax. The DGTD subgrid passes the radiation
to the surrounding Yee grid, whose PML absorbs it.

.. code-block:: console

   python -m examples.dgtd.coaxial_monopole.run_dgtd --coupled --output .

Use ``--integrator verlet`` and a separate output directory to compare
uniform stepping with the LTS-Verlet default on the same antenna. Add
``--through`` for a two-port line with an analytic transmission phase.
In an archived four-level P2 run, this line used 8,105, 2,873, 2,065 and 2,630 elements
at :math:`h,2h,4h,8h` respectively. The maximum transmission phase
error was 0.0482° compared with 0.0494° for uniform Verlet.

The Python version below uses the same antenna builder and writes
the same output filename. If you run both, change the output stem
in the Python script and in the reader. The command-line driver
enables a mesh refinement pilot by default.
Add ``--no-mesh-refinement`` to that command to compare with the
unrefined mesh in this script.

.. code-block:: python

   import gprMax as g
   from examples.dgtd.coaxial_monopole.monopole import add_monopole, point

   scene = g.Scene()
   # The host sets the outer dimensions, Yee cell size and absorbing boundary.
   scene.add(g.Domain(p1=(0.096,) * 3))
   scene.add(g.Discretisation(p1=(0.002,) * 3))
   scene.add(g.TimeStepStabilityFactor(f=0.5))
   scene.add(g.TimeWindow(time=1.2e-9))
   scene.add(g.OMPThreads(n=4))
   scene.add(g.PMLThickness(thickness=6))

   # The subgrid owns the fitted geometry, numerical feed, NTFF surface and mesh.
   subgrid = g.SubGridDGTD(id="feed", p1=point(-30, -30, -30),
                          p2=point(30, 30, 30))
   add_monopole(subgrid)
   scene.add(subgrid)
   g.run(scenes=[scene], outputfile="dgtd_subgrid",
         cpu_precision="double", gpu_precision="double")

In this drawing, ``point(0, 0, 0)`` is the centre of the ground disk,
48 mm along each global axis. The 60 mm subgrid extends from 18 to 78 mm
on each axis of the 96 mm Yee box. As both endpoints are multiples of the
2 mm host spacing, each face lands on a grid plane.

When adapting a standalone device, pass the subgrid to the same geometry
and feed builder (here ``add_monopole(subgrid)``). Add each device solid
once, on the subgrid, so Gmsh can partition it before meshing. A solid
added to the main scene follows the Yee rasterization path. The coax's
backing PML still terminates its shielded feed. The outer radiation PML
now belongs to the host, where ``thickness=6`` means six Yee cells,
or 12 mm.

A shielded guide inside the subgrid can also use the :ref:`eigenmode port <dgtd-eigenmode-port>`.
Add the band, port and excitation to the subgrid. Point the port normal into
the device. Use ``EigenmodePort(..., matched=True)`` to generate the
feed extension and its absorber. Use ``matched=False`` to leave the
physical feed intact. To change guide settings, pass a dictionary on
the subgrid port, for example ``matched={"length_cells": 40}``. DGTD
subgrids reject separate ``VirtualWaveguide`` declarations. Their use
on a Yee grid is deprecated and will end in gprMax 5.0.

Native rational loads also belong to the subgrid. Add
``NetworkTerminal`` at the DG gap and select its admittance with
``network_id``. A model declared on the Yee host is available to its DGTD subgrid.
The source and receiver use the modal fields on the DG triangles. With
``element_order="auto"`` the aperture order is one on a P1 subgrid and two
on P2 through P4 subgrids. Set ``element_order="match"`` on the port to
follow the subgrid order. The same ``symmetry`` and ``mode_polarizations``
options apply as in a standalone DGTD domain. A port inherits the full
DG face geometry at every field order. The Yee host exchanges fields
with the subgrid at the box faces. Read the modal datasets under
``dgtd/eigenmode_ports/portN`` and the tracking diagnostics under
``dgtd/eigenmode_ports/portN/modal_basis``.

Read the feed response
^^^^^^^^^^^^^^^^^^^^^^

The coupled run writes one HDF5 file, ``dgtd_subgrid.h5``. The
``dgtd`` group identifies the host and field order and contains the
measurements made inside the subgrid. The example below reads the seven
requested reflection samples and checks the dimensions of the angular cut.

.. code-block:: python

   import h5py
   import numpy as np

   with h5py.File("dgtd_subgrid.h5") as out:
       subgrid = out["dgtd"]
       print(subgrid.attrs["yee_host"], subgrid.attrs["order"])
       port = subgrid["eigenmode_ports/port1"]
       frequency = port["frequency"][:]
       valid = port["power_wave_valid_S"][0, :].astype(bool)
       keep = valid & (frequency >= 3e9) & (frequency <= 6e9)
       s11 = port["S"][0, :][keep]
       print(np.column_stack((frequency[keep] / 1e9, 20 * np.log10(abs(s11)))))
       cut = subgrid["ntff/box/frequency/ff/far_field/cut"]
       print(cut["fields/Etheta"].shape)

Plot the radiation pattern as in :ref:`dgtd-read-monopole`, using the transform
under ``subgrid["ntff/box/frequency/ff"]``.

The geometry-only mesh shows the physical device. A solved model
with a matched eigenmode port also records the generated elements in
``dgtd/matched_guides/portN``. To drive several ports in turn, place the
port definitions and excitation on one subgrid and use ``EigenmodeStudy``
as in :doc:`DGTD`. Give each requested transform a distinct ID. Embedded
patterns can come from the DG monitor or from a host monitor between the
exterior layer and the PML. A closed host surface measuring radiation
from a DG source must enclose the entire subgrid, including when Gmsh
supplies the box bounds.

.. _dgtd-subgrid-horn:

Measure a horn inside the subgrid
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Preview the two meshes before running the 3D model. The horn flare
should fit inside the DGTD box and the outer Yee grid must have room
for the absorber.

.. code-block:: console

   python -m examples.dgtd_subgrid.horn.dgtd_horn --hybrid --geometry-only --output runs/horn/preview
   python -m examples.dgtd_subgrid.horn.plot_mesh runs/horn/preview.dgtd.vtkhdf

.. figure:: ../../examples/dgtd_subgrid/horn/figures/mesh.png
   :alt: Coupled horn mesh preview showing host, subgrid interface and horn walls

   In the horn preview, check that the aperture and walls are inside the
   DGTD box and that the exterior grid has room for its absorber.

The WR-90 horn example uses a matched port and records radiation on
the DG mesh. In a 3 ns run, the monitor averaged the two field traces
on 608 paired triangles at 1,559 Yee sample times. The group
``dgtd/ntff/surface/frequency/band`` records ``trace="centered"``.
Peak directivity was 11.77 dBi at 10 GHz on this mesh.

Add ``--yee-ntff`` for an exterior Yee Ramahi monitor or
``--yee-ntff equivalent-current`` for the Yee equivalent-current transform.

.. code-block:: console

   python -m examples.dgtd_subgrid.horn.dgtd_horn --hybrid --gpu 0 --output horn_hybrid
   python -m examples.dgtd_subgrid.horn.dgtd_horn --hybrid --metal --output horn_hybrid_metal
   python -m examples.dgtd_subgrid.horn.dgtd_horn --hybrid --copper --integrator lts-verlet --gpu 0 --output horn_copper

For finite wall conductivity, register a surface impedance on the
subgrid and map a physical surface to it. For example, pair
``GmshGeometry(..., boundaries={"metal": "copper"})`` with

.. code-block:: python

   subgrid.add(g.SurfaceImpedance(id="copper", preset="copper",
                                  fit_frequency_range=(1e9, 10e9), fit_order=3))

The resulting fitted wall history advances with the DG fields.
The horn's ``--copper`` option applies a four-pole fit over 8–12 GHz
to the flare, the guide and its virtual extension. The six box faces
retain their Yee coupling. In this lossy guide, read
``coefficient_valid_S`` for a complex amplitude comparison. Check
``power_wave_valid_S`` separately before using a squared magnitude
as a power fraction. At frequencies where the guide fails this check,
gain and efficiency are stored as ``NaN``. The radiation pattern and
directivity remain available. See :doc:`impedance_surfaces` for the
fitting controls.

.. _dgtd-subgrid-plane-wave:

Illuminating a DGTD subgrid with a plane wave
---------------------------------------------

Add the waveform and plane wave to the **Yee scene**. Enclose the
subgrid in the total-field region and keep the injection surfaces clear
of the box and its exterior layer. On a 162 mm host with 3 mm cells and a DG box
from 54 to 108 mm, for example, these commands place the injection faces
at 30 and 132 mm.

.. code-block:: python

   scene.add(g.Waveform(wave_type="ricker", amp=1, freq=3.5e9, id="pulse"))
   scene.add(g.DiscretePlaneWaveAxial(p1=(0.030,) * 3, p2=(0.132,) * 3,
                                      axis="x", psi=90, waveform_id="pulse"))

A Yee monitor outside the total-field/scattered-field box can sample the
scattered field directly. Normalize the radar cross section (RCS) with
the incident plane-wave spectrum.

You can also place a TF/SF source inside the DG region with
``subgrid.add(g.DiscretePlaneWaveAngles(...))``. Set the injection box
inside the coupling boundary. The DG elements inside this box then carry
the total field. Its scattered field propagates outward through the DG
elements and into the Yee host. A native NTFF surface between the TF/SF
box and the coupling boundary can record ``outputs=["rcs"]`` directly.
The angles, polarization, material and meshing requirements are the same
as for the :ref:`standalone source <dgtd-scattered-plane-wave>`.

Measure a PEC sphere from the Yee grid
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The sphere example places the monitor outside the DGTD box.
Run the coupled model and plot both principal planes using the same
Mie reference as the :ref:`standalone calculation <dgtd-sphere>`.

.. code-block:: console

   python -m examples.dgtd_subgrid.pec_sphere.run_dgtd --output runs/coupled_sphere
   python -m examples.dgtd.pec_sphere.plot_rcs runs/coupled_sphere/dgtd_subgrid_p2.h5

.. figure:: ../../examples/dgtd_subgrid/pec_sphere/figures/rcs.png
   :alt: Two cuts measured in the surrounding Cartesian mesh

   The subgrid calculation measures on the Yee grid. Its error includes
   propagation through the coupling surface and the host grid. On the
   1,379-element P2/Q2 mesh, the :download:`angular cuts <../../examples/dgtd_subgrid/pec_sphere/results/rcs.csv>`
   at 3.5 GHz gave relative :math:`L^2` errors against Mie theory of
   0.346% in the H plane and 0.610% in the E plane.

This example uses the default Yee check for nonzero incident power.
To apply the same −40 dB cutoff as a native DGTD monitor, set
``rcs_incident_floor_db=-40`` on the host ``KSIRFrequencyTransform``.
The Yee transform then writes ``ntff/box/frequency/band/rcs_valid``.

To check the error introduced by the exterior grid, see the
:ref:`high-accuracy sphere comparison <solver-sphere-comparison>`. It
halves the host spacing while keeping the subgrid mesh settings fixed.

Vary the order and matching profile
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The following studies require a source checkout. Keep the host and
measurement surface fixed when changing the subgrid.

The order study compares P1 through P4 against Mie theory. LTS-Verlet
keeps the shared electric edges on the fine clock. Each run starts from
the coarse preset and requests one automatic refinement pass. The
selected meshes can differ between runs. The driver records the pilot
decision, curved element count, time tiers, RCS errors and timing in
``manifest.json``. Use a new output directory for each comparison.

.. code-block:: console

   python -m testing.dgtd.pec_sphere.run_orders --modes subgrid --gpu 0 --output runs/subgrid_pec_sphere/orders
   python -m testing.dgtd.pec_sphere.run_orders --modes subgrid --linear-controls --output runs/subgrid_pec_sphere/cpu
   python -m testing.dgtd.pec_sphere.plot_orders --mode subgrid --runs runs/subgrid_pec_sphere/orders runs/subgrid_pec_sphere/cpu --output runs/subgrid_pec_sphere/figures

.. figure:: ../../testing/dgtd/subgrid_pec_sphere/figures/orders.png
   :alt: Error against Mie theory and the distribution of local steps for the DGTD subgrid

   In this separate order sweep the pilot selected 1,372 tetrahedra
   for P2/Q2. This case gave the lowest RMS error across the seven
   frequencies (0.879%). Each run allowed four levels, and the meshes
   used two.

.. figure:: ../../testing/dgtd/subgrid_pec_sphere/figures/geometry.png
   :alt: Error and production solve times for linear and automatic geometry

   With P2 fields, switching from Q1 to automatic geometry reduced the
   error from 5.216% to 0.879%. The refinement pilot chose different
   meshes for the two geometries. CPU and CUDA timings come from single
   runs on a shared machine.

For the :ref:`standalone order study <dgtd-sphere-orders>` in
``testing/dgtd/pec_sphere``, use ``--modes standalone subgrid`` to
exercise both domains with automatic local time stepping. Omit
``--gpu 0`` in either study to use OpenMP.

The separate PEC sphere matching benchmark compares all five settings and a
3:1 refined Yee subgrid against Mie theory. All six runs use a 2.5 mm
Yee host at full Courant, the same plane wave and the same observation
cuts. Run the sweep in a fresh directory. Omit ``--gpu 0`` to use the CPU.

.. code-block:: console

   python -m testing.dgtd.subgrid_pec_sphere.run_matching --gpu 0 --output runs/subgrid_pec_sphere/matching
   python -m testing.dgtd.subgrid_pec_sphere.plot --runs runs/subgrid_pec_sphere/matching --output runs/subgrid_pec_sphere/matching

.. figure:: ../../testing/dgtd/subgrid_pec_sphere/figures/comparison.png
   :alt: Angular and band RMS errors for each matching setting, with H-plane RCS and its difference from Mie theory.

   LTS-Verlet comparison for a 16 mm radius PEC sphere.
   Each frequency uses 61
   angles in each of two planes. The relative error uses linear RCS.
   The lower panels show the H-plane cut and its error in dB.

All five pilots selected the same P2/Q2 mesh. Of its 1,372 tetrahedra,
489 were curved. LTS-Verlet advanced 404 electric elements at the fine
step and 968 at twice that step. The RMS of the seven angular
errors from 2 to 5 GHz fell from 2.162% with ``"none"`` to 1.170% with
``"compact"``, 0.879% with ``"broadband"`` and 0.843% with
``"broadband-phase"``. The separate ``"auto"`` run selected
``"broadband"`` and reproduced its RCS at every sampled angle and
frequency. The 3:1 refined Yee subgrid gave 9.121% RMS error.

For a dielectric Mie comparison, run the DGTD driver with
``--dielectric 4 --conductivity 0.1`` for a conductive sphere, or
``--dielectric 2 --debye 2 40`` for a sphere with a Debye increment of
2 and relaxation time of 40 ps. The plotter reads the constitutive law
from the HDF5 file. Use a separate directory for each material.

.. code-block:: console

   python -m examples.dgtd_subgrid.pec_sphere.run_dgtd --gpu 0 --dielectric 2 --debye 2 40 --output runs/subgrid_pec_sphere/debye
   python -m testing.dgtd.subgrid_pec_sphere.plot --runs runs/subgrid_pec_sphere/debye --output runs/subgrid_pec_sphere/debye

In the archived dielectric tests with P2 fields on 2,916 straight-sided
tetrahedra, the band RMS errors with uniform
Verlet were 5.444% for the conductive case and 5.932% for the Debye
case. With two-level LTS-Verlet on the same meshes, they were 6.595% and
7.365%, respectively. The relative differences in complex far fields
between the two time integrators were 0.557% and 0.754%.

.. _dgtd-subgrid-ringdown:

Field energy after the source switches off
------------------------------------------

Use a source checkout for the stability studies in this section.
Run the commands from the directory containing ``testing/``.

A short pulse excites a 60 mm closed PEC cavity. After the source
switches off, the fields repeatedly cross the subgrid boundary.
A sphere of radius 6 mm inside a 24 mm DGTD box exercises the curved
operators and broadband interface. The default refinement pilot retained
the coarse mesh of 1,674 P2/Q2 tetrahedra. Of these, 367 were
curved. LTS-Verlet used 40 fine steps per full-Courant Yee step.

.. code-block:: console

   python -m testing.dgtd.subgrid_stability.run_orders --gpu 0 --orders 2 --steps 50000 --interval 100 --output runs/cavity_sphere
   python -m testing.dgtd.subgrid_stability.plot_orders --runs runs/cavity_sphere --output runs/cavity_sphere

.. figure:: ../../testing/dgtd/subgrid_stability/figures/sphere_energy.png
   :alt: Field energy and discrete invariant in the cavity with a curved sphere

   The field energy oscillates after the pulse. The peak sampled
   relative deviation of the corrected invariant from the 2–6 ns median
   was :math:`8.99\times 10^{-15}` over 50,000 host steps.
   Each panel uses its own median and vertical scale.

Vacuum cavity with different interface settings
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The archived cavity study compares all five interface settings at full
Courant on the same mesh of 384 P2 tetrahedra. The vacuum box spans
eight host cells along each axis, so the phase correction acts at
full strength. Each run checks the field energy and the time-discrete
invariant. The invariant includes the step-size correction.

.. code-block:: console

   python -m testing.dgtd.subgrid_stability.run_matching --gpu 0 --output runs/subgrid_stability/matching
   python -m testing.dgtd.subgrid_stability.plot --matching --runs runs/subgrid_stability/matching --output runs/subgrid_stability/matching

.. figure:: ../../testing/dgtd/subgrid_stability/figures/stability_matching.png
   :alt: Changes in field energy and the discrete invariant in a full-Courant vacuum cavity for each matching profile.

   Each profile ran for 50,000 host steps (288.875 ns) in double
   precision on CUDA. Both rows show changes relative to the
   corresponding 2–6 ns median. The separate ``"auto"`` run
   selected ``"broadband"`` and reproduced its energy record.

From 2 ns onward, the largest sampled relative deviation of the invariant
was :math:`5.77\times 10^{-15}` across all five runs. For
``"broadband-phase"``, the monitor includes the projected electric
and magnetic energies and the deviation reached
:math:`3.00\times 10^{-15}`. These measurements apply to the closed
lossless cavity over the recorded interval.

Longer runs with Whitney coupling
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The archived long runs use the original two-cell box with
``--interface-matching none``. At
this width the phase correction would vanish. The first run uses
vacuum, the second places a 3 mm lossless cube of relative permittivity
4 inside the DG box, and the third uses a uniform Yee grid in vacuum.

.. code-block:: console

   python testing/dgtd/subgrid_stability/run_dgtd.py --gpu 0 --lts-levels 2
   python testing/dgtd/subgrid_stability/run_dgtd.py --gpu 0 --lts-levels 2 --loaded
   python testing/dgtd/subgrid_stability/run_fdtd.py --gpu 0
   python testing/dgtd/subgrid_stability/plot.py --runs runs/subgrid_stability --output runs/subgrid_stability

.. figure:: ../../testing/dgtd/subgrid_stability/figures/stability_lts.png
   :alt: Ringdown energy histories for the vacuum and dielectric-loaded cavities.

   The vacuum traces overlap near 0.278 nJ. Circles mark the Yee
   reference. The dielectric case uses a different pulse and stores
   about 0.114 nJ. All runs span 500,000 host steps (1.444 µs) in
   double precision on CUDA.

The field energy counts the DG volume once and clips the Yee dual
volumes at the subgrid boundary. The maximum sampled relative
deviation of the invariant from the
2–6 ns median was :math:`1.33\times 10^{-15}` in vacuum and
:math:`2.66\times 10^{-15}` with the dielectric.
In the Yee-only control it was :math:`8.88\times 10^{-16}`. This check
applies to closed, lossless, nondispersive models with centered fluxes.

The two-level LTS-Verlet run used the longer step on 24 of 168
tetrahedra in the dielectric case. On these two-cell meshes,
``--host-courant 1`` activates the exchange filter. The loaded case
then reached 2.889 µs with maximum deviations of
:math:`1.67\times 10^{-15}` for Verlet and
:math:`2.55\times 10^{-14}` for LTS-Verlet. Use a fresh output directory
for each comparison and pass the same ``--integrator`` to both DGTD
runs and the plotting script.

To exercise all four levels, add ``--graded`` to the vacuum DGTD
run. In a full-Courant P2 test, 6, 9, 354 and 33 tetrahedra used
:math:`h,2h,4h,8h` respectively. Each Yee half step contained 112
fine steps. Over 50,000 Yee steps (288.875 ns), the maximum relative
deviation of the invariant was :math:`6.44\times 10^{-15}`.
The median field energy over the final 4 ns was 0.0333% above
the 2–6 ns median.

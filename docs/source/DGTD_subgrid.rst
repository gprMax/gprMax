***************************
DGTD subgrids on a Yee host
***************************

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

For the first run, check the :ref:`box placement <dgtd-subgrid-box>`,
:ref:`interface material <dgtd-subgrid-media>` and
:ref:`matching profile <dgtd-interface-matching>`. Then compare the
:ref:`echo errors and run times <dgtd-targets-comparison>` for the same
two targets on three grids.

Worked examples include a :ref:`buried pipe survey <dgtd-subgrid-pipe>`
and a :ref:`sphere illuminated by a plane wave <dgtd-sphere-coupled>`.

See the :ref:`SubGridDGTD arguments <dgtd-args-subgrid>` in
:ref:`dgtd-api-reference` for subgrid settings and
:ref:`dgtd-subgrid-theory` for the field exchange and energy balance.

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

**Grid ownership.** The host owns the source, receiver,
air–soil interface and 40 mm outer PML. Fill the subgrid with the same
soil before adding the targets. This leaves continuous soil across
all four coupling faces. The automatic matching policy selected
``broadband`` here. It had four clear exterior Yee rows even at the
bottom of the subgrid, the side closest to the PML.

**Mesh refinement.** The :ref:`coarse preset <dgtd-mesh-presets>`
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

For the code that reads the mesh and trace, see :ref:`dgtd-target-plots`.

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

The mesh can curve around a target. Keep the triangles at a 3D
coupling face affine. See :ref:`dgtd-geometry-order` for the generated
and imported mesh rules. A :ref:`refinement pilot <dgtd-subgrid-pilot>`
uses a separate copy of the host and preserves its spacing and time step.

.. _dgtd-grid-ownership:

Choosing the grid for each command
----------------------------------

Add each command to the grid that contains it. Use global coordinates
in metres on both grids. A source on the Yee scene stays on the host.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Quantity
     - Placement in a coupled model
   * - :ref:`Impressed dipole <dgtd-source-placement>`
     - Select the host or the subgrid. Keep the full scan on that grid.
   * - :ref:`Eigenmode excitation <dgtd-multiport>`
     - The port, band and excitation belong together. For an eigenmode study, keep all ports on one grid.
   * - :ref:`Lumped excitation <dgtd-subgrid-terminal>`
     - Enclose the complete feed and its current distribution in the region.
   * - :ref:`Plane-wave excitation <dgtd-subgrid-plane-wave>`
     - Enclose the subgrid with the host injection box or fit the box inside the subgrid.
   * - :ref:`Probes and snapshots <dgtd-subgrid-output>`
     - Place probes on either grid. The host supplies the output clock.
   * - :doc:`DGTD_frequency_monitors`
     - Attach the monitor to the 3D region containing the sampling box.
   * - :ref:`Near-field to far-field transform <dgtd-ntff-subgrid>`
     - On the host, enclose the subgrid. On the subgrid, keep both sides of the integration surface clear of the coupling boundary.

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
are easy to identify.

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

A :ref:`shared pilot <dgtd-subgrid-pilot>` can refine several regions
in one run. A source on one subgrid can illuminate the others.

For a triangular insert see :ref:`dgtd-2d-coupling`. Check the
:ref:`interface materials <dgtd-subgrid-media>`, select the
:ref:`time integrator <dgtd-subgrid-integrator>` and locate the
:ref:`receivers on each grid <dgtd-subgrid-output>`.

.. _dgtd-interface-matching:

Reducing reflection at the interface
====================================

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

The calibration targets 6–10 Yee cells per wavelength. For comparison,
``"none"`` uses the geometric Whitney coupling and needs one clear row.
``"compact"`` adjusts the diagonal masses. ``"broadband"`` also
corrects the tangential field and the magnetic return, using separate
weights for face interiors, edges and corners. Errors can still grow
near an angular minimum.

Select ``"broadband-phase"`` explicitly to reduce phase advance for
near-axial waves through a finite box. For oblique incidence or
backscatter, compare with ``"broadband"`` on the same mesh. The added
phase correction can increase the error. See
:ref:`dgtd-interface-matching-theory` for the formulation.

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

.. rubric:: Advanced settings for conductive hosts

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

Inspect the :ref:`coupling diagnostics <dgtd-coupling-output>` to
check which profile the solver selected. The :ref:`empty subgrid
study <dgtd-empty-profile>` compares reflection and transmission
phase at two angles of incidence.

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
raised the upstream residual to 3.261%. At 45°,
``"compact"`` gave the lowest upstream residual (0.730%) and
``"broadband"`` gave the smallest phase error (0.079°).

.. code-block:: console

   python -m testing.dgtd.subgrid_interface_matching.compare --gpu 0 --output runs/subgrid_interface_matching/comparison
   python -m testing.dgtd.subgrid_interface_matching.plot --runs runs/subgrid_interface_matching/comparison --output runs/subgrid_interface_matching/comparison

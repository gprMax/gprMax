**********************************
Mesh, run and monitor a DGTD model
**********************************

These settings apply to the models in :doc:`dgtd_antenna` and
:doc:`dgtd_scattering`. Inspect the mesh before a long solve and
check the effect of refinement on the quantity you plan to report.

.. contents:: On this page
   :local:
   :depth: 1

.. _dgtd-first-mesh:

Mesh generation
===============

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
------------------------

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
---------------------------------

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
---------------------

Preview the first example from the repository root. The command writes
the physical mesh for Gmsh and ParaView without advancing any fields.

.. code-block:: console

   python -c "import gprMax as g; from examples.dgtd.coaxial_monopole.monopole import make_scene; g.run(scenes=[make_scene()], geometry_only=True, outputfile='monopole_preview')"

Open ``monopole_preview.dgtd.vtkhdf`` in ParaView and click **Apply**.
Choose **Surface With Edges** and use **Slice** through the feed axis.
Alternatively, open ``monopole_preview.dgtd.msh`` in Gmsh.
Look for a continuous ring of vacuum elements around the pin at
the port and an opening into the air above the disk, as in the monopole
mesh figure. A closed opening or a missing ring indicates a geometry or
material assignment to fix before solving.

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

Mesh sizing presets
-------------------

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

For a refinement study, replace the mesh declaration in the first example
with the one below. It limits the target near material jumps and walls
to 1 mm while allowing the bulk target to follow the local wavelength.

.. code-block:: python

   region.add(g.DGTDMesh(preset="fine", max_frequency=7e9, boundary_size=0.001))

Solve
=====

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
checkpoints for each port wave and for the tangential currents on each NTFF
surface. It also integrates electric and magnetic field energy over the
tetrahedra and compares it to the highest energy observed at a checkpoint.
Both ratios must meet their tolerances for the specified number of consecutive
intervals after the drive has decayed. A requested snapshot delays stopping
until its output time. The default check interval is one period of the lowest
positive monitored frequency. A receiver or lumped-terminal model can specify
its frequencies directly, for example ``frequencies=(3e9, 4.5e9, 6e9)``.

In the HDF5 file, ``Iterations`` gives the number of samples actually recorded.
``dgtd/convergence`` records the stop reason, requested and completed sample
counts, checkpoint times, field energy in joules and both convergence ratios.
Port spectra and receiver histories use the completed record. A tapered NTFF
window keeps the weights defined by the requested maximum duration. For
bounded transients, a rectangular window makes the convergence comparison
particularly easy to interpret.

The following call runs the first example on CUDA with its default P2
solver. Use the CUDA installation described in :doc:`accelerators`.
On CPU, omit ``gpu=[0]``. To try
P3 on the same quadratic geometry, set ``geometry_order=2`` in the
existing ``DGTDMesh`` declaration and add
``domain.add(g.DGTDSolver(field_order=3))`` inside ``make_scene`` before
returning the scene.

.. code-block:: python

   from examples.dgtd.coaxial_monopole.monopole import make_scene

   g.run(scenes=[make_scene()], outputfile="monopole_cuda", gpu=[0])

.. include:: dgtd_hp.inc

.. _dgtd-mesh-refinement:

Automatic mesh refinement
=========================

The :ref:`monopole example <dgtd-monopole-refinement>` adds
``DGTDMeshRefinement`` directly to the scene. You can also set
``mesh_refinement`` on ``DGTDSolver`` for a standalone domain or a
coupled patch. Choose one location for the policy. Keep your chosen
mesh preset and explicit size controls on the region. For example, the
inset antenna uses

.. code-block:: python

   region.add(g.DGTDMesh(preset="fine", max_frequency=10e9))
   region.add(g.DGTDSolver(mesh_refinement=True))

During ``g.run``, the solver builds the requested mesh and runs a short
P1 pilot on the ``extremely_coarse`` preset. It samples up to 33 field
states, ranks the physical tetrahedra and uses the strongest 1% to
set local sizes. The pilot keeps the production geometry order, CAD and
meshing frequency, even when the production fields have higher degree.
On a curved cell, the score uses physical volume weights for the mapped
derivatives. Marks for a curved PEC edge or surface use the geometry
nodes to follow the wall.
Auxiliary guides and the main DG absorbing layers are excluded from ranking.
A standalone pilot uses RK4. A DGTD subgrid uses LTS-Verlet on a separate
copy of its Yee host, with the same host excitation and time step.

Gmsh regenerates the original CAD with local targets in addition to the
requested production sizes. The solver checks the resulting element count,
stable step and estimated work against the original mesh. It keeps the
last accepted mesh if the pilot has no localized signal, the proposed
mesh is unchanged or a budget is exceeded. The final simulation starts
from zero with the requested field order, time integrator, loads and
monitors. With fixed geometry, subsequent shots reuse that mesh.

.. figure:: ../../examples/dgtd/mesh_refinement/figures/pilot.png
   :alt: Inset-fed patch, pilot marks and selected open PEC edges

   The pilot found both inner ends of the feed slots. The dashed boxes
   count hits after the solve.

.. figure:: ../../examples/dgtd/mesh_refinement/figures/mesh.png
   :alt: Original and automatically refined meshes around the two slots

   In this archived example the local element count more than tripled.
   The entire mesh grew by 5.7% and the smallest step decreased from
   0.0314 to 0.0186 ps.

To rerun the comparison on CUDA from the repository root, use

.. code-block:: console

   python examples/dgtd/mesh_refinement/run_dgtd.py --gpu 0
   python examples/dgtd/mesh_refinement/plot.py --runs runs/mesh_refinement

The local scores identify field variation. Check convergence of the
quantity you need, such as a complex port response or a radiation pattern.
A short pilot can miss a delayed pulse or an unresolved feature. Increase
the pilot duration or resolution when needed. Use a named terminal gap
and a PML thickness in metres to hold these physical dimensions fixed.
Use a time window in seconds for equal-duration comparisons.

.. code-block:: python

   refinement = g.DGTDMeshRefinement(
       pilot_preset="coarse", pilot_duration=1e-9, max_passes=2,
       fraction=0.015, target_size=0.7e-3, max_work_ratio=2.0,
   )
   region.add(g.DGTDSolver(mesh_refinement=refinement))

Use this solver declaration in place of the first one. Local refinement
requires native solids or a ``.geo`` file with a physics sizing preset.
A fixed ``.msh`` file and CAD-only sizing cannot be refined. Geometry-only
previews show the requested mesh before the pilot.

In HDF5, ``/dgtd/mesh_refinement`` records the original mesh hash,
tetrahedron count, smallest integration step, work limit and total
refinement time. Each ``pass_1``, ``pass_2``, … subgroup gives the
acceptance decision and reason. A completed pilot records its elapsed
wall time in ``pilot_seconds`` and stores the marked
cell centres in ``marked_centers`` and their RMS ``scores``. The
``targets`` dataset lists the added points as (x, y, z, size), all in
global metres. The mesh arrays directly under ``/dgtd`` belong to the
production solve.

Field probes and snapshots
==========================

See :doc:`dgtd_dipoles` for a moving electric or magnetic dipole and
receiver arrays in a fixed mesh.

To examine the field at a feed, place an ``Rx`` at its physical coordinates in
metres. DGTD evaluates the element polynomial at that point. On a shared
face, edge or vertex the probe uses the lowest-numbered tetrahedron by
default. For equal weighting in a homogeneous interior, set
``DGTDSolver(receiver_trace="average")`` as described in :doc:`dgtd_dipoles`.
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
Receiver histories appear under ``rxs/rx1``, ``rxs/rx2`` and subsequent
groups in declaration order. Electric and magnetic fields have the same
sample times. A snapshot samples the centres of the complete output cells
that fit between its bounds at the requested spacing. Values inside metal cutouts or outside the physical
mesh are NaN. Open the VTKHDF file from the run's ``_snaps`` directory in
ParaView, or select ``fileext=".h5"`` to read component arrays with h5py.

Multiport and array studies
===========================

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

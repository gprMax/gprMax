********************
Using a DGTD subgrid
********************

Use a ``SubGridDGTD`` to fit a tetrahedral mesh around a localized object
while keeping the rest of the scene on the Cartesian Yee grid. The
tetrahedra exchange tangential fields with the Yee grid at the six faces
of a rectangular box. The electric edges on the box and their adjacent
Yee magnetic samples share the finest DG time step. By default,
tetrahedra with a less restrictive stability limit can use longer steps.

The Yee scene supplies the exterior absorbing boundary. A source can
illuminate the object from the main grid or excite it at a feed in the
DG mesh. Use the :ref:`DGTD argument tables <dgtd-api-reference>` for
the constructors and :doc:`DGTD_subgrid_theory` for the field exchange
and energy balance.

See :doc:`DGTD_2D` for coupling a triangular region to a TM or TE Yee grid.

A first example with a dielectric sphere illuminated by a dipole
================================================================

The example uses the full Yee Courant step and :ref:`automatic interface
matching <dgtd-interface-matching>`. It places a sphere of radius 3 mm and relative permittivity 3
inside a 12 mm DG box. A z-directed dipole on the main grid radiates
towards the sphere. One receiver samples the DG field at the sphere
centre. A second receiver measures the transmitted field on the Yee
grid. The host cell size is 3 mm. Both the source and the exterior
receiver are five cells from the nearest box face, outside the four
rows used by the automatically selected ``"broadband"`` profile.

From the repository root, install gprMax with ``python -m pip install -e .``.
The :ref:`standard installation <installation-pypi>` includes Gmsh on
supported platforms. For NVIDIA CUDA use ``python -m pip install -e ".[cuda]"``
with the gprMax CUDA toolchain. On an Apple Silicon Mac, install the Metal
extra with ``python -m pip install -e ".[metal]"``.

The following LTS-Verlet examples run a lossless sphere with automatic matching,
geometric masses and phase correction, then a sphere with electric
conductivity of 0.005 S/m. The default backend is Cython/OpenMP.
Append ``--gpu 0`` for CUDA or ``--metal`` for Apple Metal.

On CPU and CUDA the DGTD fields use double precision. The Yee fields
follow ``cpu_precision`` or ``gpu_precision`` in ``g.run`` and default to
single precision. The sphere example selects double precision on both
grids for CPU and CUDA comparisons. Metal uses single precision on both
grids.

At ``log_level=20`` the terminal shows the selected matching profile and
the number of exterior Yee rows it uses. Compare the element and shared
edge step limits with the host step to see why a patch needs substeps.
The solver fits a whole number of substeps into each Yee half step.
Both grids share the host progress bar.

.. code-block:: console

   python -m examples.features.subgrids.dgtd_sphere --integrator lts-verlet --output sphere
   python -m examples.features.subgrids.dgtd_sphere --integrator lts-verlet --interface-matching none --output sphere_unmatched
   python -m examples.features.subgrids.dgtd_sphere --integrator lts-verlet --interface-matching broadband-phase --output sphere_phase
   python -m examples.features.subgrids.dgtd_sphere --integrator lts-verlet --conductivity 0.005 --output sphere_lossy

The example imports the air box and sphere from
``examples/features/subgrids/dgtd_sphere.geo``. The Python version below
defines the same physical geometry using a native ``Sphere``. All
coordinates are global metres.

.. code-block:: python

   import gprMax as g

   scene = g.Scene()
   scene.add(g.Domain(p1=(0.090,) * 3))
   scene.add(g.Discretisation(p1=(0.003,) * 3))
   scene.add(g.TimeWindow(iterations=200))
   scene.add(g.PMLThickness(thickness=5))
   scene.add(g.OMPThreads(n=4))
   scene.add(g.Waveform(id="pulse", wave_type="ricker", amp=1, freq=6e9))
   scene.add(g.HertzianDipole(p1=(0.021, 0.042, 0.042),
                               polarisation="z", waveform_id="pulse"))
   scene.add(g.Rx(p1=(0.063, 0.042, 0.042), id="transmitted"))

   region = g.SubGridDGTD(p1=(0.036,) * 3, p2=(0.048,) * 3)
   region.add(g.Material(id="dielectric", er=3, mr=1, se=0, sm=0))
   region.add(g.Sphere(p1=(0.042,) * 3, r=0.003, material_id="dielectric"))
   region.add(g.DGTDMesh(preset="normal", max_frequency=18e9))
   region.add(g.DGTDSolver(field_order=2))
   region.add(g.Rx(p1=(0.042,) * 3, id="inside"))
   scene.add(region)
   g.run(scenes=[scene], outputfile="sphere_native", cpu_precision="double")

.. _dgtd-subgrid-metal:

Running on Apple Silicon
------------------------

From the repository root, run the sphere example on the Apple GPU.

.. code-block:: console

   python -m examples.features.subgrids.dgtd_sphere --metal --output sphere_metal

For the Python example above, replace the final call with
``g.run(scenes=[scene], outputfile="sphere_metal", metal=True)``.
Leave ``DGTDSolver(backend="auto")`` at its default or specify
``backend="metal"``. Omit ``subgrid=True``, which enables HSG subgrids.
The ``/dgtd`` group in ``sphere_metal.h5`` records ``backend="Metal"``
and ``field_precision="single"``.

The GPU advances both grids in single precision and transfers fields
across the interface. Place the source on the grid that contains it.
The sphere uses a Yee source. The :ref:`horn example <dgtd-subgrid-horn>`
drives an eigenmode port inside the DG region. Metal supports straight
and curved tetrahedra, impedance walls, conductive and dispersive bulk
materials, and all interface matching profiles with Verlet or LTS-Verlet.
For a standalone tetrahedral model, see :ref:`dgtd-domain-metal`.

Reading the result
------------------

The command-line example writes ``sphere.h5``. Its ``/dgtd`` group
contains the mesh, integration settings and measurements owned by the
subgrid. Read the two z components at the host sampling interval.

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
       inside = dg["rxs/rx1/Ez"][:]
       transmitted = out["rxs/rx1/Ez"][:]
       time_ns = np.arange(len(inside)) * out.attrs["dt"] * 1e9
       print(time_ns.shape, inside.shape, transmitted.shape)

The ``coupling`` and ``time_integrator`` attributes read
``"dgtd_subgrid"`` and ``"lts-verlet"``. The attribute ``dt`` on the
file gives the Yee step. On ``/dgtd`` both ``dt`` and ``integration_dt``
give the fine DG step. The other interface attributes record
``interior_flux="centered"``, ``interface_flux="alternating"``,
``interface_time="symmetric"`` and ``yee_trace="transverse-whitney"`` for
the default example. The ``/dgtd`` attributes ``yee_electric_loss_rate`` and
``yee_magnetic_loss_rate`` give the interface damping rates in inverse seconds.
``yee_electric_poles`` counts the electric polarization poles per shared
edge. The material parameters appear in ``constitutive_axes_xyz``.

Add a ``HertzianDipole`` or ``MagneticDipole`` to the subgrid to drive
the DG fields at a point. See :doc:`dgtd_dipoles` for the source units
and a scan using ``SrcSteps``.

Add ``Rx``, ``RxArray`` or ``Snapshot`` to the subgrid to sample its
element polynomials. Place probes on either side of a discontinuity to
resolve both traces. A point exactly on an interface uses the first
containing tetrahedron. A DG-owned ``NTFFSurface`` can collect fields
for a frequency-domain near-to-far-field transform. Place the entire
surface in homogeneous lossless material.

Placing and meshing the box
===========================

#. Add each DGTD subgrid to the main Yee scene with a distinct ID. Align every box
   face with a host grid plane. In the sphere example the faces at
   36 and 48 mm lie on host planes 12 and 16.
#. Use either a homogeneous isotropic background or
   :ref:`layers separated by parallel grid planes <dgtd-layers>`
   at the interface. Electric and magnetic conductivities must be finite
   and nonnegative. For a dispersive background use the same material
   law on all DG elements touching a coupling face. Inside the box
   the DG mesh supplies the material.
   A Yee solid inside the box cannot define a DG scatterer.
   Keep Yee sources, modal apertures, conductor surfaces and PMLs clear
   of the box and its exterior layer. The example has five PML cells on each face
   of the 90 mm host, leaving at least seven clear cells on each side.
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

For the sphere above, ``DGTDMesh(geometry_order="auto")`` gives
quadratic geometry with P2 fields. On generated meshes P1 uses linear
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

.. code-block:: python

   region.add(g.DGTDSolver(mesh_refinement=True))

For :ref:`dgtd-hp`, also set ``hp_refinement=True`` on the solver. One
P2 pilot then guides the mesh and the local polynomial degrees. The
Yee interface stays at the maximum field order. For more than one DGTD
region, supply explicit order maps or a geometry-only policy with
``pilot=False`` and leave mesh refinement disabled.

To inspect the matched mesh before solving, run the following command.

.. code-block:: console

   python -m examples.features.subgrids.dgtd_sphere --match-yee --geometry-only --output sphere

Open ``sphere.dgtd.vtkhdf`` in ParaView, click **Apply** and choose
**Surface With Edges**. Use **Threshold** on ``CellDimension`` with both
limits set to 3 to isolate the tetrahedra, then use **Clip** to see the
interior. The subgrid uses global metres and aligns with a separate
``GeometryView`` of the Yee host.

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

Open ``sphere.dgtd.msh`` in Gmsh. It retains the original CAD units. Reimport it with the same
``length_scale`` and ``origin`` as the CAD model, omitting ``DGTDMesh``.
In this example one CAD unit is a millimetre. An imported geometry can
supply the bounds when ``p1`` and ``p2`` are both omitted.

.. figure:: ../../images_shared/dgtd_physics_sphere_section.png
   :alt: Two tetrahedral meshes of a dielectric sphere embedded in a Cartesian Yee grid.

   The sphere facets can be refined independently of the rectangular
   coupling mesh. The illustration uses a 1 mm Yee lattice.

Conductivity, anisotropy and electric dispersion
=================================================

The DG volume accepts finite nonnegative ``se`` in S/m and ``sm`` in
Ω/m. To give a material a frequency-dependent permittivity, define
its high-frequency ``er`` and attach one or more Debye, Lorentz or
Drude poles. Assign one material ID for an isotropic medium or three
IDs in global x, y, z order for diagonal anisotropy.

For example, replace the ``Material`` and ``Sphere`` declarations above
with these lines to make the axial response of the sphere dispersive.
The z-directed source excites both Debye poles.

.. code-block:: python

   region.add(g.Material(id="transverse", er=3, mr=1, se=0, sm=0))
   region.add(g.Material(id="axial", er=2.2, mr=1, se=0.005, sm=0))
   region.add(g.AddDebyeDispersion(poles=2, er_delta=[0.8, 0.4],
                                   tau=[40e-12, 100e-12], material_ids=["axial"]))
   region.add(g.Sphere(p1=(0.042,) * 3, r=0.003,
                       material_ids=["transverse", "transverse", "axial"]))

For the CAD version pass
``materials={"dielectric": ("transverse", "transverse", "axial")}``
to ``GmshGeometry``. The :ref:`material argument tables <dgtd-api-reference>`
list the pole parameters. A DG material can extend to a coupling face.

For a homogeneous conductive medium, assign the same material to both
grids. In the native sphere example, set the Ricker frequency to
``freq=3e9`` to resolve the shorter wavelength at the same Yee spacing.
Replace the region's material and sphere declarations with the following
lines to test an empty box in a conductive dielectric.

.. code-block:: python

   scene.add(g.Material(id="soil", er=4, mr=1, se=0.05, sm=0))
   scene.add(g.Box(p1=(0.0,) * 3, p2=(0.090,) * 3, material_id="soil"))
   region.add(g.Box(p1=(0.036,) * 3, p2=(0.048,) * 3, material_id="soil"))

The subgrid can use a material ID from the main scene. In this example
``"auto"`` can select a conductive profile. Set ``interface_matching="none"``
to keep geometric Whitney coupling with the same physical loss.

To make the same soil dispersive, add the following declaration after
the main scene's ``Material`` declaration. The two boxes can still refer
to ``"soil"`` by name. Here ``er=4`` is the high-frequency relative
permittivity and the static relative permittivity from the poles is 6.

.. code-block:: python

   scene.add(g.AddDebyeDispersion(poles=2, er_delta=[1.2, 0.8],
                                  tau=[30e-12, 200e-12], material_ids=["soil"]))

To bury a target in this soil, put the original ``region.add(g.Material(...))``
and ``region.add(g.Sphere(...))`` declarations after the subgrid's soil box.
The 3 mm radius sphere leaves 3 mm of soil between the target and each
coupling face. The centre receiver now samples the target.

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

Several regions on one grid
----------------------------

Run ``python -m examples.features.subgrids.dgtd_patches`` to place two
separate inserts on a common Yee grid. Each insert has its own operators,
local time steps and receivers. The host advances once per time step.
Allow a clear gap larger than the sum of the two selected exterior widths,
including the matching rows. Use ``interface_matching="none"`` for a
one-cell exterior on each side when wider matching profiles would overlap.
Pilot mesh refinement and EigenmodeStudy require a single insert.

With several inserts the HDF5 groups are ``/dgtd/<id>``, for example
``/dgtd/near/rxs/rx1/Ez``. Pass that grid path to the trace reader.
Geometry previews have names such as ``run.dgtd.near.vtkhdf``. A single
insert retains the original ``/dgtd`` group and filenames.

.. _dgtd-subgrid-integrator:

Time steps and field order
==========================

The native sphere example uses the default full host Courant step.
The DG solver has its own stability estimate, scaled by ``DGTDSolver(courant=...)`` (default
0.75). It takes an integer number of fine substeps in each Yee half
step. Smaller tetrahedra, a higher polynomial order, port backing or
faster material response can increase that count. On curved tetrahedra
the empirical :ref:`wave step estimate <dgtd-curved-cfl>` also accounts
for increases in the trace and gradient bounds. Choose P1 through P4
with ``field_order``. The default is P2.

The solver also checks how fast the shared electric edges can
oscillate. For example, a high-permittivity dielectric can slow waves
inside the box while the surrounding Yee cells remain in vacuum. In
that case the edge limit can require extra substeps. The ``/dgtd``
attributes ``edge_dt_limit`` and ``element_dt_limit`` give the interface
and minimum tetrahedral limits in seconds. The actual
substep ``dt`` can be shorter to satisfy the other limits and divide
the Yee half step evenly.

``DGTDSolver(time_integrator="auto")`` selects local time stepping with
Störmer–Verlet (``"lts-verlet"``) for every DGTD subgrid. For a uniform
DG step, select ``"verlet"``. Both methods support all interface matching
profiles and the same materials, sources, ports, walls and monitors. Both use the
Whitney trace and alternating flux on all six box faces. The
interior DG flux is centered, with local jump damping inside a modal
port's backing PML. The main grid controls the run duration through
``TimeWindow``.

The following declaration makes the subgrid defaults explicit.

.. code-block:: python

   region.add(g.DGTDSolver(field_order=2, time_integrator="lts-verlet", lts_levels=4))

The default four levels allow DG electric fields and their polarization
states to advance at :math:`h,2h,4h,8h`. Here :math:`h` is the fine DG
step. The longest local step must fit inside a **Yee half step**.
Choose ``lts_levels`` from 1 to 4. Changing it leaves the host step
and output times unchanged. One level gives uniform Verlet.

The shared electric edges and adjacent exterior magnetic samples use
the fine clock. Magnetic updates include contributions from all electric
groups that touch a face. Each terminal, including a hard source or a
rational load, keeps its whole gap on the fine step. Both sides of a
local plane-wave sheet also use the fine step. A modal port keeps its
backing and reference plane on this step. The solver includes the face
neighbors of magnetic loss, impedance walls and port backings in the
fine group so each magnetic history advances exactly once per update.

Check ``/dgtd/element_time_stride`` for each tetrahedron's electric
step multiplier. The ``lts_levels`` attribute gives the configured
limit and ``slow_tetrahedra`` counts entries greater than one. Some
levels may be empty. The solver rounds the fine step count per Yee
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
   :header-rows: 1
   :widths: 24 11 15 15 17 18

   * - ``interface_matching``
     - Exterior Yee rows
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
  and two slopes of each tangential field across a face patch. This
  couples samples within a patch in one host step. For oblique incidence
  or backscatter, compare with ``"broadband"`` on the same mesh. The
  phase correction can increase the error and is never automatic.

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
uses homogeneous inserts. Accuracy with other meshes, targets and sources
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
Each line in ``E_lines`` has a zero-based patch index in ``E_groups``
and three coefficients in ``E_projection``. The patch blocks are in
``E_additions``. The H arrays follow the same convention. The difference
weights are in ``phase_weights`` and the slope factors in ``aperture_slopes``.
See :ref:`dgtd-interface-matching-theory` for their definitions.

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

   The vacuum insert spans 8 by 10 by 10 Yee cells and contains 4,800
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

Driving the dispersive sphere from a terminal
=============================================

To drive the anisotropic Debye sphere from its centre, remove the
``Waveform`` and ``HertzianDipole`` on the main scene. Add this voltage
source after the sphere declaration and keep both receivers.

.. code-block:: python

   region.add(g.Waveform(id="pulse", wave_type="ricker", amp=1, freq=6e9))
   region.add(g.VoltageSource(p1=(0.042,) * 3, polarisation="z",
                              resistance=500, waveform_id="pulse", id="feed"))

See :ref:`dgtd-voltage-feed` for the voltage and current conventions.
The 500 Ω source uses the tetrahedron containing its centre as the gap.
For a physical feed with a fixed extent, use ``gap`` to name a meshed
volume. Read the terminal voltage from ``/dgtd/ports/feed/Vtotal``.

The solver updates the current, conductivity and polarization together
at the electric midpoint. Set ``resistance=0`` to impose the waveform
at each active fine-step endpoint. Voltage and current are recorded at
the same host times, including the final sample. Both subgrid methods
default to P2 and a DG Courant factor of 0.75.

A driven antenna inside the subgrid
===================================

The coupled monopole example places a coaxial feed, ground disk, pin
and near-to-far-field monitor on the subgrid. A native eigenmode port
launches a pulse up the coax. The DGTD subgrid passes the radiation
to the surrounding Yee grid, whose PML absorbs it.

.. code-block:: console

   python testing/dgtd/coaxial_monopole/run_dgtd.py --coupled --output .

Use ``--integrator verlet`` and a separate output directory to compare
uniform stepping with the LTS-Verlet default on the same antenna. Add
``--through`` for a two-port line with an analytic transmission phase.
In an archived four-level P2 run, this line used 8,105, 2,873, 2,065 and 2,630 elements
at :math:`h,2h,4h,8h` respectively. The maximum transmission phase
error was 0.0482° compared with 0.0494° for uniform Verlet.

The same geometry, feed and monitors can be attached to the subgrid
using the standalone antenna builder.

.. code-block:: python

   import gprMax as g
   from examples.antennas.dgtd_monopole import add_monopole, point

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
----------------------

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

The WR-90 horn example uses a matched port and records radiation on
the DG mesh. Add ``--yee-ntff`` for an exterior Yee Ramahi monitor or
``--yee-ntff equivalent-current`` for the Yee equivalent-current transform.

.. code-block:: console

   python -m examples.features.subgrids.dgtd_horn --hybrid --gpu 0 --output horn_hybrid
   python -m examples.features.subgrids.dgtd_horn --hybrid --metal --output horn_hybrid_metal
   python -m examples.features.subgrids.dgtd_horn --hybrid --copper --integrator lts-verlet --gpu 0 --output horn_copper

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
=============================================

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

   P2/Q2 achieved the lowest band RMS error (0.879%) in the subgrid
   sweep. The subgrid results include propagation on the Yee grid
   and transmission through the interface. Each run allowed four
   levels, and the meshes used two.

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

   python testing/dgtd/subgrid_pec_sphere/run_dgtd.py --gpu 0 --dielectric 2 --debye 2 40 --output runs/subgrid_pec_sphere/debye
   python testing/dgtd/subgrid_pec_sphere/plot.py --runs runs/subgrid_pec_sphere/debye --output runs/subgrid_pec_sphere/debye

In the archived dielectric tests with P2 fields on 2,916 straight-sided
tetrahedra, the band RMS errors with uniform
Verlet were 5.444% for the conductive case and 5.932% for the Debye
case. With two-level LTS-Verlet on the same meshes, they were 6.595% and
7.365%, respectively. The relative differences in complex far fields
between the two time integrators were 0.557% and 0.754%.

.. _dgtd-subgrid-ringdown:

Field energy after the source switches off
==========================================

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
-----------------------------------------------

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
---------------------------------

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

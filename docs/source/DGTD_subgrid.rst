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

Run this complete CPU model in a writable directory with gprMax and
Gmsh installed. The host uses cubic 3 mm Yee cells. A 12 mm DGTD box
contains a dielectric sphere with a radius of 3 mm and relative
permittivity 3. Its surface follows the tetrahedral mesh.

The source and the exterior probe are on the host, each five Yee cells
from the nearest DGTD face. That leaves space for the four exterior
rows used by broadband matching. The material, sphere and centre probe
belong to the patch. All coordinates are global metres.

.. code-block:: python

   import gprMax as g
   import h5py
   import numpy as np

   scene = g.Scene()
   scene.add(g.Domain(p1=(0.090,) * 3))
   scene.add(g.Discretisation(p1=(0.003,) * 3))
   scene.add(g.TimeWindow(iterations=85))
   scene.add(g.PMLThickness(thickness=5))
   scene.add(g.OMPThreads(n=2))
   scene.add(g.Waveform(id="pulse", wave_type="ricker", amp=1, freq=6e9))
   scene.add(g.HertzianDipole(p1=(0.021, 0.042, 0.042),
                               polarisation="z", waveform_id="pulse"))
   scene.add(g.Rx(p1=(0.063, 0.042, 0.042), id="transmitted"))

   region = g.SubGridDGTD(p1=(0.036,) * 3, p2=(0.048,) * 3)
   region.add(g.Material(id="dielectric", er=3, mr=1, se=0, sm=0))
   region.add(g.Sphere(p1=(0.042,) * 3, r=0.003, material_id="dielectric"))
   region.add(g.DGTDMesh(preset="coarser", max_frequency=18e9, geometry_order=1))
   region.add(g.DGTDSolver(field_order=1))
   region.add(g.Rx(p1=(0.042,) * 3, id="inside"))
   scene.add(region)
   g.run(scenes=[scene], outputfile="sphere_native", cpu_precision="double", hide_progress_bars=True)

   with h5py.File("sphere_native.h5", "r") as out:
       for path in ("dgtd/rxs/rx1/Ez", "rxs/rx1/Ez"):
           trace = out[path][:]
           print(path, trace.size, np.max(np.abs(trace)))

**Check both probes.** Expect 85 samples and a finite, nonzero peak in
each trace. The receiver in the sphere is ``dgtd/rxs/rx1/Ez``. The
other is ``rxs/rx1/Ez``. Both record on the host clock even though
the patch takes multiple internal steps. Check the selected matching
profile and the number of substeps in the log. One two-thread CPU run
took about seven seconds and gave peaks of 393 V/m inside and 277 V/m
outside. Mesh generation and hardware affect these numbers.

**Check the mesh.** This first run uses a faceted sphere and linear
fields to keep the calculation small. For a convergence check, change
the preset to ``"normal"``, set both ``geometry_order`` and ``field_order``
to 2 and compare the traces. The curved mesh can take several minutes
to solve. The peak near the centre is sensitive to the sphere geometry.

**Try a control run.** Omit the ``region.add(g.Sphere(...))`` line
and change the output stem in the run and reader. The remaining empty
patch lets you measure the additional signal due to the sphere. Check
the incident pulse alignment and extend the time window before using
the difference as a frequency response.

Compare interface matching and material loss
============================================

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

   python -m examples.dgtd_subgrid.dielectric_sphere.dgtd_sphere --integrator lts-verlet --output sphere
   python -m examples.dgtd_subgrid.dielectric_sphere.dgtd_sphere --integrator lts-verlet --interface-matching none --output sphere_unmatched
   python -m examples.dgtd_subgrid.dielectric_sphere.dgtd_sphere --integrator lts-verlet --interface-matching broadband-phase --output sphere_phase
   python -m examples.dgtd_subgrid.dielectric_sphere.dgtd_sphere --integrator lts-verlet --conductivity 0.005 --output sphere_lossy

These command-line runs import the air box and sphere from
``examples/dgtd_subgrid/dielectric_sphere/dgtd_sphere.geo``. The Python script
above builds the geometry directly and uses a shorter time window.

.. _dgtd-subgrid-metal:

Running on Apple Silicon
------------------------

From the repository root, run the sphere example on the Apple GPU.

.. code-block:: console

   python -m examples.dgtd_subgrid.dielectric_sphere.dgtd_sphere --metal --output sphere_metal

For the Python example above, change the run call to
``g.run(scenes=[scene], outputfile="sphere_metal", metal=True)``.
Leave ``DGTDSolver(backend="auto")`` at its default or specify
``backend="metal"``. Omit ``subgrid=True``, which enables HSG subgrids.
Update the reader to open ``sphere_metal.h5``. Its ``/dgtd`` group records ``backend="Metal"``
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
surface in homogeneous lossless material. A normalized scattering
measurement needs a single active plane wave across the entire model.
Disable additional drives in the host and every other patch. Passive
probes can remain in place.

**Find a snapshot.** With ``outputfile="scan"``, the host writes
``scan_snaps/field.h5`` for a snapshot named ``field``. A patch with
``id="near"`` writes ``scan_snaps/near/field.h5``. The same directory
rule applies to triangular and tetrahedral patches and to VTKHDF.
Each snapshot uses its filename's basename in the assigned directory.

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

   python -m examples.dgtd_subgrid.dielectric_sphere.dgtd_sphere --match-yee --geometry-only --output sphere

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

Run ``python -m examples.dgtd_subgrid.multiple_patches.dgtd_patches`` to place two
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

Check the interface and the solution
====================================

Use the first guide to choose a coupling profile. The second shows how
to measure antenna radiation and scattering through the interface and
how to check for late-time growth.

.. toctree::
   :maxdepth: 1

   dgtd_matching
   dgtd_subgrid_cases

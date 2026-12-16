********************
Using a DGTD subgrid
********************

Use a ``SubGridDGTD`` to fit a tetrahedral mesh around a localized object
while keeping the rest of the scene on the Cartesian Yee grid. The
tetrahedra exchange tangential fields with the Yee grid at the six faces
of a rectangular box. The subgrid advances its tetrahedral fields,
the electric edges on the box and the adjacent Yee magnetic samples
together on the finer DG time step.

The Yee scene supplies the exterior absorbing boundary. A source can
illuminate the object from the main grid or excite it at a feed in the
DG mesh. Use the :ref:`DGTD argument tables <dgtd-api-reference>` for
the constructors and :doc:`DGTD_subgrid_theory` for the field exchange
and energy balance.

A dielectric sphere illuminated by a dipole
===========================================

The example uses the full Yee Courant step and :ref:`automatic interface
matching <dgtd-three-row>`. It places a sphere of radius 3 mm and relative permittivity 3
inside a 12 mm DG box. A z-directed dipole on the main grid radiates
towards the sphere. One receiver samples the DG field at the sphere
centre. A second receiver measures the transmitted field on the Yee
grid. The host cell size is 3 mm.

From the repository root, install the DGTD extra with
``python -m pip install -e ".[dgtd]"``. For NVIDIA CUDA use
``python -m pip install -e ".[cuda,dgtd]"`` with the gprMax CUDA
toolchain. These commands run the supplied Gmsh model with a lossless
sphere using automatic matching and geometric masses, then with an electric
conductivity of 0.005 S/m. Append ``--gpu 0``
to any command for CUDA. The default backend is Cython/OpenMP.

The DGTD fields use double precision. The Yee fields follow
``cpu_precision`` or ``gpu_precision`` in ``g.run`` and default to single
precision. Set the corresponding option to ``"double"`` for long energy
records or close CPU and CUDA comparisons.

.. code-block:: console

   python -m examples.features.subgrids.dgtd_sphere --output sphere
   python -m examples.features.subgrids.dgtd_sphere --interface-matching none --output sphere_unmatched
   python -m examples.features.subgrids.dgtd_sphere --conductivity 0.005 --output sphere_lossy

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
   scene.add(g.HertzianDipole(p1=(0.024, 0.042, 0.042),
                               polarisation="z", waveform_id="pulse"))
   scene.add(g.Rx(p1=(0.060, 0.042, 0.042), id="transmitted"))

   region = g.SubGridDGTD(p1=(0.036,) * 3, p2=(0.048,) * 3)
   region.add(g.Material(id="dielectric", er=3, mr=1, se=0, sm=0))
   region.add(g.Sphere(p1=(0.042,) * 3, r=0.003, material_id="dielectric"))
   region.add(g.DGTDMesh(preset="normal", max_frequency=18e9))
   region.add(g.DGTDSolver(field_order=2))
   region.add(g.Rx(p1=(0.042,) * 3, id="inside"))
   scene.add(region)
   g.run(scenes=[scene], outputfile="sphere_native", cpu_precision="double")

Reading the result
==================

The command-line example writes ``sphere.h5``. Its ``/dgtd`` group
contains the mesh, integration settings and measurements owned by the
subgrid. Read the two z components at the host sampling interval.

.. code-block:: python

   import h5py
   import numpy as np

   with h5py.File("sphere.h5") as out:
       dg = out["dgtd"]
       print(dg.attrs["coupling"], dg.attrs["time_integrator"])
       print(dg.attrs["interface_matching"], dg.attrs["interface_matching_reason"])
       print(dg.attrs["tetrahedra"], dg.attrs["substeps_per_half_step"])
       inside = dg["rxs/rx1/Ez"][:]
       transmitted = out["rxs/rx1/Ez"][:]
       time_ns = np.arange(len(inside)) * out.attrs["dt"] * 1e9
       print(time_ns.shape, inside.shape, transmitted.shape)

The ``coupling`` and ``time_integrator`` attributes read
``"dgtd_subgrid"`` and ``"verlet"``. The attribute ``dt`` on the
file gives the Yee step. On ``/dgtd`` both ``dt`` and ``integration_dt``
give the fine DG step. The other interface attributes record
``interior_flux="centered"``, ``interface_flux="alternating"``,
``interface_time="symmetric"`` and ``yee_trace="whitney"``.

Add ``Rx``, ``RxArray`` or ``Snapshot`` to the subgrid to sample its
element polynomials. Place probes on either side of a discontinuity to
resolve both traces. A point exactly on an interface uses the first
containing tetrahedron. A DG-owned ``NTFFSurface`` can collect fields
for a frequency-domain near-to-far-field transform. Place the entire
surface in homogeneous lossless material.

Placing and meshing the box
===========================

#. Place a single DGTD subgrid on the main Yee scene. Align every box
   face with a host grid plane. In the sphere example the faces at
   36 and 48 mm lie on host planes 12 and 16.
#. Keep the Yee background homogeneous, isotropic, lossless and
   nondispersive on the shared electric edges and in the one-cell
   exterior layer. Inside the box the DG mesh supplies the material.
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

For :ref:`dgtd-mesh-refinement`, set ``mesh_refinement=True`` on the
subgrid solver. A separate Yee model drives a short P1 Verlet pilot,
including sources outside the DGTD region. The main Yee grid spacing,
host time step and ``match_yee`` choice stay fixed. The accepted mesh
has its own DGTD substep count. The production run starts with fresh
fields and material, port and PML histories. The additional pilot host
requires memory and setup time, even for a small DGTD region.

.. code-block:: python

   region.add(g.DGTDSolver(time_integrator="lts-verlet", mesh_refinement=True))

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
The lossless background requirement applies to the Yee material there.

.. _dgtd-subgrid-integrator:

Time steps and field order
==========================

The native sphere example uses the default full host Courant step.
The DG solver has its own stability estimate, scaled by ``DGTDSolver(courant=...)`` (default
0.75). It takes an integer number of fine substeps in each Yee half
step. Smaller tetrahedra, a higher polynomial order, port backing or
faster material response can increase that count. Choose P1 through P4
with ``field_order``. The default is P2.

The solver also checks how fast the shared electric edges can
oscillate. For example, a high-permittivity dielectric can slow waves
inside the box while the surrounding Yee cells remain in vacuum. In
that case the edge limit can require extra substeps. The ``/dgtd``
attributes ``edge_dt_limit`` and ``element_dt_limit`` give the interface
and minimum tetrahedral limits in seconds. The actual
substep ``dt`` can be shorter to satisfy the other limits and divide
the Yee half step evenly.

``DGTDSolver(time_integrator="auto")`` selects Störmer–Verlet
(``"verlet"``) for every DGTD subgrid. The second option,
``"lts-verlet"``, permits up to four local DG step sizes. Both methods support
the same materials, sources, ports, walls and monitors. Both use the
Whitney trace and alternating flux on all six box faces. The
interior DG flux is centered, with local jump damping inside a modal
port's backing PML. The main grid controls the run duration through
``TimeWindow``.

For a small refined feature such as a feed gap, try

.. code-block:: python

   region.add(g.DGTDSolver(time_integrator="lts-verlet", lts_levels=4))

The default four levels allow DG electric fields and their polarization
states to advance at :math:`h,2h,4h,8h`. Here :math:`h` is the fine DG
step. The longest local step must fit inside a **Yee half step**.
Changing ``lts_levels`` leaves the host step and output times unchanged.
One level gives uniform Verlet.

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

.. _dgtd-three-row:

Reducing reflection at the interface
=====================================

Even in vacuum, the same tangential electric field can produce different
magnetic responses on the two grids. This mismatch reflects part of the
incident wave. To reduce the return, gprMax adjusts electric and magnetic
masses in three Yee rows along each face of the DG box. The Whitney trace,
its adjoint magnetic return and the time-stepping algorithm stay in place.
``DGTDMesh(match_yee=...)`` controls boundary triangulation independently.

The default ``interface_matching="auto"`` selects ``"spatial-only"`` for a
cubic Yee grid at the full 3-D Courant step, uniform Verlet subcycling
and three eligible exterior layers with vacuum properties. Otherwise it
selects ``"none"``, the original Whitney coupling with a one-cell exterior.
Both paths require a valid DGTD subgrid. If even the one-cell layer is
unavailable, model construction fails. A moving source can change the
selection between shots on a reused mesh.

.. code-block:: python

   region = g.SubGridDGTD(
       p1=(0.036,) * 3, p2=(0.048,) * 3, interface_matching="auto"
   )
   region.add(g.DGTDMesh(max_frequency=8e9, match_yee=False))
   region.add(g.DGTDSolver(field_order=2, time_integrator="verlet"))

To compare the two settings on the same mesh, set ``interface_matching``
on ``SubGridDGTD`` explicitly.

* ``"none"`` uses geometric Yee masses and the usual one-cell exterior.
* ``"spatial-only"`` requires the three-row stencil and reports an error
  if the geometry, material or integrator prevents matching. Use the full
  Yee step for this vacuum calibration. A reduced step can increase oblique
  reflection. At a host stability factor of 0.5 or below the solver warns
  and keeps the requested step.

Matching requires a cubic, nondispersive Yee host and uniform Verlet
subcycling. Leave at least three homogeneous, lossless, isotropic cells
with :math:`\epsilon_r=\mu_r=1` between every box face and the boundary
or PML. A material with these properties can have any name. A dielectric
target can sit inside the DG box. Keep Yee sources, ports, TF/SF and NTFF
surfaces, impedance surfaces, SAR samples and Yee subgrids clear of the
three layers. The solver checks the surrounding solid cells, staggered
material IDs and the samples read by the outermost curls.

The CPU and CUDA bulk updates use a private copy of the material index
array. Physical material IDs remain unchanged. The modified masses enter
the usual exchange bound, so the exchange coefficient and fine step count
can change. Matching targets the return from one interface. Interference
between faces and the target can still increase the error of a finite
scattering calculation. Place field probes beyond the three rows when
comparing with an unmodified Yee field. Within those rows the conserved
magnetic flux uses the local mass weights.

In the HDF5 output, ``/dgtd`` records the requested option in
``interface_matching_requested``, the actual profile in ``interface_matching``
and the selection reason in ``interface_matching_reason``. It also records ``host_dt``,
``dt``, ``substeps_per_half_step``, ``interface_bound_s2_inv`` and
``exchange_filter_s2``. For a matched interface, the ``/dgtd/yee_storage``
group contains the three-by-four ``rows`` array and the component-major
indices, masses and exterior fractions for each field (``E_ids``,
``E_mass``, ``E_fraction`` and their ``H`` counterparts). See
:ref:`dgtd-three-row-theory` for their definitions.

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

Use ``--integrator lts-verlet`` and a separate output directory to
compare clocks on the same antenna. Add ``--through`` for a two-port
line with an analytic transmission phase. With the default four levels,
one P2 run of this line used 8,105, 2,873, 2,065 and 2,630 elements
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
the device. Add ``VirtualWaveguide(port=1)`` to the subgrid to generate the
feed extension and its PML, or supply a physical straight backing using
``pml_backing``. Native rational loads also belong to the subgrid. Add
``NetworkTerminal`` at the DG gap and select its admittance with
``network_id``. A model declared on the Yee host is available to its DGTD subgrid.
The source and receiver use the modal fields on the DG triangles. With
``element_order="auto"`` the aperture order is one on a P1 subgrid and two
on P2 through P4 subgrids. Set ``element_order="match"`` on the port to
follow the subgrid order. The same ``symmetry`` and ``mode_polarizations``
options apply as in a standalone DGTD domain. The Yee host exchanges fields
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
with a ``VirtualWaveguide`` also records the generated elements in
``dgtd/virtual_guides/portN``. To drive several ports in turn, place the
port definitions and excitation on one subgrid and use ``EigenmodeStudy``
as in :doc:`DGTD`. Give each requested transform a distinct ID. Embedded
patterns can come from the DG monitor or from a host monitor between the
exterior layer and the PML. A closed host surface measuring radiation
from a DG source must enclose the entire subgrid, including when Gmsh
supplies the box bounds.

The WR-90 horn example uses a virtual guide and records radiation on
the DG mesh. Add ``--yee-ntff`` for an exterior Yee Ramahi monitor or
``--yee-ntff equivalent-current`` for the Yee equivalent-current transform.

.. code-block:: console

   python -m examples.features.subgrids.dgtd_horn --hybrid --gpu 0 --output horn_hybrid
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
as a power fraction. See :doc:`impedance_surfaces` for the fitting
controls.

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

Alternatively, place a TF/SF source inside the DG region with
``subgrid.add(g.DiscretePlaneWaveAngles(...))``. Set the injection box
inside the coupling boundary. The DG elements inside this box then carry
the total field. Its scattered field propagates outward through the DG
elements and into the Yee host. A native NTFF surface between the TF/SF
box and the coupling boundary can record ``outputs=["rcs"]`` directly.
The angles, polarization, material and meshing requirements are the same
as for the :ref:`standalone source <dgtd-scattered-plane-wave>`.

The PEC sphere benchmark compares the DGTD subgrid and a 3:1 refined
Yee subgrid with Mie theory.
Both use the full host Courant factor, the same incident wave and
the same observation cuts.

.. code-block:: console

   python testing/dgtd/subgrid_pec_sphere/run_dgtd.py --gpu 0
   python testing/dgtd/subgrid_pec_sphere/run_fdtd.py --gpu 0
   python testing/dgtd/subgrid_pec_sphere/plot.py --runs runs/subgrid_pec_sphere --output runs/subgrid_pec_sphere

.. figure:: ../../testing/dgtd/subgrid_pec_sphere/comparison.png
   :alt: Angular scattering errors for a PEC sphere using a tetrahedral subgrid and a refined Yee subgrid.

   The 16 mm radius PEC sphere uses a 2.5 mm exterior Yee grid. Across
   seven frequencies from 2 to 5 GHz, the band RMS angular RCS error
   against Mie theory was 3.680% for the P2 DGTD subgrid and 9.121%
   for the refined Yee subgrid.

For a dielectric Mie comparison, run the DGTD driver with
``--dielectric 4 --conductivity 0.1`` for a conductive sphere, or
``--dielectric 2 --debye 2 40`` for a sphere with a Debye increment of
2 and relaxation time of 40 ps. The plotter reads the constitutive law
from the HDF5 file. Use a separate directory for each material.

.. code-block:: console

   python testing/dgtd/subgrid_pec_sphere/run_dgtd.py --gpu 0 --dielectric 2 --debye 2 40 --output runs/subgrid_pec_sphere/debye
   python testing/dgtd/subgrid_pec_sphere/plot.py --runs runs/subgrid_pec_sphere/debye --output runs/subgrid_pec_sphere/debye

With P2 fields on 2,916 tetrahedra, the band RMS errors with uniform
Verlet were 5.444% for the conductive case and 5.932% for the Debye
case. With two-level LTS-Verlet on the same meshes, they were 6.595% and
7.365%, respectively. The relative differences in complex far fields
between the two time integrators were 0.557% and 0.754%.

.. _dgtd-subgrid-ringdown:

Field energy after the source switches off
==========================================

A finite pulse excites a 60 mm closed PEC cavity. After the source
switches off, the fields repeatedly cross the subgrid boundary. A
second run places a 3 mm lossless cube of relative permittivity 4 inside
the DG box. The Yee-only vacuum cavity provides a reference.

.. code-block:: console

   python testing/dgtd/subgrid_stability/run_dgtd.py --gpu 0
   python testing/dgtd/subgrid_stability/run_dgtd.py --gpu 0 --loaded
   python testing/dgtd/subgrid_stability/run_fdtd.py --gpu 0
   python testing/dgtd/subgrid_stability/plot.py --runs runs/subgrid_stability --output runs/subgrid_stability

.. figure:: ../../testing/dgtd/subgrid_stability/stability.png
   :alt: Ringdown energy histories for the vacuum and dielectric-loaded cavities.

   The vacuum traces overlap near 0.278 nJ. Circles mark the Yee
   reference. The dielectric case uses a different pulse and stores
   about 0.114 nJ. All runs span 500,000 host steps (1.444 µs) in
   double precision on CUDA.

The field energy counts the DG volume once and clips the Yee dual
volumes at the subgrid boundary. The time-discrete invariant includes
a step-size correction. The maximum sampled relative deviation from the
2–6 ns median was :math:`1.33\times 10^{-15}` for both subgrid cases.
In the Yee-only control it was :math:`8.88\times 10^{-16}`. This check
applies to closed, lossless, nondispersive models with centered fluxes.

With ``--integrator lts-verlet --lts-levels 2`` the dielectric case used the longer
step on 24 of 168 tetrahedra. Its maximum invariant deviation was
:math:`2.66\times 10^{-15}` at the default host Courant factor of 0.5
in this benchmark. Repeating all three simulations with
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

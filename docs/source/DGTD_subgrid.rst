********************
Using a DGTD subgrid
********************

A coax-fed monopole has a rounded pin and shield surrounded by a much
larger volume of air. On a finite-difference time-domain (FDTD) grid,
gprMax assigns each conductor to locations on an existing Cartesian Yee
lattice. In discontinuous Galerkin time-domain (DGTD), Gmsh fits
tetrahedra to the specified conductor surfaces. A polynomial describes
the fields inside each tetrahedron. The Yee grid is economical in open
space. The DG mesh can resolve the curved feed locally, at the cost of
more work per element and a smaller time step near fine features.

A **DGTD subgrid** combines the two descriptions. The main
scene owns the Yee grid. A ``SubGridDGTD`` owns the field solution inside
a rectangular box. Direct coupling, the default, exchanges tangential fields
at its six faces. Experimental Huygens coupling uses two nested surfaces
to transfer fields between Yee and DGTD. This exchange has its own
discretization error and run cost. Use a DGTD subgrid when the fitted geometry
is localized and you want to keep a Yee exterior. Use :doc:`DGTD` when
you want one tetrahedral domain throughout, or for a first introduction
to materials, feeds and mesh presets. Testing of the Yee–DGTD interface is ongoing.
The :ref:`DGTD argument tables <dgtd-api-reference>` give the subgrid
coupling options and the placement convention for imported meshes. Set
``GmshGeometry(origin=...)`` in global metres.

A first example with a monopole in a Yee domain
===============================================

The first example moves the standalone monopole into a Yee scene. Its
pin, disk, coaxial feed and measuring surface use the same geometry as
before. A pulse travels up the coax, radiates across the subgrid boundary
and is absorbed at the edge of the Yee grid. The port measures reflection
in the coax. The near-to-far-field (NTFF) surface measures radiation
inside the subgrid.

From the repository root, in a gprMax environment with the DGTD extra
installed (``python -m pip install -e ".[dgtd]"``), run the supplied case.
It writes ``dgtd_subgrid.h5`` using Cython/OpenMP. Append ``--gpu 0`` in
a CUDA-enabled installation to run on the GPU.

.. code-block:: console

   python testing/dgtd/coaxial_monopole/run_dgtd.py --coupled --output .

In Python, first build the host scene with the usual FDTD commands for
the domain, cell spacing and exterior PML. Then create a ``SubGridDGTD``
inside that scene. The subgrid uses the same geometry-first procedure as a
standalone DGTD domain. Define any new materials on the subgrid with
``g.Material``, add the solids with their ``material_id``, and specify
the local mesh with ``DGTDMesh``. Here ``add_monopole(subgrid)`` supplies
the geometry, feed, monitor and mesh settings using the built-in
``pec`` and ``free_space`` materials.
To preview its mesh, add ``geometry_only=True`` to the final
``g.run`` call and open ``dgtd_subgrid.dgtd.msh`` in Gmsh.
The MSH contains the physical device mesh. The solved subgrid's HDF5
``dgtd`` group also contains any generated virtual-guide tetrahedra and
identifies them in ``virtual_guides/portN``.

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
or 12 mm. The DG box faces must transmit fields to the host.

A shielded guide inside the subgrid can also use the :ref:`eigenmode port <dgtd-eigenmode-port>`.
Add the band, port and excitation to the subgrid. Point the port normal into
the device. Add ``VirtualWaveguide(port=1)`` to the subgrid to generate the
feed extension and its PML, or supply a physical straight backing using
``pml_backing``. Native rational loads also belong to the subgrid. Add
``NetworkTerminal`` at the DG gap and select its admittance with
``network_id``. A model declared on the Yee host is available to its DG subgrid.
The source and receiver use the modal fields on the DG triangles. The Yee
host exchanges fields with the subgrid at its direct-flux boundary. Read the
modal datasets under ``dgtd/eigenmode_ports/portN``.

Read the first result
=====================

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

Placing the interface
=====================

For direct flux, the ``p1`` and ``p2`` corners of ``SubGridDGTD`` locate the six faces
where the solvers exchange fields. In the monopole model the box
encloses the whole feed, and all six faces lie in vacuum. A radiated
wave thus crosses from tetrahedra into Yee cells in the same material.

#. Set all six exterior faces on host grid planes. Leave a *collar*, a
   layer of uniform Yee material at least one host cell wide just outside
   the box. Keep host sources, metal and PML clear of the box and collar.
   Here the host PML begins 12 mm from the outer boundary, leaving 6 mm
   (three Yee cells) of air between each subgrid face and the PML.
#. Add native solids or a ``GmshGeometry`` to the subgrid. Gmsh labels the
   exterior of a native box ``yee``. For an imported model, give the six
   exterior faces that physical name or supply a boundary-name mapping.
   The physical material groups and wall conditions use the conventions in
   :doc:`DGTD`.
#. Add ``DGTDMesh`` and, if needed, ``DGTDSolver``. Their settings apply
   inside the box. ``Discretisation`` sets the host spacing. The default
   P2 field is quadratic in each tetrahedron. With ``match_yee=False``,
   a boundary triangle can cross several Yee tiles.
   With ``match_yee=True``, Gmsh splits each host tile into two
   triangles. The matched option requires four straight Cartesian edges on
   each coupling surface. The interior mesh follows the material geometry
   in both cases.
#. Add the DGTD subgrid directly to the main Yee scene with ``scene.add(subgrid)``.

.. figure:: ../../images_shared/dgtd_physics_sphere_section.png
   :alt: Sections through a dielectric sphere in an unstructured DGTD subgrid embedded in a rectangular Yee grid.

   The outer Cartesian grid provides the tangential electric field on
   the subgrid boundary. Refining the material interface increases the
   number of sphere facets while preserving the matched rectangular
   coupling mesh.

Coupling through two Huygens surfaces
=====================================

Choose ``coupling="huygens"`` to exchange fields on two overlapping grids.
The inner surface is the box specified by ``p1`` and ``p2``. Here the coarse
Yee fields drive the tetrahedra. At the outer surface the DG scattered field
corrects the Yee curl. The tetrahedral mesh extends past this surface to a
local absorbing layer. The host has its own exterior PML.

.. code-block:: python

   # On a 2.5 mm Yee grid, this places the outer faces at 35 and 85 mm.
   region = g.SubGridDGTD(id="sphere", p1=(0.040,) * 3, p2=(0.080,) * 3,
                          coupling="huygens", is_os_sep=2, absorber="auto")
   region.add(g.Sphere(p1=(0.060,) * 3, r=0.016, material_id="pec"))
   region.add(g.DGTDMesh(preset="coarser", max_frequency=6e9,
                         max_size=0.008, boundary_size=0.004))
   region.add(g.DGTDSolver(field_order=2))
   scene.add(region)

Put the device and its feeds inside the inner box. Keep both surfaces, the
overlap and the local absorber in free space. The two surfaces are separated
by at least two main Yee cells along each axis. Omitting ``is_os_sep`` and
``absorber`` gives the settings shown above. Gmsh extends the mesh beyond
the outer surface by two host-cell widths of clearance and six more for
the graded absorber. To set a particular physical length, use
``pml_separation_m`` for clearance and add ``g.PMLThickness(thickness_m=...)``
to the subgrid for layer thickness.
Gmsh fits each surface by dividing the air volume along its six rectangles.
Each rectangle is tiled by triangular tetrahedron faces. The triangles can
cross the edges of individual Yee face tiles. Native and imported meshes
must pass the same coverage check on all six rectangles of **both** boxes.
For imported geometry, supply the extended volume, fitted inner and outer
surfaces, and a PEC cap beyond the local absorbing layer. The outer transfer evaluates
the DG polynomial at the staggered Yee locations.

At the inner surface, DGTD averages neighboring Yee samples before interpolation.
The two-cell minimum keeps this stencil inside the outer surface. The filter
attenuates wavelengths near the Yee grid spacing. Beyond the outer surface,
the graded layer damps electric and magnetic fields at equal rates. The host
PML absorbs waves that propagate to the exterior of the main scene.

Use a DG-owned receiver or NTFF surface inside the inner box for total fields.
A main-grid receiver there samples the coarse background solution. To measure
the transmitted or scattered field on the main grid, place its receiver or
NTFF surface outside the outer surface and its one-cell stencil.

The PEC sphere example compares the two DGTD couplings with a 3:1 refined
FDTD Huygens subgrid and Mie theory. All three runs use the same main-grid
plane wave and measure both principal-plane RCS cuts on the exterior Yee
grid. Run the three models and generate the comparison from the repository root.

.. code-block:: console

   python testing/dgtd/subgrid_pec_sphere/run_dgtd.py --coupling direct
   python testing/dgtd/subgrid_pec_sphere/run_dgtd.py --coupling huygens
   python testing/dgtd/subgrid_pec_sphere/run_fdtd.py
   python testing/dgtd/subgrid_pec_sphere/plot.py --runs runs/subgrid_pec_sphere --output runs/subgrid_pec_sphere

.. figure:: ../../testing/dgtd/subgrid_pec_sphere/comparison.png
   :alt: RCS error against Mie theory for the three subgrids from 2 to 5 GHz, and their 3.5 GHz H-plane cuts.

   The FDTD subgrid voxelizes a 16 mm radius sphere on a 0.833 mm grid.
   Both DGTD cases use P2 fields on conformal meshes. The exterior Yee
   monitor measures the same two angular cuts over a 1.6 ns record.

Direct flux and the host time step
==================================

The direct subgrid takes its tangential electric field from the Yee edges
and returns its magnetic surface current to those same edges. This is the
alternating flux. If :math:`P` projects the Yee edge values :math:`e` onto a
triangular face with outward normal :math:`\mathbf n`, its numerical traces
are :math:`E^*=P e` and :math:`q^*=-\mathbf n\times\mathbf H_D`.
Half of the exterior Yee magnetic circulation is applied before the DG solve
and half after it. This symmetric exchange pairs the work seen by the two
solvers. See :doc:`DGTD_subgrid_theory` for the derivation.

The tested starting point for direct coupling is
``scene.add(g.TimeStepStabilityFactor(f=0.5))`` on the host scene.
This halves the Yee time step. ``DGTDSolver(courant=...)`` controls the
local DG substeps. The separate ``testing/dgtd/subgrid_stability`` case
measures field energy after a pulse in a closed PEC cavity. Its output
gives both the number of host steps and the physical duration.

For a direct-flux DGTD subgrid excited from the host, ``time_integrator="lts-ab3"`` permits
eligible elements to step at twice the fine DG interval. Coupled native
ports use RK4. The DG step, including the local tiers where enabled,
synchronizes with the Yee half step. Increasing the field degree or
reducing the smallest element can require additional DG steps per host
update.

.. _dgtd-subgrid-ringdown:

Field energy after the source switches off
==========================================

The stability example uses a 60 mm PEC cavity. An off-centre dipole
excites the cavity, then switches off so the fields repeatedly cross the
subgrid boundary. A second run places a 3 mm lossless dielectric cube
inside the DG box. The Yee-only vacuum cavity provides a reference. The
source, mesh and commands are in ``testing/dgtd/subgrid_stability``.

.. figure:: ../../testing/dgtd/subgrid_stability/stability.png
   :alt: Post-pulse field-energy change over physical time for direct and Huygens DGTD subgrids, with a Yee-only reference.

   Each curve shows the trailing 4 ns median of the field-energy
   diagnostic relative to its median from 2 to 6 ns. Zero dB is the
   early post-pulse level. The CSV also records the Yee and DG field
   energies separately. The Yee norm includes interior samples copied
   from DG in the direct case. The Huygens sum includes both fields
   in the overlap. Each simulation advances 100,000 host steps. The direct
   curves end earlier in physical time because they use half the Yee step.

At the common time of 289 ns, the direct energy diagnostic retained
67% of its early value in vacuum and 57% with the dielectric. The
Huygens diagnostic grew by 5.1% and 3.2%, respectively. By 578 ns the
Huygens increase was about 12% in both cavities. The Yee-only vacuum reference
changed by 0.2% between the same two averaging windows.

The benchmark also isolates the effect of the automatic absorber by setting
its damping to zero on the same mesh and time step. In that diagnostic the
energy crossed a million times its early peak at host step 21,150 in vacuum
and 20,750 with the dielectric.

.. _dgtd-subgrid-plane-wave:

Illuminating a DGTD subgrid with a plane wave
=============================================

For scattering from a DGTD subgrid, add the incident waveform and plane-wave
source to the **Yee scene** to illuminate the whole subgrid. The host launches the wave on a
total-field/scattered-field (TF/SF) box. The incident field reaches the
subgrid through the same coupling faces that carry the scattered wave
back to the Yee grid. Enclose the subgrid within the total-field region
and keep every injection face clear of the subgrid and its one-cell collar.

For example, take the host to be a 162 mm cube with 3 mm Yee
cells. The DGTD subgrid extends from 54 to 108 mm on each axis. The following
host declarations place the injection faces at 30 and 132 mm and excite
the same propagation direction and electric polarization as the
:ref:`standalone sphere <dgtd-scattered-plane-wave>`.

.. code-block:: python

   scene.add(g.Waveform(wave_type="ricker", amp=1, freq=3.5e9, id="pulse"))
   scene.add(g.DiscretePlaneWaveAxial(p1=(0.030,) * 3, p2=(0.132,) * 3,
                                      axis="x", psi=90, waveform_id="pulse"))

Inside the illuminated subgrid, subtract the complex far field from a second run
with the scatterer replaced by its background material. Keep the mesh,
source and monitors fixed. An exterior Yee monitor can sample the scattered
field directly outside the injection box. Use the incident plane-wave
spectrum to normalize the radar cross section.

Alternatively, place a TF/SF source inside the DG region with
``subgrid.add(g.DiscretePlaneWaveAngles(...))``. Set the injection box
inside the coupling boundary. The DG elements inside this box then carry
the total field. Its scattered field propagates outward through the DG
elements and into the Yee host. A native NTFF surface between the TF/SF
box and the coupling boundary can record ``outputs=["rcs"]`` directly.
The angles, polarization, material and meshing requirements are the same
as for the :ref:`standalone source <dgtd-scattered-plane-wave>`.

Time integrator availability
============================

Direct flux accepts ``rk4``, ``ab3`` and ``lts-ab3``. Two-surface Huygens
currently accepts ``rk4``: its surface forcing is evaluated at each RK
stage and its return field is sampled halfway through the host step.
A DG-owned eigenmode port, lumped feed, rational-network terminal or TF/SF
plane wave also requires RK4 in a coupled region. A plane wave declared on
the Yee scene uses the host integrator. Receivers and NTFF monitors sample
the fields and allow all integrators supported by the coupling. Small
tetrahedra, material rates and port backing can reduce the time step within
the selected method.

Monitoring on either side
=========================

The object that owns the NTFF surface determines which solver supplies
the fields. In the monopole, ``add_monopole(subgrid)`` attaches the
surface and transform to the subgrid. They use the fields from the
tetrahedra surrounding the antenna.
To measure the outgoing wave after it crosses the coupling interface, put
a closed NTFF surface on the Yee host, outside the subgrid and collar and
before the exterior PML. A host Ramahi monitor uses a Kirchhoff surface
integral to reconstruct the far field from those Yee samples. The two
measurements can differ as a result of coupling, propagation and sampling.
Keep the whole surface in homogeneous, lossless material, and use the same
phase origin, frequencies and angular cuts for a comparison.

Both methods write the DG mesh and outputs under ``/dgtd``. Read the
``coupling`` attribute to identify the method. Direct outputs record
``interface_flux="alternating"`` and ``interface_time="symmetric"`` as metadata.
Huygens outputs record ``huygens_filter=True``, ``absorber="auto"`` and
``local_absorber="graded_loss"``. The fitted surfaces and layer dimensions
are available in ``inner_bounds_m``, ``outer_bounds_m``, ``is_os_sep``,
``pml_separation_m`` and ``pml_thickness_m``.

Add an ``Rx``, ``RxArray`` or ``Snapshot`` to the DGTD subgrid to evaluate
the local element field at physical coordinates. The subgrid records both
electric and magnetic components at the owning Yee grid's sample interval.
Its receiver traces are under ``dgtd/rxs`` in that grid's output. Snapshots
are in a directory named for the DGTD subgrid under the run's ``_snaps``
directory.

A multiport ``EigenmodeStudy`` can place all modal ports and the excitation
on one DGTD subgrid. Add a ``VirtualWaveguide`` to the subgrid for each port
that needs an auxiliary feed. The study can retain embedded patterns from
a native far-field request or a main-grid far-field request outside the
subgrid. Give each selected transform a distinct ID and use the same
frequencies as the ports. The case declarations and array weights follow
the example in :doc:`DGTD`.

To investigate a difference from a standalone result, first keep the
antenna geometry, port reference plane, DG mesh settings and time record
fixed and refine the host spacing with the same physical PML depth.
This tests sensitivity to the exterior discretization. Repeat on the
same host with a finer DG mesh to test the device resolution. Compare
the complex reflection and the angular patterns at common valid frequencies.

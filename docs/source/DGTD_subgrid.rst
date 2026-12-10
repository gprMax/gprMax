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
a rectangular box. At the six faces, the solvers exchange tangential
fields so waves can enter or leave the box. This exchange has its own
discretization error and run cost. Use a DGTD subgrid when the fitted geometry
is localized and you want to keep a Yee exterior. Use :doc:`DGTD` when
you want one tetrahedral domain throughout, or for a first introduction
to materials, feeds and mesh presets. Testing of the Yee–DGTD interface is ongoing.
The :ref:`DGTD argument tables <dgtd-api-reference>` give the subgrid
coupling options and the placement convention for imported meshes. Set
``GmshGeometry(origin=...)`` in global metres, including for a DGTD
subgrid hosted inside a Huygens subgrid.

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
   scene.add(g.TimeWindow(time=1.2e-9))
   scene.add(g.OMPThreads(n=4))
   scene.add(g.PMLThickness(thickness=6))

   # The subgrid owns the fitted geometry, numerical feed, NTFF surface and mesh.
   subgrid = g.SubGridDGTD(id="feed", p1=point(-30, -30, -30),
                         p2=point(30, 30, 30), interface_flux="characteristic",
                         interface_time="symmetric")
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
host exchanges fields with the subgrid at its outer Huygens surface. Read the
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

The ``p1`` and ``p2`` corners of ``SubGridDGTD`` locate the six faces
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
#. Add the subgrid to its host. For direct coupling, add the subgrid to the
   main scene as above. For a Huygens subgrid, add it to the fine Yee
   working volume. Keep at least one fine cell between the DG box and the
   inner Huygens surface on every side.

.. figure:: ../../images_shared/dgtd_physics_sphere_section.png
   :alt: Sections through a dielectric sphere in an unstructured DGTD subgrid embedded in a rectangular Yee grid.

   The outer Cartesian grid provides the tangential electric field on
   the subgrid boundary. Refining the material interface increases the
   number of sphere facets while preserving the matched rectangular
   coupling mesh.

Nesting a DGTD subgrid in a Huygens subgrid
===========================================

The monopole couples directly to the main Yee grid. If the Cartesian
fields near the device also need finer resolution, a ``SubGridHSG``
provides a local region of smaller Yee cells. The DGTD subgrid then exchanges
fields with these fine cells. The Huygens surfaces farther out exchange
fields between the fine and coarse Yee grids.

For example, the following script puts a dielectric sphere in a 12 mm DG
box. The surrounding 24 mm Huygens region has 1 mm Yee cells, three times
finer than the main grid. A dipole on the main grid illuminates the sphere,
and a receiver beyond the Huygens box records the transmitted field.
Declare a material on the Yee host if both regions use it. A material or
dispersion command added to ``SubGridDGTD`` applies to its tetrahedra.
Its polarization variables then advance at the local DG time step.

.. code-block:: python

   import gprMax as g

   scene = g.Scene()
   scene.add(g.Domain(p1=(0.090,) * 3))
   scene.add(g.Discretisation(p1=(0.003,) * 3))
   scene.add(g.TimeWindow(iterations=100))
   scene.add(g.PMLThickness(thickness=5))
   scene.add(g.Waveform(wave_type="ricker", amp=1, freq=6e9, id="pulse"))
   scene.add(g.HertzianDipole(p1=(0.024, 0.042, 0.042), polarisation="z", waveform_id="pulse"))
   scene.add(g.Rx(p1=(0.060, 0.042, 0.042), id="transmitted"))

   fine = g.SubGridHSG(id="fine", p1=(0.030,) * 3, p2=(0.054,) * 3, ratio=3)
   subgrid = g.SubGridDGTD(id="sphere", p1=(0.036,) * 3, p2=(0.048,) * 3)
   subgrid.add(g.Material(id="dielectric", er=3, mr=1, se=0.005, sm=0))
   subgrid.add(g.Sphere(p1=(0.042,) * 3, r=0.003, material_id="dielectric"))
   subgrid.add(g.DGTDMesh(max_frequency=18e9, match_yee=True))
   fine.add(subgrid)
   scene.add(fine)
   g.run(scenes=[scene], outputfile="nested_sphere", subgrid=True, autotranslate=True)

The equivalent runnable CAD example is
``python -m examples.features.subgrids.dgtd_sphere --match-yee --geometry-only --output sphere``.
Open ``sphere.fine.dgtd.msh`` in Gmsh to inspect its surface triangulation.
When the main Yee grid hosts the DGTD subgrid directly, the mesh-only file is ``<output>.dgtd.msh``.

Choosing flux and time integration
==================================

After placing the box, specify how the solvers exchange fields at its
faces. On ``SubGridDGTD``, ``interface_flux`` selects the numerical flux
that relates the tangential electric and magnetic fields on the two
sides. ``interface_time`` sets when that exchange occurs during a Yee
step. The monopole uses characteristic flux with symmetric timing and
advances the fields inside the subgrid with RK4.

Let :math:`P e` denote the host's tangential electric field projected onto
a DG face. With outward normal :math:`\mathbf n`, the DG surface current
is :math:`q_D=-\mathbf n\times\mathbf H_D`. Both flux choices prescribe
:math:`E^*=P e`. The default ``alternating`` choice returns :math:`q_D`.
The ``characteristic`` choice returns

.. math::

   q^*=q_D+(E_{D,t}-P e)/Z_D .

The additional term damps a tangential electric mismatch. Independently,
``interface_time="held"`` applies the exterior magnetic circulation during
the internal solve. ``"symmetric"`` applies half of the exterior update
before that solve and half after it. For a long cavity ring-down, check both
frequency and amplitude decay at the intended host time step. See
:doc:`DGTD_subgrid_theory` for the discrete work balance.

For a DGTD subgrid excited from the host, ``time_integrator="lts-ab3"`` permits
eligible elements to step at twice the fine DG interval. Coupled native
ports use RK4. The DG step, including the local tiers where enabled,
synchronizes with the Yee half step. Increasing the field degree or
reducing the smallest element can require additional DG steps per host
update.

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

When the main grid hosts the DGTD subgrid, the output layout follows the first
example. For a DGTD subgrid inside a Huygens subgrid, the parent group is
``/subgrids/<HSG id>/dgtd``. Yee-owned monitors write
their usual host outputs. The attributes ``yee_host``, ``interface_flux``,
``interface_time`` and ``mesh_sha256`` identify the configuration.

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

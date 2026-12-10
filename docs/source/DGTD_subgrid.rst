********************
Using a DGTD subgrid
********************

Use ``SubGridDGTD`` to tetrahedralize a bounded part of a Yee model. Put
the curved conductors, dielectric interfaces and DG ports inside the
patch. The host retains its Cartesian mesh, exterior sources and radiation
boundary. Both the patch and the surrounding Yee grid run on the selected
Cython/OpenMP or CUDA backend.

A monopole in a Yee domain
==========================

The script below uses the same radiator, feed, field order and near-to-far
surface as the standalone example in :doc:`DGTD`. The exterior now consists
of 2 mm Yee cells with a six-cell PML. Run it from the repository root.

.. code-block:: python

   import gprMax as g
   from examples.antennas.dgtd_monopole import add_monopole, point

   scene = g.Scene()
   scene.add(g.Domain(p1=(0.096,) * 3))
   scene.add(g.Discretisation(p1=(0.002,) * 3))
   scene.add(g.TimeWindow(time=1.2e-9))
   scene.add(g.OMPThreads(n=4))
   scene.add(g.PMLThickness(thickness=6))

   patch = g.SubGridDGTD(id="feed", p1=point(-30, -30, -30),
                         p2=point(30, 30, 30), interface_flux="characteristic",
                         interface_time="symmetric")
   add_monopole(patch)
   scene.add(patch)
   g.run(scenes=[scene], outputfile="hybrid_monopole",
         cpu_precision="double", gpu_precision="double")

``add_monopole`` adds the PEC solids, shielded TEM feed, NTFF surface
and ``DGTDMesh`` to the patch. The port backing absorbs waves inside the
coax. Radiation crosses the patch faces and propagates across the exterior
Yee grid to the host PML. The plot in :doc:`DGTD` compares this run and
the standalone result with the same COMSOL antenna.

Placing the interface
=====================

#. Choose a rectangular box whose six exterior faces lie on host lattice
   planes. Keep a homogeneous Yee collar at least one host cell wide.
   Keep host sources, PEC objects and PML outside this collar. Native DG
   sources and conductor geometry belong inside the patch.
#. Add native solids or a ``GmshGeometry`` to the patch. Gmsh labels the
   exterior of a native box ``yee``. For an imported model, give the six
   exterior faces that physical name or supply a boundary-name mapping.
   The physical material groups and wall conditions use the conventions in
   :doc:`DGTD`.
#. Add ``DGTDMesh`` and, if needed, ``DGTDSolver``. P2 and RK4 are the
   defaults. With ``match_yee=False``, a triangle can cross several Yee
   tiles. With ``match_yee=True``, Gmsh splits each host tile into two
   triangles. The matched option requires four straight Cartesian edges on
   each coupling surface. The interior mesh follows the material geometry
   in both cases.
#. Add the patch to its host. For direct coupling, add the patch to the
   main scene as above. For a Huygens subgrid, add it to the fine Yee
   working volume. Keep at least one fine cell between the DG box and the
   inner Huygens surface on every side.

.. figure:: ../../images_shared/dgtd_physics_sphere_section.png
   :alt: Sections through a dielectric sphere in an unstructured tetrahedral patch embedded in a rectangular Yee grid.

   The outer Cartesian grid provides the tangential electric field on
   the patch boundary. Refining the material interface increases the
   number of sphere facets while preserving the matched rectangular
   coupling mesh.

For example, in a 90 mm host with 3 mm Yee spacing, the following fragment
places a 12 mm DG box inside a 24 mm Huygens region. The 3:1 refinement
gives a 1 mm fine Yee collar grid. Here ``scene`` already has its Yee
domain, spacing, time window and excitation.

.. code-block:: python

   fine = g.SubGridHSG(id="fine", p1=(0.030,) * 3, p2=(0.054,) * 3, ratio=3)
   patch = g.SubGridDGTD(id="sphere", p1=(0.036,) * 3, p2=(0.048,) * 3)
   patch.add(g.Material(id="dielectric", er=3, mr=1, se=0.005, sm=0))
   patch.add(g.Sphere(p1=(0.042,) * 3, r=0.003, material_id="dielectric"))
   patch.add(g.DGTDMesh(max_frequency=18e9, match_yee=True))
   fine.add(patch)
   scene.add(fine)
   g.run(scenes=[scene], outputfile="nested_sphere", subgrid=True, autotranslate=True)

The equivalent runnable CAD example is
``python -m examples.features.subgrids.dgtd_sphere --match-yee --geometry-only --output sphere``.
Open ``sphere.fine.dgtd.msh`` in Gmsh to inspect its surface triangulation.
For a direct main-grid patch the mesh-only filename is ``<output>.dgtd.msh``.

Choosing flux and time integration
==================================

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
before that solve and half after it. The monopole uses the characteristic
flux with symmetric timing. For a long cavity ring-down, check both
frequency and amplitude decay at the intended host time step. See
:doc:`DGTD_subgrid_theory` for the discrete work balance and cavity data.

For a patch excited from the host, ``time_integrator="lts-ab3"`` permits
eligible elements to step at twice the fine DG interval. Coupled native
ports use RK4. The DG step, including the local tiers where enabled,
synchronizes with the Yee half step. Increasing the field degree or
reducing the smallest element can require additional DG steps per host
update.

Monitoring on either side
=========================

A DG-owned NTFF surface measures the polynomial fields in the tetrahedra.
A Yee-owned NTFF surface outside the patch measures the field after it has
crossed the coupling interface. An exterior Yee Ramahi (Kirchhoff surface
integral representation) monitor therefore includes propagation and
interface errors in the far-field comparison. Put the complete sampling
surface in one homogeneous region and inside the exterior PML's inner
edge. Use the same phase origin, frequencies and angular cuts when
comparing the two placements.

For a direct patch the mesh and settings are in ``/dgtd``. A native feed
writes ``/dgtd/eigenmode_ports/port1``, and the example's cut is in
``/dgtd/ntff/box/frequency/ff/far_field/cut``. For a patch inside an HSG
the parent group is ``/subgrids/<HSG id>/dgtd``. Yee-owned monitors write
their usual host outputs. The attributes ``yee_host``, ``interface_flux``,
``interface_time`` and ``mesh_sha256`` identify the configuration.

records a second radiating example with an exterior Yee monitor.

Testing of the Yee-DGTD interface is ongoing.

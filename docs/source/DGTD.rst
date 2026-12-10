***********************
Standalone DGTD domains
***********************

A ``DGTDDomain`` advances Maxwell's equations on a tetrahedral mesh. Use it
when the antenna, feed and surrounding medium should all share the same
geometry model. For a Yee exterior, see :doc:`DGTD_subgrid`. The field
approximation and numerical flux are derived in :doc:`DGTD_theory`.

A first example with a coax-fed monopole
========================================

The example radiates from a 12 mm pin above a finite circular ground plane.
The coaxial bore opens through the ground. Its reference plane lies 6 mm
below the opening, where the feed still has a uniform cross section. The
script measures reflection from 3 to 6 GHz and writes a principal-plane
radiation pattern at three frequencies. Lengths passed to gprMax are in
metres. The ``point`` helper accepts drawing dimensions in millimetres.

.. literalinclude:: ../../examples/antennas/dgtd_monopole.py
   :language: python
   :start-at: import numpy

Download :download:`the Python example <../../examples/antennas/dgtd_monopole.py>`
or run ``python -m examples.antennas.dgtd_monopole`` from the repository root.
It writes ``monopole.h5`` using Cython/OpenMP. Add ``gpu=[0]`` to ``g.run`` to
use the first CUDA device. Gmsh builds the same tetrahedra for both backends.

.. figure:: ../../images_shared/dgtd_coax_monopole_mesh.png
   :alt: Axial sections of the straight coax mesh and the finite-ground monopole mesh. Orange segments mark the reference planes.

   Sections through the simulated meshes. In the left panel the annulus
   carries the wave between two reference planes. In the right panel the
   annulus opens at the ground disk and the mesh continues into the radiation
   region. The white conductors contain no field elements.

Materials
=========

The built-in ``free_space`` and ``pec`` materials specify the complete example.
To specify a dielectric, give it a material ID and use that ID on the solid.
For a dielectric-filled variant of the example, add the following declaration
before the cylinder calls in ``add_monopole``. Replace the third cylinder
call with the one shown here, then add the inner pin as before.

.. code-block:: python

   region.add(g.Material(id="feed_fill", er=2.1, mr=1, se=0, sm=0))
   # At the bore step, after the housing and ground disk:
   cylinder(4.6, -14, 0, "feed_fill")

The feed now has a lower wave speed and a different characteristic
impedance. The plots below use the original vacuum bore. For a lossy
dielectric away from the modal port and the PML, supply electric
conductivity in S/m. For example, a substrate might use
``g.Material(id="substrate", er=4.4, mr=1, se=0.005, sm=0)``.

The bulk update accepts isotropic, nondispersive media with positive
permittivity and permeability and finite nonnegative electric and magnetic
conductivities. A ``MaterialFromDatabase`` entry must resolve to a supported
bulk law. For a thick conductor, assign a registered ``SurfaceImpedance`` ID
to its solid. The surface law can have frequency-dependent memory. This is
distinct from dispersion throughout a volume. See :doc:`impedance_surfaces`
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
========

Give the domain its rectangular bounds before adding native geometry.
Coordinates are global and may be negative. Gmsh partitions intersecting
objects into conformal volumes in declaration order. At an overlap the
last volume supplies the material. In the example the third cylinder opens
the bore through both metal parts, and the fourth restores the inner pin.

.. list-table:: Geometry accepted by a DG region
   :header-rows: 1
   :widths: 32 68

   * - Objects
     - DG representation
   * - ``Box``, ``Cylinder``, ``Cone``, ``Sphere``, ``Ellipsoid``
     - Solid regions with a single material ID. A PEC, PMC or surface-impedance solid leaves an opaque boundary around the excluded volume.
   * - ``CylindricalSector``, ``Triangle``
     - A finite thickness gives a volume. A zero thickness gives a sheet to which a PEC, PMC or impedance boundary can be assigned.
   * - ``Plate``
     - A rectangular sheet with independent traces on its two sides.
   * - ``ThinWire``, ``Helix``
     - ``ThinWire`` resolves its physical radius as a PEC cylinder. ``Helix`` sweeps a circular wire of the specified material around its axis.
   * - ``GmshGeometry``
     - An external ``.geo`` model or a labelled ``.msh`` mesh. Physical volumes select materials. Physical surfaces select wall or interface laws. ``length_scale=1e-3`` converts a model drawn in millimetres to metres.

Keep the ordered solids together on the DG region, or together at scene
level in a standalone run. For imported CAD, use ``GmshGeometry`` as the
geometry source and supply any material or boundary name mappings there.

For a separate planar antenna model, a dielectric block and a PEC patch
can share the same top face. With ``substrate`` declared as above, the
following dimensions give the block a thickness of 1.6 mm. Gmsh meshes
the dielectric volume and fits the triangular faces to the patch edges.

.. code-block:: python

   region.add(g.Box(p1=(0.030, 0.030, 0.040), p2=(0.062, 0.062, 0.0416),
                    material_id="substrate"))
   region.add(g.Plate(p1=(0.034, 0.036, 0.0416), p2=(0.058, 0.056, 0.0416),
                      material_id="pec"))

For an existing CAD model, the equivalent declaration on a fresh region
could be as follows. The names on the left are physical groups in the
Gmsh file. The names on the right belong to gprMax.

.. code-block:: python

   region.add(g.GmshGeometry("patch.geo", length_scale=1e-3,
                             materials={"board": "substrate"},
                             boundaries={"metal": "pec"}))

Feed
====

``EigenmodeBand`` declares the analysis band and requested frequencies.
``EigenmodePort`` defines the aperture and its positive direction into the
device. ``EigenmodeExcitation`` associates one incident channel with the
waveform. The numerical TEM port solves for the potential on the triangles
of a homogeneous, lossless, two-conductor aperture. The surrounding walls
and end cap are PEC. The aperture rectangle encloses both conductor rims.
The estimated first higher-mode cutoff bounds the single-mode response.

Two lengths locate the termination. The 5 mm ``pml_backing`` absorbs waves in
the shielded extension. The 2 mm ``launch_offset`` separates the source sheet
from the plane where voltage and current are measured. Keep enough straight
guide behind that plane for both lengths. Native CAD inserts the two planes
before meshing. An imported mesh must already contain the cuts. Use RK4 for
this port. The existing rectangular-guide declaration supports the fundamental
TE10 mode. ``VoltageSource`` and ``TransmissionLine`` describe lumped terminals.
For a mesh-convergence study, give a lumped terminal a named physical gap
volume so that its dimensions stay fixed during refinement.

The port in the first example launches toward the antenna along +z. The
band lists the requested samples, and the 4.5 GHz Ricker pulse supplies
their excitation. The aperture extends just beyond the outer conductor's
4.6 mm bore radius so that the selection includes every rim triangle.

.. literalinclude:: ../../examples/antennas/dgtd_monopole.py
   :language: python
   :start-at: frequencies = tuple
   :end-at: EigenmodeExcitation(
   :dedent: 4

For an antenna with a short feed gap, a 50 Ω lumped line can replace the
coaxial port. The example below assumes an imported physical volume named
``feed_gap`` with its terminals normal to :math:`z`, and a waveform named
``pulse``. In this case the voltage and current refer to that gap.

.. code-block:: python

   region.add(g.TransmissionLine(p1=(0.040, 0.040, 0.0308), polarisation="z",
                                 resistance=50.0, waveform_id="pulse", gap="feed_gap"))

Absorbing boundaries
====================

The exterior PML occupies the outer 9 mm of the mesh on all six sides. A
six-entry ``thickness_m`` specifies different depths in the order
:math:`x_-,y_-,z_-,x_+,y_+,z_+`. The first example uses a 60 mm box, so a
9 mm layer leaves a physical region extending 21 mm on each side of the
antenna origin.

.. code-block:: python

   domain.add(g.PMLThickness(thickness_m=0.009))

To give the top layer a depth of 12 mm in a different model, replace the
scalar with ``(0.009, 0.009, 0.009, 0.009, 0.009, 0.012)`` and check the
clearance from the sampling surface. Specifying metres keeps the absorber
depth fixed when refining the mesh. The numerical port's axial backing PML
occupies a separate part of the model inside the shield.

Far field
=========

Place the closed ``NTFFSurface`` in a homogeneous, lossless region between
the antenna and the exterior absorber. The monopole's box has a half-width
of 18 mm, leaving 3 mm to the inner PML edge.
``NTFFFrequencyTransform`` samples the surface fields. ``NTFFFarField``
specifies angular cuts and field components. Here :math:`\phi=0^\circ` and
:math:`\theta` runs from the positive to the negative antenna axis.

.. literalinclude:: ../../examples/antennas/dgtd_monopole.py
   :language: python
   :start-at: region.add(g.NTFFSurface
   :end-at: outputs=("directivity_dbi", "Etheta", "Ephi")
   :dedent: 4

To request a second cut at :math:`\phi=90^\circ` from the same surface
transform, add a second far-field object with its own ID. Both cuts then
use the same phase origin and frequency samples.

.. code-block:: python

   theta = np.arange(0, 181, 5)
   region.add(g.NTFFFarField(id="cut_yz", transform_id="ff", theta=theta,
                             phi=np.full(theta.shape, 90.0), outputs=("Etheta", "Ephi")))

Mesh generation
===============

``DGTDMesh`` sets element size in physical space. At the design frequency the
bulk target is the local phase wavelength divided by the preset count.
The smaller adjacent target controls refinement at material jumps.
Conducting walls also refine the mesh. Curvature and a graded transition
determine how quickly the elements can grow away from these features.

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
``.msh``. A native or ``.geo`` model can be inspected before solving by passing
``geometry_only=True`` to ``g.run``.

For a refinement study, replace the mesh declaration in the first example
with the one below. It limits the target near material jumps and walls
to 1 mm while allowing the bulk target to follow the local wavelength.

.. code-block:: python

   region.add(g.DGTDMesh(preset="fine", max_frequency=7e9, boundary_size=0.001))

Solve
=====

``DGTDSolver`` controls the field degree and time integration. The default
is P2 with five-stage RK4. The ten nodes of each quadratic tetrahedron
carry all six field components. Choose P1 through P4 with, for example,
``domain.add(g.DGTDSolver(field_order=3))``. Changing degree leaves the mesh
target fixed. To test geometric convergence, refine the mesh around the
aperture and conductor surfaces at fixed degree. To test field convergence,
reuse the same mesh and vary the degree.

The following call runs the first example on CUDA with its default P2
solver. On CPU, omit ``gpu=[0]`` and set ``cpu_precision="double"``. To try
P3 on the same mesh, add ``domain.add(g.DGTDSolver(field_order=3))``
inside ``make_scene`` before returning the scene.

.. code-block:: python

   from examples.antennas.dgtd_monopole import make_scene

   g.run(scenes=[make_scene()], outputfile="monopole_cuda",
         gpu=[0], gpu_precision="double")

Inspect the output
==================

Read the complex power waves at valid frequencies before converting them to
decibels. The following code also reads the two polarizations of the far
field and combines them into a normalized pattern for each frequency.

.. code-block:: python

   import h5py
   import numpy as np

   with h5py.File("monopole.h5") as out:
       mesh = out["dgtd"]
       print(mesh.attrs["order"], mesh.attrs["tetrahedra"], mesh.attrs["mesh_sha256"])
       port = out["eigenmode_ports/port1"]
       freq = port["frequency"][:]
       keep = port["power_wave_valid_S"][0, :].astype(bool) & (freq >= 3e9) & (freq <= 6e9)
       s11 = port["S"][0, :][keep]
       print(np.column_stack((freq[keep] / 1e9, 20 * np.log10(abs(s11)))))
       transform = out["ntff/box/frequency/ff"]
       cut = transform["far_field/cut"]
       theta = cut["theta"][:]
       field = np.hypot(abs(cut["fields/Etheta"][:]), abs(cut["fields/Ephi"][:]))
       pattern = field / field.max(axis=1, keepdims=True)

The printed reflection uses the numerical port impedance. The comparison
below renormalizes both DG feed results to 49.94 Ω. COMSOL uses the same
exposed PEC geometry, vacuum and reference plane, a coaxial lumped port,
a spherical radiation PML and quadratic frequency-domain Nédélec elements.
Across seven frequencies the largest standalone difference in reflection
magnitude is 0.24 dB. The relative :math:`L^2` differences in normalized
cut amplitude are 0.23%, 1.05% and 2.08% at 3, 4.5 and 6 GHz. Each pattern
is normalized to its own cut maximum.

and :download:`COMSOL model source <../../testing/dgtd/comsol_coax_monopole/CoaxMonopole.java>`.

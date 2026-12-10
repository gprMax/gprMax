***********************
Standalone DGTD domains
***********************

Finite-difference time-domain (FDTD) and discontinuous Galerkin time-domain
(DGTD) both launch a waveform and advance Maxwell's equations in time. You
can measure the reflected pulse at an antenna feed and obtain a frequency
response from a single broadband run with either method. The first choice
is how to represent the antenna in space.
For constructor arguments, units and defaults, see :ref:`dgtd-api-reference`.

Choosing between FDTD and DGTD
==============================

Consider a round coaxial cable. In a **Yee FDTD model**, you choose the
Cartesian cell sizes with ``Discretisation``. When gprMax builds the model,
it maps each cylinder onto that existing lattice and assigns materials to
the field-update locations. The electric and magnetic components occupy
staggered positions. A straight wall aligned with the grid is easy to
resolve. A round conductor has a stepped outline. Smaller cells reduce
those steps. Dielectric averaging can improve the representation of a
dielectric interface on the lattice.

In a **native DGTD model**, you give the same cylinders physical radii
and materials. Gmsh first cuts the bore through the conductor and divides
the geometry into material regions. It then fills the field regions with
tetrahedra whose triangular faces follow the boundaries. This is what
*geometry first* means here. The tetrahedra have flat faces, so a circle
still needs enough facets around its circumference. Inside each
tetrahedron, a polynomial describes how the field varies. Neighboring
elements exchange tangential field information through their shared face,
an operation called a *numerical flux*. See :doc:`DGTD_theory` for the
equations and :doc:`gprmodelling` for the Yee update.

.. list-table:: Choosing a discretization for an antenna
   :header-rows: 1
   :widths: 22 39 39

   * - Model feature
     - Yee FDTD
     - Native DGTD
   * - Large air region or grid-aligned layers
     - A regular stencil gives inexpensive updates and predictable memory access.
     - Each tetrahedron carries several field samples and requires face updates. This extra work matters in a simple exterior.
   * - Curved metal, narrow feed or oblique wall
     - A fine Cartesian spacing may be needed across much of the grid, or a local Yee subgrid can be introduced.
     - The mesh can fit the wall and refine locally at the feed. Generating a good tetrahedral mesh adds setup time.
   * - Time step and accuracy
     - Cell spacing limits the stable step. Refine the grid to test the effect of staircasing and propagation error.
     - Small or thin tetrahedra can limit the step for the whole domain. Refine the surface mesh to resolve curvature. Raise the field order to resolve variation within each element.

For a grid-aligned problem with established Yee sources and materials,
FDTD is a natural starting point. Use standalone DGTD when fitting the
geometry is important throughout the device. If only the antenna needs a
fitted mesh and a large exterior can stay Cartesian, see :doc:`DGTD_subgrid`.
The :download:`PEC sphere comparison <../../testing/dgtd/pec_sphere/comparison.csv>`
gives a measured trade-off. The 0.75 mm Yee grid took 5.58 s of stepping
with 10.37% angular scattering error. A P2 DG mesh with an 8 mm bulk
size cap took 16.19 s with 2.74% error in the same CUDA study. These
errors compare the angular radar cross section with the analytical Mie
solution across 2–5 GHz for a 16 mm radius perfectly conducting sphere.

A first example with a coax-fed monopole
========================================

The example models a coaxial feed passing through a metal ground disk.
Its centre conductor extends 12 mm above the disk to form the monopole.
The two outputs are the reflection at the feed from 3 to 6 GHz and the
radiation pattern at 3, 4.5 and 6 GHz.

Run these commands from a checkout of this branch in your gprMax Python
environment. The first command installs the DGTD extra, including the
Gmsh Python module. The second runs the example on the CPU.

.. code-block:: console

   python -m pip install -e ".[dgtd]"
   python -m examples.antennas.dgtd_monopole

The output is ``monopole.h5`` in the working directory. To see the mesh
before running the time steps, use the mesh preview in :ref:`dgtd-first-mesh`.
The complete script is also available as a
:download:`Python file <../../examples/antennas/dgtd_monopole.py>`.

Read the script from ``make_scene()``. It sets the recording time and the
outer box. ``add_monopole(domain)`` puts the conductors, source, measuring
surface and mesh settings into that box. Finally, ``g.run`` builds the
mesh and advances the fields. Within ``add_monopole``, ``region`` is the
domain passed in. All gprMax coordinates are in metres. The helper
``point(x, y, z)`` accepts drawing coordinates in millimetres measured
from the centre of the ground disk and translates them into global metres.

.. literalinclude:: ../../examples/antennas/dgtd_monopole.py
   :language: python
   :start-at: import numpy

To inspect this run, go to :ref:`dgtd-read-monopole`. To build your own
model, first define the materials. Draw each solid or sheet and assign
its material by ID. Add the feed, the absorbing layers and the surfaces
where you want to record fields. With those features in place,
``DGTDMesh`` sets the element sizes and ``g.run`` calls Gmsh to mesh the
geometry before the time integration begins. The sections below follow
that sequence, using the monopole as the worked example.

.. figure:: ../../images_shared/dgtd_coax_monopole_mesh.png
   :alt: Axial sections of the straight coax mesh and the finite-ground monopole mesh. Orange segments mark the reference planes.

   Sections through the simulated meshes. In the left panel the annulus
   carries the wave between two reference planes. In the right panel the
   annulus opens at the ground disk and the mesh continues into the radiation
   region. The white conductors contain no field elements.

Materials
=========

The first step is to define the materials used by the geometry. DGTD uses
the same ``g.Material`` command as Yee FDTD. Its ``id`` names a set of
electromagnetic properties. A geometry object refers to that name through
``material_id``. The monopole uses two built-in IDs, ``free_space`` for
the bore and surrounding air and ``pec`` for the conductors, so the
original script can use both names directly.

For a dielectric-filled coax, declare the filling on the DG region before
adding the cylinders in ``add_monopole``. This example defines a lossless
material with relative permittivity 2.1.

.. code-block:: python

   region.add(g.Material(id="feed_fill", er=2.1, mr=1, se=0, sm=0))

Then replace the vacuum bore cylinder, the third cylinder in the original
script, with the following object. Keep the centre pin as the fourth
cylinder. Gmsh meshes the annulus between the pin and housing, and the
solver uses the properties of ``feed_fill`` in those tetrahedra. At the
PEC faces it enforces zero tangential electric field.

.. code-block:: python

   region.add(g.Cylinder(p1=point(0, 0, -14), p2=point(0, 0, 0),
                         r=4.6e-3, material_id="feed_fill"))

The feed now has a lower wave speed and a different characteristic
impedance. The plots below use the original vacuum bore. For a lossy
dielectric away from the modal port and the PML, supply electric
conductivity in S/m. For example, a substrate might use
``g.Material(id="substrate", er=4.4, mr=1, se=0.005, sm=0)``.

In a ``Material`` declaration, ``er`` and ``mr`` are relative permittivity
and permeability. ``se`` and ``sm`` are electric and magnetic conductivity.
The bulk update accepts isotropic, nondispersive media with positive
permittivity and permeability and finite nonnegative electric and magnetic
conductivities. A ``MaterialFromDatabase`` entry must resolve to a supported
bulk law. To include conductor loss without resolving the skin depth,
assign a registered ``SurfaceImpedance`` ID to an opaque conductor.
This relates the tangential electric and magnetic fields at the metal
surface. Its response can vary with frequency. See :doc:`impedance_surfaces`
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

With the material IDs available, add the antenna parts to the
``DGTDDomain``. Its corners ``p1`` and ``p2`` give the physical extent
of the antenna, surrounding air and absorber in global coordinates, which
may be negative. Each part has a physical shape and a material ID. Where
two solids overlap, the later solid supplies the material in the overlap.
The monopole uses this rule to form its coaxial feed in four operations.

#. Make a solid metal feed housing with a 7 mm outer radius.
#. Add a wider metal disk to its upper end.
#. Overwrite the centre of both pieces with a 4.6 mm radius vacuum bore,
   leaving the bottom of the housing closed.
#. Fill the centre of the bore with a 2 mm radius metal pin that projects
   above the disk. The annular space between pin and housing carries the wave.

.. figure:: ../../testing/dgtd/pec_sphere/meshes.png
   :alt: The same conducting sphere represented by three Yee grids and by three fitted DG surface meshes.

   The same geometry decision is visible on a sphere. The top row shows
   sections through occupied Yee cells. The bottom row shows the triangular
   surface of the excluded metal volume. Smaller facets resolve the curvature
   more closely while the DG field order stays at P2.

.. list-table:: Geometry accepted by a DG region
   :header-rows: 1
   :widths: 32 68

   * - Objects
     - DG representation
   * - ``Box``, ``Cylinder``, ``Cone``, ``Sphere``, ``Ellipsoid``
     - Solid regions with a single material ID. PEC, perfect magnetic conductor (PMC) and surface-impedance solids leave opaque boundaries around excluded volumes.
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

Suppose the complete Gmsh model is drawn in millimetres with the feed
centre at its local origin. To place that feed at (30, 40, 20) mm in the
simulation, import the geometry on a fresh region as follows. The names
on the left are Gmsh physical groups. Those on the right belong to gprMax.

.. code-block:: python

   region.add(g.GmshGeometry("patch.geo", length_scale=1e-3,
                             origin=(0.030, 0.040, 0.020),
                             materials={"board": "substrate"},
                             boundaries={"metal": "pec"}))

For example, the CAD point (−5, 0, 2) mm now lies at (25, 40, 22) mm.
Supply port, source and monitor positions in that global frame. The file
describes the whole meshed region, including the surrounding field volume.
If you give the region explicit corners, gprMax checks them against the
placed mesh. The same placement applies to an imported ``.msh``.

Feed
====

Once the coax geometry is defined, add an ``EigenmodePort`` across its
uniform bore, 6 mm below the ground disk. This cross section is the
**port reference plane**. The excitation launches a wave toward the
antenna. The port projects the electric and magnetic fields at that plane to
separate the incident and reflected waves. The reflected amplitude divided
by the incident amplitude gives :math:`S_{11}`.

The fundamental wave in this feed has electric and magnetic fields
transverse to the cable axis, hence its name **TEM**. The eigenmode port
finds this mode from Maxwell's equations on the meshed cross-section.
For this two-conductor feed it also integrates the electric field from the
pin to the shield. That voltage and the modal power give the characteristic
impedance of the line in ohms.

Two lengths locate the termination. The 5 mm ``pml_backing`` absorbs waves in
the shielded extension. The 2 mm ``launch_offset`` separates the source sheet
from the plane where the modal amplitudes are measured. Keep enough straight
guide behind that plane for both lengths. Native CAD inserts the two planes
before meshing. An imported mesh must already contain the cuts. Use RK4 for
this port. The existing rectangular-guide declaration supports the fundamental
TE10 mode. ``VoltageSource`` and ``TransmissionLine`` describe lumped terminals.
For a mesh-convergence study, give a lumped terminal a named physical gap
volume so that its dimensions stay fixed during refinement.

Read the following declarations in order. ``EigenmodeBand`` lists the
frequencies for analysis. ``EigenmodePort`` selects the triangles and points
toward the antenna along +z. Its aperture extends just beyond the 4.6 mm
bore radius to include every rim triangle. ``Waveform`` supplies the
broadband 4.5 GHz Ricker pulse. ``EigenmodeExcitation`` drives mode 1 of
port 1 with that pulse.

.. literalinclude:: ../../examples/antennas/dgtd_monopole.py
   :language: python
   :start-at: frequencies = tuple
   :end-at: EigenmodeExcitation(
   :dedent: 4

The band in the script extends to 18 GHz, while the explicit frequency
list asks for the seven samples used in the 3–6 GHz comparison. The
mesh is sized for that comparison. To study a higher band, select the
new frequencies, cover them with the source and mesh, and check that the
port still reports a valid single mode.

.. _dgtd-eigenmode-port:

The eigenmode port
------------------

For a coaxial line, rectangular guide or feed with several propagating
modes, use ``EigenmodePort`` with a backing PML. The port solves
Maxwell's equations on the triangles cut by the reference plane. Each triangle
inherits the permittivity, permeability and electric and magnetic conductivities
of the adjoining volume. Use a straight, PEC-enclosed feed with the same cross
section and material distribution extending through the backing PML.

For example, a WR-90 guide has a 22.86 mm by 10.16 mm bore. For a straight
guide along +z with its reference plane at 30 mm, the following declarations
measure the first two modes and launch the second. The 15–16 GHz band is above
the first two modal cutoffs in an air-filled guide. The backing extends toward
smaller z. Set the DG mesh size to resolve the transverse field variation as
well as propagation in the guide.

.. code-block:: python

   region.add(g.EigenmodeBand(id="guide", fmin=15e9, fmax=16e9, points=5))
   region.add(g.EigenmodePort(port=1, direction="+", modes=(1, 2),
                              p1=(0, 0, 0.030), p2=(0.02286, 0.01016, 0.030),
                              pml_backing=0.018, launch_offset=0.004))
   region.add(g.EigenmodeExcitation(port=1, mode=2, waveform="auto"))

At the lowest frequency mode 1 has the largest real part of the squared
propagation constant. The solver follows the field overlap as frequency
increases. At a repeated eigenvalue it chooses a reproducible basis for the
whole group. Individual polarizations within an exactly degenerate group are a
basis convention. For weak overlap the tracker inserts intermediate frequency
solves. Complex fields drive both electric and magnetic sheet currents through
in-phase and quadrature waveforms. An undriven port uses the same backing PML.

The HDF5 arrays under ``eigenmode_ports/port1`` have one row per requested
mode and one column per frequency. In the example, ``S[0]`` measures reflection
from incident mode 2 into mode 1, and ``S[1]`` measures reflection into mode 2.
Excite one port and one mode per run to build successive network columns.
Read ``beta_rad_per_m`` for phase and attenuation, ``tracking_overlap`` for
branch continuity, and ``coefficient_valid_S`` before interpreting a complex
ratio. Use ``power_wave_valid_S`` when interpreting its squared magnitude as a
power fraction.
The ``mode_impedance`` array reports the transverse field impedance in ohms.
For a two-conductor TEM mode, ``line_impedance`` gives the circuit impedance
used to renormalize coaxial reflection to a specified reference such as 50 Ω.

For an antenna with a short feed gap, a 50 Ω lumped line can replace the
coaxial port. The example below assumes an imported physical volume named
``feed_gap`` with its terminals normal to :math:`z`, and a waveform named
``pulse``. In this case the voltage and current refer to that gap.

.. code-block:: python

   region.add(g.TransmissionLine(p1=(0.040, 0.040, 0.0308), polarisation="z",
                                 resistance=50.0, waveform_id="pulse", gap="feed_gap"))

.. _dgtd-scattered-plane-wave:

Plane-wave excitation for scattering
====================================

For a radar cross section (RCS) calculation, illuminate the object with
a plane wave. The standalone PEC sphere example uses
``g.ScatteredRickerPlaneWave`` as its only excitation. The wave travels
in the positive :math:`x` direction, with its electric field along
:math:`z` and a peak amplitude of 1 V/m. These directions and the Ricker
pulse shape are fixed. Set ``frequency`` to the pulse's peak spectral
frequency in hertz. The pulse reaches its time-domain peak at ``origin``
(in metres) at time ``delay`` (in seconds).

In the example the sphere is centred at (81, 81, 81) mm. After adding
its geometry to ``region``, add the source and a vacuum PML on all six
sides. The source uses RK4, the default time integrator, and supports
PEC objects and lossless, nonmagnetic dielectrics in vacuum. If you adapt
an antenna model for this calculation, remove its ports and their drives.

.. code-block:: python

   region.add(g.ScatteredRickerPlaneWave(frequency=3.5e9,
                                         origin=(0.081, 0.081, 0.081),
                                         delay=0.55e-9))
   region.add(g.PMLThickness(thickness_m=0.015))

The solver advances the **scattered** electric and magnetic fields.
To measure them, attach an ``NTFFSurface`` to the DG domain, enclosing
the sphere and lying entirely in the vacuum before the PML. Record
:math:`E_\theta` and :math:`E_\phi` with the frequency transform and
far-field monitor described below. To obtain absolute RCS, multiply the
sum of their squared far-field magnitudes by :math:`4\pi` and divide by
the squared magnitude of the incident pulse spectrum at each frequency,
as in :ref:`dgtd-mie-reference`.
This formulation gives the scattered field in a single run.

From the repository root, the following command runs the P2 sphere case
on CUDA with an 8 mm bulk mesh cap. It writes ``runs/pec_sphere/dg_8mm.h5``.
The :download:`DGTD sphere driver <../../testing/dgtd/pec_sphere/run_dgtd.py>` sets
up the source and geometry. The :download:`sampling code <../../testing/dgtd/pec_sphere/sampling.py>`
defines both observation planes and computes the RCS in square metres.
For a DGTD subgrid inside a Yee host, see :ref:`dgtd-subgrid-plane-wave`.

.. code-block:: console

   python testing/dgtd/pec_sphere/run_dgtd.py --size-mm 8 --gpu 0

Absorbing boundaries
====================

The next declaration sets the outer boundary of the radiation problem.
Add ``PMLThickness`` to the standalone domain to place a **perfectly
matched layer** (PML) around its exterior. Outgoing waves lose amplitude
as they cross the layer. Its thickness is part of the box dimensions
specified by ``DGTDDomain``.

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

Before meshing, add an ``NTFFSurface`` around the monopole to record
the fields needed for its radiation pattern. During the run, the
near-to-far-field (NTFF) transform samples electric and magnetic fields
on this closed surface. From those samples it computes the far field at
the requested frequencies and angles.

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

Preview the first example from the repository root. The command writes a
Gmsh mesh without advancing any fields.

.. code-block:: console

   python -c "import gprMax as g; from examples.antennas.dgtd_monopole import make_scene; g.run(scenes=[make_scene()], geometry_only=True, outputfile='monopole_preview')"

Open ``monopole_preview.dgtd.msh`` in Gmsh and take a section through the
feed axis. Look for a continuous ring of vacuum elements around the pin at
the port and an opening into the air above the disk, as in the monopole
mesh figure. A closed opening or a missing ring indicates a geometry or
material assignment to fix before solving.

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

For the first run you can leave out the ``DGTDSolver`` declaration. The
defaults are P2, a quadratic field within each tetrahedron, and RK4, a
fourth-order Runge–Kutta method for advancing the fields in time.
Each component has ten field values per tetrahedron at P2. Choose P1
through P4 with, for example,
``domain.add(g.DGTDSolver(field_order=3))``. Changing degree leaves the mesh
target fixed. To test geometric convergence, refine the mesh around the
aperture and conductor surfaces at fixed degree. To test field convergence,
reuse the same mesh and vary the degree.

The following call runs the first example on CUDA with its default P2
solver. Use the CUDA installation described in :doc:`accelerators` with
the ``dgtd`` extra. On CPU, omit ``gpu=[0]`` and set ``cpu_precision="double"``. To try
P3 on the same mesh, add ``domain.add(g.DGTDSolver(field_order=3))``
inside ``make_scene`` before returning the scene.

.. code-block:: python

   from examples.antennas.dgtd_monopole import make_scene

   g.run(scenes=[make_scene()], outputfile="monopole_cuda",
         gpu=[0], gpu_precision="double")

.. _dgtd-read-monopole:

Inspect the output
==================

The run writes the port response and radiation cuts to ``monopole.h5``.
For reflection, read the complex :math:`S_{11}` at frequencies where the port
has a propagating mode and enough incident signal for a meaningful ratio.
The port stores this check in ``power_wave_valid_S``. For radiation, read
the two polarization components, combine their magnitudes and scale each
angular cut to its own peak.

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
       cut_freq = transform["frequencies"][:]
       cut = transform["far_field/cut"]
       theta = cut["theta"][:]
       field = np.hypot(abs(cut["fields/Etheta"][:]), abs(cut["fields/Ephi"][:]))
       pattern = field / field.max(axis=1, keepdims=True)

For the supplied settings you should see P2, seven valid reflection
samples and a ``pattern`` array of shape ``(3, 37)``. At 6 GHz the
standalone reference run gives about −8.0 dB at its native port impedance.
That corresponds to roughly 16% of the incident power returning to the
feed, since the reflected power fraction is :math:`|S_{11}|^2`. The rest
of the incident power enters the device.

If a requested frequency is missing, inspect its validity flag, the incident
pulse spectrum and the modal propagation constant in ``beta_rad_per_m``.
An evanescent mode or weak incident signal can invalidate a power ratio.

To view the pattern from the arrays above, plot one curve per frequency.
Zero dB marks the strongest direction of each cut. This plot compares
pattern shape. Absolute gain requires a power normalization.

.. code-block:: python

   import matplotlib.pyplot as plt

   for f, amplitude in zip(cut_freq, pattern):
       plt.plot(theta, 20 * np.log10(np.maximum(amplitude, 1e-6)), label=f"{f/1e9:g} GHz")
   plt.xlabel("Polar angle from +z (degrees)")
   plt.ylabel("Normalized field magnitude (dB)")
   plt.ylim(-40, 1)
   plt.legend()
   plt.show()

The printed reflection uses the numerical port impedance. The comparison
below uses a common 49.94 Ω reference for all three solvers. COMSOL uses
quadratic frequency-domain Nédélec elements and a coaxial lumped port.
gprMax FDTD maps the same conductor dimensions to a 0.5 mm Yee grid.
Across seven frequencies, the largest differences from COMSOL in
:math:`|S_{11}|` expressed in dB are 4.46 dB for FDTD and 0.15 dB for
DGTD. Each radiation cut is normalized to its own maximum. At 3, 4.5
and 6 GHz the relative :math:`L^2` errors in linear cut amplitude are
14.50%, 27.36% and 9.54% for FDTD and 0.23%, 1.05% and 2.08% for DGTD.

.. figure:: ../../testing/dgtd/coaxial_monopole/monopole.png
   :alt: Feed reflection and normalized monopole patterns from COMSOL, gprMax FDTD and gprMax DGTD.

   Reflection at the feed and total electric-field magnitude in the
   :math:`\phi=0^\circ` plane. The S-parameter panel includes all seven
   solved COMSOL frequencies.

Inspect the :download:`complex reflection samples <../../testing/dgtd/coaxial_monopole/monopole_s11.csv>`,
:download:`angular samples <../../testing/dgtd/coaxial_monopole/monopole_patterns.csv>`
and :download:`exported COMSOL reflection and field samples <../../testing/dgtd/coaxial_monopole/comsol_monopole_cut.csv>`.

A microstrip patch antenna on a finite substrate
=================================================

The :download:`microstrip model <../../testing/dgtd/microstrip_patch/antenna.py>`
adds a lossy dielectric substrate between a finite PEC ground plane and a
rectangular PEC radiator. A coaxial probe connects to the radiator through
the substrate. COMSOL and gprMax DGTD build the antenna from the same
:download:`solid dimensions <../../testing/dgtd/microstrip_patch/geometry.json>`.
gprMax FDTD maps those dimensions to a 0.5 mm Yee grid. The feed
cross-sections show how the three solvers represent the circular bore.
Run either gprMax solver from the repository root.

.. code-block:: console

   python testing/dgtd/microstrip_patch/run_dgtd.py --gpu 0
   python testing/dgtd/microstrip_patch/run_fdtd.py --gpu 0

.. figure:: ../../testing/dgtd/microstrip_patch/mesh.png
   :alt: Antenna plan and the COMSOL, gprMax FDTD and gprMax DGTD port cross-sections.

   The feed lies at the cross in the top view. The circles in the three
   port views mark the specified radii of the pin and shield bore.

.. figure:: ../../testing/dgtd/microstrip_patch/reflection.png
   :alt: Input reflection for COMSOL, gprMax FDTD and gprMax DGTD across 3 to 5.5 GHz.

   The solvers report reflection at the same feed plane and 50 Ω
   reference impedance. The lowest sampled reflection is −29.43 dB at
   3.675 GHz in COMSOL, −20.93 dB at 3.700 GHz in gprMax FDTD and
   −26.28 dB at 3.725 GHz in gprMax DGTD.

.. figure:: ../../testing/dgtd/microstrip_patch/patterns.png
   :alt: Principal-plane radiation patterns from all three solvers at three frequencies.

   Total far-field magnitude in the xz and yz planes. Each pair of cuts
   shares a normalization at a given frequency. At 3.75 GHz the relative
   :math:`L^2` difference from COMSOL over both cuts is 1.88% for gprMax
   FDTD and 0.52% for gprMax DGTD. The
   :download:`angular samples <../../testing/dgtd/microstrip_patch/patterns.csv>`
   contain eleven frequencies. The
   :download:`complex reflection samples <../../testing/dgtd/microstrip_patch/s11.csv>`
   include the finer sweep around resonance.

.. _dgtd-api-reference:

DGTD Python API reference
=========================

Use these tables when writing a standalone domain or a DGTD subgrid. Coordinates and lengths are in metres unless an argument specifies CAD units. Add each declaration to its owning region with ``region.add(...)``. Source positions, port planes and measuring surfaces share the global coordinate system.

DGTDDomain
----------

Add one ``g.DGTDDomain(...)`` to the scene to use DGTD throughout the simulation.

.. list-table::
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``p1``, ``p2``
     - Both ``None``
     - Lower and upper three-component corners of the entire domain, including PML. Native solids require both. For an imported mesh, omit both to use its extent or supply both to check it after placement. Negative coordinates are valid.
   * - ``id``
     - ``"dgtd"``
     - Nonempty region name without path separators.

SubGridDGTD
-----------

Add ``g.SubGridDGTD(...)`` to a Yee scene or a ``SubGridHSG``. The enclosing host supplies the grid spacing and exterior absorber. See :doc:`DGTD_subgrid` for interface placement.

.. list-table::
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``p1``, ``p2``
     - Both ``None``
     - Lower and upper corners in global metres, including on a nested host. Supply both for native solids. Imported mesh bounds can be inferred. Coupling faces must meet the host lattice.
   * - ``id``
     - ``"dgtd"``
     - Nonempty region name without path separators.
   * - ``interface_flux``
     - ``"alternating"``
     - ``"alternating"`` returns the DG magnetic trace. ``"characteristic"`` adds damping of the tangential electric-field mismatch.
   * - ``interface_time``
     - ``"held"``
     - ``"held"`` uses the exterior circulation during the DG update. ``"symmetric"`` splits the exterior update equally before and after it. Both interface arguments are keyword-only.

GmshGeometry
------------

Import the complete field volume from CAD or a saved mesh. Use ``global_point = origin + length_scale * cad_point`` for each node. Geometry-only previews retain the file’s local coordinates and CAD units. Reimport a preview with the same scale and origin to reproduce its placement. HDF5 vertices are already in global metres.

.. list-table::
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``path``
     - Required
     - Path to a ``.geo`` model with physical groups or a ``.msh`` file containing labelled linear tetrahedra and boundary triangles.
   * - ``materials``
     - ``{}``
     - Mapping from physical volume names to gprMax material IDs. An unmapped name is its own material ID.
   * - ``boundaries``
     - ``{}``
     - Mapping from physical surface names to wall or interface IDs, such as ``pec``, ``pmc``, ``yee``, ``interface`` or a declared surface-impedance ID.
   * - ``length_scale``
     - ``1.0``
     - Positive metres per CAD unit. Use ``1e-3`` for a drawing in millimetres.
   * - ``origin``
     - ``(0, 0, 0)``
     - Three finite global coordinates in metres. They locate the file’s local zero, which may lie anywhere relative to the mesh.

DGTDMesh
--------

Use this command for native solids or a ``.geo`` file. A ``.msh`` file already supplies the discretization. Preset sizes stay fixed when you change the field order.

.. list-table::
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``preset``
     - ``"normal"``
     - In increasing resolution: ``extremely_coarse``, ``extra_coarse``, ``coarser``, ``coarse``, ``normal``, ``fine``, ``finer``, ``extra_fine``, ``extremely_fine``. ``very_coarse`` and ``very_fine`` are aliases for the corresponding ``extra_`` presets.
   * - ``max_frequency``
     - Inferred
     - Highest frequency to resolve, in Hz. By default gprMax takes the maximum of available eigenmode-band limits, NTFF frequencies and four times the characteristic frequency of eligible waveforms. Set it explicitly when the model supplies none of these.
   * - ``elements_per_wavelength``
     - Preset
     - Positive target number of bulk edges per material phase wavelength.
   * - ``interface_factor``
     - Preset
     - Multiplier in (0, 1] applied to the smaller adjacent bulk size at a material jump or wall.
   * - ``growth_rate``
     - Preset
     - Size-transition control, at least 1. Values closer to 1 extend the fine mesh farther from a boundary.
   * - ``curvature_points``
     - Preset
     - Integer of at least 3 giving the requested number of points per circle.
   * - ``min_size``, ``max_size``
     - Both ``None``
     - Positive lower and upper limits on the size target in metres. Geometry can still force shorter edges.
   * - ``boundary_size``
     - ``None``
     - Positive upper size target in metres at material jumps and walls.
   * - ``match_yee``
     - ``False``
     - Boolean for a subgrid. Mesh each rectangular coupling face with triangles fitted to the owning Yee cells.

DGTDSolver
----------

Add this command when changing the polynomial representation, time update or backend.

.. list-table::
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``field_order``
     - ``2``
     - Integer 1–4. P2 uses a quadratic field in each tetrahedron.
   * - ``time_integrator``
     - ``"rk4"``
     - ``"rk4"``, ``"ab3"`` (uniform) or ``"lts-ab3"`` (two rates). Use RK4 for a PML-backed eigenmode port, a hard voltage constraint or the standalone scattered plane wave. Coupled native drives also require RK4.
   * - ``courant``
     - Integrator-dependent
     - Fraction of the DG stability estimate, in (0, 1]. Defaults to 0.75 for RK4 and 0.25 for either AB3 method.
   * - ``backend``
     - ``"auto"``
     - Use the backend selected by ``g.run``. Explicit choices ``"cython"`` (alias ``"cpu"``) and ``"cuda"`` must agree with the run device.

ScatteredRickerPlaneWave
------------------------

Standalone scattering source for PEC and lossless nonmagnetic dielectric targets in vacuum. It prescribes a unit-amplitude pulse travelling along +x, polarized along z. Use RK4 and a vacuum PML on all six sides.

.. list-table::
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``frequency``
     - Required
     - Positive Ricker peak spectral frequency in Hz.
   * - ``origin``
     - Required
     - Global (x, y, z) reference point in metres for the incident pulse.
   * - ``delay``
     - Required
     - Positive time in seconds when the incident pulse peaks at that point.

EigenmodePort
-------------

Use a straight PEC-enclosed feed with a conformal reference plane. Supplying ``pml_backing`` selects the numerical eigenmode port. The rectangular end-face option used in the horn example instead uses the analytical fundamental TE10 mode.

.. list-table::
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``port``
     - Required
     - Unique positive integer port number.
   * - ``p1``, ``p2``
     - Required
     - Opposite corners of the axis-aligned port aperture in global metres. One coordinate is equal at both corners.
   * - ``direction``
     - Required
     - ``"+"`` or ``"-"`` along the aperture-normal coordinate, pointing into the device.
   * - ``modes``
     - Required
     - Positive integer N for modes 1 through N, or an increasing tuple of distinct mode indices. For the analytical end face use ``(1,)``.
   * - ``pml_backing``
     - Optional
     - Positive axial PML thickness in metres behind the numerical port. Provide enough straight guide for the launch offset and absorbing layer.
   * - ``launch_offset``
     - ``0.4 * pml_backing``
     - Nonnegative separation in metres from the reference plane toward the backing, for the numerical port.
   * - ``anchors``
     - ``"auto"``
     - Numerical port: optional additional tracking frequencies in Hz within the band. The analytical end face accepts one matching frequency.
   * - ``tracking_config``
     - ``None``
     - Optional numerical tracking controls: ``residual_tolerance``, ``extra_candidates``, ``cluster_gap``, ``tracking_overlap``, ``max_depth``, ``min_relative_step`` and ``max_solves``.
   * - ``tracking``, ``verification``
     - Automatic / fast
     - For the numerical port keep automatic tracking and fast verification. The implementation chooses the polarization basis at degeneracies.

EigenmodeBand
-------------

Declare one band for the native eigenmode ports on a region.

.. list-table::
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``id``
     - Required
     - Nonempty band name without whitespace.
   * - ``fmin``, ``fmax``, ``points``
     - Required
     - Positive frequency limits in Hz and the number of samples. The highest frequency must be below Nyquist.
   * - ``frequencies``
     - Optional
     - Additional DFT frequencies in Hz within the band.
   * - ``spectral_threshold``
     - ``1e-3``
     - Spectral threshold between zero and one for excitation bandwidth checks.
   * - ``transition``
     - ``"auto"``
     - Automatic or positive transition width in Hz for the generated pulse.

EigenmodeExcitation
-------------------

One driven channel yields one S-matrix column. Simultaneously driven DG ports use a common base waveform.

.. list-table::
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``port``, ``mode``
     - Required
     - Port number and one of the modes requested on that port.
   * - ``waveform``
     - ``"auto"``
     - Use the band-generated pulse or name a ``Waveform`` on this region.
   * - ``power``, ``amplitude``
     - Unit drive
     - Supply one of positive power in watts or a nonzero modal amplitude. With neither supplied the power setting is 1 W.
   * - ``phase_deg``, ``delay_s``
     - Both ``0``
     - Drive phase in degrees and time delay in seconds.

VoltageSource
-------------

The DG terminal measures voltage from the average axial electric field over its physical gap.

.. list-table::
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``p1``, ``polarisation``
     - Required
     - Point inside the gap in global metres and electric-field direction (``x``, ``y`` or ``z``).
   * - ``waveform_id``
     - Required
     - ID of a waveform declared for the region.
   * - ``gap``
     - ``None``
     - Physical volume name in the Gmsh mesh. The named volume defines the gap average. With no name the tetrahedron containing ``p1`` defines it.
   * - ``start``, ``stop``
     - Both ``None``
     - Optional drive interval in seconds. Supply both, with ``0 <= start < stop``.
   * - ``resistance``
     - Required
     - Series resistance in ohms. Zero imposes a hard voltage constraint and requires RK4.
   * - ``id``
     - Automatic
     - Optional output port ID.
   * - ``reference_impedance``
     - ``50`` Ω for a hard source
     - Positive reporting impedance for a zero-resistance source. A finite-resistance source uses its series resistance.
   * - ``spectrum_limit``
     - ``10``
     - Resolution threshold in elements per wavelength for reporting the spectrum, or ``"nyquist"``.

TransmissionLine
----------------

The DG line loads the gap with a matched semi-infinite line and records its incident and total voltage and current.

.. list-table::
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``p1``, ``polarisation``
     - Required
     - Point inside the gap in global metres and electric-field direction (``x``, ``y`` or ``z``).
   * - ``waveform_id``
     - Required
     - ID of a waveform declared for the region.
   * - ``gap``
     - ``None``
     - Physical volume name in the Gmsh mesh. The named volume defines the gap average. With no name the tetrahedron containing ``p1`` defines it.
   * - ``start``, ``stop``
     - Both ``None``
     - Optional drive interval in seconds. Supply both, with ``0 <= start < stop``.
   * - ``resistance``
     - Required
     - Positive characteristic resistance in ohms.

PMLThickness
------------

For a standalone DGTD domain this declares Cartesian UPML inside the meshed box. A coupled model uses the host’s exterior PML.

.. list-table::
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``thickness_m``
     - One thickness form required
     - Physical thickness in metres, scalar or six values in (x−, y−, z−, x+, y+, z+) order. Use zero for a side without absorption.
   * - ``thickness``
     - Alternative to ``thickness_m``
     - Nonnegative integer or six integers in the same order. On a standalone DG mesh each count represents the median tetrahedral edge length.

PMLProps
--------

Existing scripts can specify the standalone absorber with this count-based command. Use ``PMLThickness(thickness_m=...)`` to keep physical thickness fixed during mesh refinement.

.. list-table::
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``thickness``
     - Optional
     - One nonnegative integer count shared by all six sides.
   * - ``x0``, ``y0``, ``z0``, ``xmax``, ``ymax``, ``zmax``
     - Alternative to ``thickness``
     - Supply all six counts to set the sides independently.
   * - ``formulation``
     - ``None``
     - Leave unset for the native Cartesian UPML.

Material
--------

A bulk DG region accepts a scalar, nondispersive material law. The arguments retain their FDTD names.

.. list-table::
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``id``
     - Required
     - Material name used by geometry or an imported volume mapping.
   * - ``er``, ``mr``
     - Required
     - Positive relative permittivity and permeability.
   * - ``se``, ``sm``
     - Required
     - Finite nonnegative electric conductivity (S/m) and magnetic conductivity (Ω/m).

MaterialFromDatabase
--------------------

Use a database entry whose resolved bulk properties satisfy the DG material law above.

.. list-table::
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``database``, ``material``
     - Required
     - Database name or local database path and the material entry key.
   * - ``id``
     - Entry name
     - Optional local material ID used for geometry assignments.

SurfaceImpedance
----------------

Assign the law to an opaque conductor or sheet by its ID. Imported meshes apply the same law through the physical surface mapping. See :doc:`impedance_surfaces` for the fitting options.

.. list-table::
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``id``
     - Required
     - Boundary-law identifier.
   * - ``resistance``, ``preset``, ``conductivity``
     - Supply one
     - Constant surface resistance in ohms, a metal preset such as ``"copper"``, or bulk conductivity in S/m for a fitted metal law.
   * - ``fit_frequency_range``
     - For a metal fit
     - Pair of positive frequencies in Hz covering the operating band.
   * - ``fit_order``, ``fit_tolerance``, ``plot_fit``
     - ``"auto"`` / ``0.002`` / ``False``
     - Order and error tolerance for the rational fit, and a boolean to plot it.

Native geometry objects
-----------------------

These constructors use the same physical dimensions as their FDTD counterparts. DGTD builds their boundaries in Gmsh and assigns a single ``material_id`` to each part. All coordinates and radii below are in metres. Add overlapping solids in construction order; later solids take precedence. The argument lists below describe the native DG geometry inputs.

.. list-table::
   :header-rows: 1
   :widths: 24 46 30

   * - Object
     - Arguments
     - Interpretation
   * - ``Box``
     - ``p1``, ``p2``, ``material_id``
     - Opposite corners.
   * - ``Cylinder``
     - ``p1``, ``p2``, ``r``, ``material_id``
     - End centres and radius.
   * - ``Cone``
     - ``p1``, ``p2``, ``r1``, ``r2``, ``material_id``
     - End centres and end radii.
   * - ``Sphere``
     - ``p1``, ``r``, ``material_id``
     - Centre and radius.
   * - ``Ellipsoid``
     - ``p1``, ``xr``, ``yr``, ``zr``, ``material_id``
     - Centre and three semiaxes.
   * - ``CylindricalSector``
     - ``normal``, ``ctr1``, ``ctr2``, ``extent1``, ``extent2``, ``r``, ``start``, ``end``, ``material_id``
     - Axis, transverse centre, axial limits, radius, starting angle and angular sweep in degrees.
   * - ``Helix``
     - ``p1``, ``p2``, ``coil_radius``, ``wire_radius``, ``pitch``, ``turns``, ``handedness``, ``material_id``
     - Axis direction from p1 to p2. Handedness is ``"r"`` or ``"l"``.
   * - ``ThinWire``
     - ``p1``, ``p2``, ``radius``
     - PEC cylinder with a resolved physical radius.
   * - ``Plate``
     - ``p1``, ``p2``, ``material_id``
     - Opposite corners of an axis-aligned sheet.
   * - ``Triangle``
     - ``p1``, ``p2``, ``p3``, ``thickness``, ``material_id``
     - Three corners and extrusion thickness. Zero thickness gives a sheet.

NTFFSurface
-----------

Collect equivalent currents on an axis-aligned box cutting through the tetrahedra. Use a homogeneous, lossless exterior and enclose all material contrasts for a closed surface.

.. list-table::
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``p1``, ``p2``, ``id``
     - Required
     - Lower and upper corners in global metres and the surface name.
   * - ``origin``
     - Box centre
     - Global reference point in metres for far-field phase.
   * - ``omit_faces``
     - Empty
     - Face names to exclude from the integral, chosen from ``x0``, ``xmax``, ``y0``, ``ymax``, ``z0`` and ``zmax``.

NTFFFrequencyTransform
----------------------

Accumulate the DG traces at the requested frequencies.

.. list-table::
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``surface_id``, ``id``
     - Required
     - Existing surface name and unique transform name.
   * - ``frequencies``
     - Required
     - Distinct frequency samples in Hz between zero and Nyquist.
   * - ``window``
     - ``"rectangular"``
     - Time window for the transform. Port-normalized gain and efficiency require a rectangular window.
   * - ``save_surface_dft``
     - ``True``
     - Store quadrature points, normals, weights and transformed electric and magnetic surface currents.
   * - ``plane_wave_index``
     - ``None``
     - Leave unset for native DGTD. For absolute scattering cross section, use the incident-spectrum normalization in :ref:`dgtd-scattered-plane-wave`.

NTFFFarField
------------

Sample the complex far field at paired observation angles.

.. list-table::
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``theta``, ``phi``
     - Required
     - Polar angle from +z (0–180°) and azimuth from +x toward +y. Supply scalars or broadcastable arrays in degrees.
   * - ``transform_id``, ``id``
     - Required / automatic
     - Transform name and optional name for the output.
   * - ``outputs``
     - ``Etheta``, ``Ephi``
     - Sequence of field components or derived quantities such as ``directivity_dbi`` or ``realized_gain_dbi``. Gain and efficiency require ``NTFFAntennaPorts``.

NTFFFarFieldArray
-----------------

Sample a product grid of polar angles and azimuths. This is an array of observation directions.

.. list-table::
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``theta_start``, ``theta_stop``, ``theta_step``
     - Required
     - First and last polar angles (degrees) and positive increment.
   * - ``phi_start``, ``phi_stop``, ``phi_step``
     - Required
     - First and last azimuths (degrees) and positive increment.
   * - ``transform_id``, ``id``, ``outputs``
     - As for ``NTFFFarField``
     - Transform name, optional output name and quantities to record.

NTFFAntennaPorts
----------------

Use incident and accepted power from the region’s ports to normalize antenna gain and efficiency.

.. list-table::
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``transform_id``
     - Required
     - Name of a rectangular-window frequency transform.
   * - ``port_ids``
     - Required
     - Distinct local output IDs of the antenna ports, e.g. ``('port1',)``. Each transform frequency must be sampled at every associated eigenmode port.

DGTDRegionSpec
--------------

Lower-level specification for code that constructs a DG region directly. The domain and subgrid builders assemble this object from the declarations above.

.. list-table::
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``geometry``
     - Required
     - Path to the labelled ``.geo`` or ``.msh``. Native builders supply ``None`` and a ``solid_cad`` description.
   * - ``materials``, ``boundaries``
     - Empty mappings
     - Physical group mappings as for ``GmshGeometry``.
   * - ``length_scale``, ``origin``
     - ``1.0`` / ``(0, 0, 0)``
     - Metres per CAD unit and global position of the file origin. Native solids already use global metres.
   * - ``bounds``, ``solid_cad``
     - Both ``None``
     - Optional pair of global corners for checking the mesh and optional native CAD description generated by the region builder.
   * - ``order``, ``time_integrator``, ``courant``
     - ``2`` / ``"rk4"`` / inferred
     - Polynomial order, stepping method and stability factor as for ``DGTDSolver``.
   * - ``mesh_sizing``, ``match_yee``
     - ``None`` / ``False``
     - Optional ``DGTDMeshSizing`` object for CAD and flag for host-matched triangulation.
   * - ``interface_flux``, ``interface_time``
     - ``"alternating"`` / ``"held"``
     - Coupling choices as for ``SubGridDGTD``.

DGTDMeshSizing
--------------

Lower-level sizing parameters for ``DGTDRegionSpec``. For a named resolution preset in a model script, use ``DGTDMesh``.

.. list-table::
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``max_frequency``
     - Required
     - Positive design frequency in Hz.
   * - ``elements_per_wavelength``
     - ``10 / order``
     - Positive target number of elements per phase wavelength.
   * - ``interface_factor``, ``growth_rate``, ``curvature_points``
     - ``0.6`` / ``1.4`` / ``24``
     - Interface refinement, size transition and minimum points per circle as for ``DGTDMesh``.
   * - ``min_size``, ``max_size``, ``boundary_size``
     - All ``None``
     - Optional positive size limits in metres as for ``DGTDMesh``.
   * - ``preset``
     - ``None``
     - Preset label recorded with the resolved sizing values. ``DGTDMesh`` resolves the preset into numerical values.

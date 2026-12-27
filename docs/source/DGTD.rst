***********************
Standalone DGTD domains
***********************

Finite-difference time-domain (FDTD) and discontinuous Galerkin time-domain
(DGTD) both launch a waveform and advance Maxwell's equations in time. You
can measure the reflected pulse at an antenna feed and obtain a frequency
response from a single broadband run with either method. The first choice
is how to represent the antenna in space.
For constructor arguments, units and defaults, see :ref:`dgtd-api-reference`.
For an invariant domain with a triangular mesh, see :doc:`DGTD_2D`.
To switch a shared FDTD scene to DGTD, see :doc:`solver_api`.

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
*geometry first* means here. A quadratic or cubic geometry map lets the
edges of each triangle follow the circular cross section. Inside each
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
     - Small or thin tetrahedra can limit the step for the whole domain. Set the geometry order to fit the wall and the field order to resolve variation within each element.

For a grid-aligned problem with established Yee sources and materials,
FDTD is a natural starting point. Use standalone DGTD when fitting the
geometry is important throughout the device. If only the antenna needs a
fitted mesh and a large exterior can stay Cartesian, see :doc:`DGTD_subgrid`.
For measured solve times and scattering errors for FDTD, standalone DGTD
and a coupled subgrid, see :ref:`solver-sphere-comparison`. The older
:download:`sphere data <../../testing/dgtd/pec_sphere/results/comparison.csv>`
used linear geometry and earlier standalone solver settings.
For the effect of changing field and geometry orders within DGTD, see
:ref:`dgtd-sphere-orders`.

A first example with a coax-fed monopole
========================================

The example models a coaxial feed passing through a metal ground disk.
Its centre conductor extends 12 mm above the disk to form the monopole.
The two outputs are the reflection at the feed from 3 to 6 GHz and the
radiation pattern at 3, 4.5 and 6 GHz. Run the baseline first, then
:ref:`refine the mesh <dgtd-monopole-refinement>` and check how much
the reflection changes.

The :ref:`standard installation <installation-pypi>` includes Gmsh for
DGTD meshing on x86-64 Linux and Windows and on Intel and Apple Silicon
Macs. With gprMax installed, copy the examples into a new workspace
and run the baseline on the CPU.

.. code-block:: console

   python -m gprMax.examples copy monopole-work
   cd monopole-work
   python -m examples.antennas.dgtd_monopole

For a source checkout, install with ``python -m pip install -e .`` from the
repository root and run just the last command there. You can also
:download:`download dgtd_monopole.py <../../examples/antennas/dgtd_monopole.py>`
and run ``python dgtd_monopole.py`` in its directory. Either command writes
``monopole.h5`` to the working directory. To see the mesh before running
the time steps, use the mesh preview in :ref:`dgtd-first-mesh`.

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

.. _dgtd-monopole-refinement:

Refining the monopole mesh
--------------------------

Keep ``monopole.h5`` as a reference. Build a fresh copy of the scene
and add ``DGTDMeshRefinement`` before calling ``g.run``. This keeps the
same feed, coarse mesh preset, P2 fields and 1.2 ns recording window.
Run both snippets in the directory containing ``monopole.h5``, either
``monopole-work`` or the repository root. If you downloaded only the
example file, use ``from dgtd_monopole import make_scene`` instead.

.. code-block:: python

   import gprMax as g
   from examples.antennas.dgtd_monopole import make_scene

   scene = make_scene()
   scene.add(g.DGTDMeshRefinement(
       fraction=0.01, max_passes=1, max_work_ratio=2.0,
   ))
   g.run(scenes=[scene], outputfile="monopole_refined")

These are the defaults for one pass. A short P1 simulation ranks the
tetrahedra by the RMS divergence of the magnetic field, excluding the PML
and the auxiliary matched guide from the ranking. The top 1% guide local
sizing in Gmsh. With ``max_work_ratio=2.0``, the solver rejects a mesh
that more than doubles the element count, the number of fine steps per
second of simulated time or the estimated work. The final simulation
starts with zero fields. A geometry-only preview skips the pilot.

To run on the first CUDA device, add ``gpu=[0]`` to ``g.run`` in both
the baseline and refined runs.

Check the decision and compare the reflection at 6 GHz on both meshes.
The port stores additional frequencies for mode tracking, so select the
frequency by value and check the validity flags.

.. code-block:: python

   import h5py
   import numpy as np

   for name in ("monopole", "monopole_refined"):
       with h5py.File(name + ".h5", "r") as out:
           mesh = out["dgtd"]
           if "mesh_refinement" in mesh:
               trial = mesh["mesh_refinement/pass_1"]
               print("Pass 1", trial.attrs["reason"])
               if trial.attrs["accepted"]:
                   print("Marked", len(trial["marked_centers"]), "of", trial.attrs["eligible"])
                   print("Local target in metres", trial["targets"][0, 3])
           port = out["eigenmode_ports/port1"]
           i = np.flatnonzero(np.isclose(port["frequency"][:], 6e9)).item()
           if not (port["power_wave_valid_S"][0, i]
                   and port["coefficient_valid_S"][0, i]):
               raise ValueError(f"Invalid reflection at 6 GHz in {name}")
           s11_db = 20 * np.log10(abs(port["S"][0, i]))
           print(name, mesh.attrs["physical_tetrahedra"], out.attrs["Iterations"],
                 f"{s11_db:.3f} dB")

On an NVIDIA TITAN RTX with Gmsh 4.15.2, the pilot marked 22 of
2,132 eligible tetrahedra and set a 2 mm local size on nearby conductor
surfaces. The solver accepted this mesh. Both runs used 12,240 additional
tetrahedra in the matched guide.

.. list-table:: Matched monopole over 1.2 ns
   :header-rows: 1

   * - Mesh
     - Physical tetrahedra
     - Output samples
     - Stepping time
     - :math:`S_{11}` at 6 GHz
   * - Baseline
     - 19,665
     - 14,911
     - 285.20 s
     - −8.156 dB
   * - One pass
     - 19,759
     - 17,738
     - 326.18 s
     - −8.155 dB

Only 94 physical tetrahedra were added, but the smaller stable time
step required 19% more samples. The pilot and remeshing took another
18.74 s. Across all seven frequencies from 3 to 6 GHz, the largest
change in reflection magnitude was 0.0011 dB. This measures sensitivity
to one refinement pass. Check the radiation pattern separately if it
determines your design.

Increase ``fraction`` to mark more of the pilot mesh or set ``target_size``
in metres to control the local size. Increase ``max_passes`` to repeat
the procedure. If a candidate exceeds ``max_work_ratio``, the solver
keeps the last accepted mesh. The ratio limits estimated work, so time
the complete run including the pilot when comparing costs. See
:ref:`dgtd-mesh-refinement` for the indicators and per-pass diagnostics.

.. _dgtd-terminal-progress:

Reading the terminal output
---------------------------

Pass ``log_level=20`` to ``g.run`` for a summary of each model. Check the
physical bounds in metres, element count, geometry order, field order
and field degrees of freedom after meshing. A matched port may add
elements in its auxiliary guide.
The summary separates those elements from the physical domain. For a
study, the header identifies the active case and reports mesh reuse.

The standalone progress bar counts output samples, including the initial
fields at time zero. With local time stepping, one output interval can
contain several integration steps. The terminal shows the number of fine
steps per output interval and the maximum number over the requested run.
For example, an element with stride
``x4`` advances every four integration steps. The terminal lists how many
elements use each stride. In a coupled simulation the progress bar counts
Yee steps. Each DGTD region reports its own substeps per Yee half step.

When ``Convergence`` ends the run early, the bar closes at the completed
sample count. The summary compares that count with the requested window
and reports the last relative energy and change in the complex DFT.
The ``/dgtd/convergence`` group stores the check history. The
``time_loop_seconds`` attribute on ``/dgtd`` measures stepping time
separately from meshing and file output.

Use ``hide_progress_bars=True`` to keep the log without a live bar.
At log levels above 20, use ``show_progress_bars=True`` to request the
bar independently. Geometry previews and internal refinement pilots
have no transient bar. In a distributed solve only rank zero displays it.

.. _dgtd-domain-metal:

Running on Apple Silicon
------------------------

From the repository root, install the Metal extra and run the standalone
horn example on the Apple GPU.

.. code-block:: console

   python -m pip install -e ".[metal]"
   python -m examples.features.subgrids.dgtd_horn --metal --output horn_metal

To run the monopole above, pass ``metal=True`` to ``g.run``.
Leave ``DGTDSolver(backend="auto")`` at its default or set ``backend="metal"``.

.. code-block:: python

   import gprMax as g
   from examples.antennas.dgtd_monopole import make_scene

   g.run(scenes=[make_scene()], outputfile="monopole_metal", metal=True)

Metal advances the DGTD fields in single precision with RK4, AB3 or
LTS-AB3. It supports P1 through P4 on straight and curved tetrahedra,
including dispersive materials, impedance walls, Cartesian PML, plane
waves, lumped terminals, rational networks and modal waveguide ports.
The GPU also computes refinement indicators, snapshot interpolation,
field energy, modal spectra and near-to-far-field integrals.

The CPU handles geometry, Gmsh meshing, port eigenmode construction,
waveform generation, final port and study calculations and HDF5 output.
Metal sums the modal spectra and radiation integrals in blocks. The CPU
combines those blocks in double precision to limit rounding error.
Check ``backend="Metal"`` and ``field_precision="single"`` in the
``/dgtd`` group of the output file. For a double-precision comparison,
run the same mesh on CPU or CUDA with the default DGTD precision.
See :ref:`dgtd-subgrid-metal` for a DG region inside a Yee grid.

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
dielectric, supply electric
conductivity in S/m. For example, a substrate might use
``g.Material(id="substrate", er=4.4, mr=1, se=0.005, sm=0)``.

In a ``Material`` declaration, ``er`` and ``mr`` are relative permittivity
and permeability. ``se`` and ``sm`` are electric and magnetic conductivity.
Use positive high-frequency permittivity and permeability and finite,
nonnegative conductivities. To give a dielectric a frequency-dependent
permittivity, attach poles to its material ID. For example, this Debye
material has relative permittivity 2.2 at high frequency and 3.4 at
zero frequency. Its relaxation time is 40 ps.

.. code-block:: python

   region.add(g.Material(id="laminate_xy", er=2.2, mr=1, se=0.002, sm=0))
   region.add(g.AddDebyeDispersion(poles=1, er_delta=[1.2], tau=[40e-12],
                                   material_ids=["laminate_xy"]))
   region.add(g.Material(id="laminate_z", er=3.0, mr=1, se=0, sm=0))
   region.add(g.Box(p1=(0.011, 0.011, 0.021), p2=(0.021, 0.021, 0.022),
                    material_ids=["laminate_xy", "laminate_xy", "laminate_z"]))

The three entries in ``material_ids`` specify the diagonal material laws
along the global x, y and z axes. In this box the in-plane electric field
drives a Debye polarization, and the normal electric field sees a constant
relative permittivity of 3.0. Use ``material_id="laminate_xy"`` for an
isotropic block with the same dispersive response along all axes. An
imported Gmsh volume accepts the same assignment, for example
``materials={"board": ("laminate_xy", "laminate_xy", "laminate_z")}``.
``AddLorentzDispersion`` and ``AddDrudeDispersion`` use the same material
IDs and pole parameters as in FDTD. The eigenmode port evaluates the
three material components at each mode-solve frequency.

To include conductor loss without resolving the skin depth,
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

.. figure:: ../../testing/dgtd/pec_sphere/figures/meshes.png
   :alt: The same conducting sphere represented by three Yee grids and by three fitted DG surface meshes.

   The same geometry decision is visible on a sphere. The top row shows
   sections through occupied Yee cells. The bottom row shows the triangular
   surface of the excluded metal volume. The panels show the effect of
   changing the surface resolution with the DG field order fixed at P2.
   This archived sweep used linear geometry. For scattering errors with
   curved elements, see :ref:`solver-sphere-comparison`.

.. list-table:: Geometry accepted by a DG region
   :header-rows: 1
   :widths: 32 68

   * - Objects
     - DG representation
   * - ``Box``, ``Cylinder``, ``Cone``, ``Sphere``, ``Ellipsoid``
     - Solid regions with one material ID or three directional IDs. PEC, perfect magnetic conductor (PMC) and surface-impedance solids leave opaque boundaries around excluded volumes.
   * - ``CylindricalSector``, ``Triangle``
     - A finite thickness gives a volume. A zero thickness gives a sheet to which a PEC, PMC or impedance boundary can be assigned.
   * - ``Plate``
     - A rectangular sheet with independent traces on its two sides.
   * - ``ThinWire``, ``Helix``
     - ``ThinWire`` resolves its physical radius as a PEC cylinder. ``Helix`` sweeps a circular wire of the specified material around its axis.
   * - ``GmshGeometry``
     - An external ``.geo`` model or a labelled ``.msh`` mesh. Physical volumes select materials. Physical surfaces select wall or interface laws. ``length_scale=1e-3`` converts a model drawn in millimetres to metres.
   * - ``STEPGeometry``
     - A placed ``.step`` or ``.stp`` assembly with material assignments. Mesh the solid model or cut a planar section. See :doc:`dgtd_step`.

Keep the ordered solids together on the DG region, or together at scene
level in a standalone run. Choose one external geometry source per region.
For a STEP import, native solids can supply the background material.
For Gmsh inputs, include all geometry in the external model.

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

Choose the feed according to where you want to measure reflection. A
short antenna gap gives one voltage and one current. A cross section of
coax or waveguide can carry several modes, each with its own incident
and reflected waves. Moving the reference from the gap to a plane in
the feed line also includes propagation along the intervening line.

.. list-table::
   :header-rows: 1
   :widths: 30 42 28

   * - Feed method
     - Use it when
     - Reference
   * - :ref:`Transmission-line port <dgtd-line-feed>`
     - You know the line impedance and incident pulse.
     - Antenna gap
   * - :ref:`Voltage source <dgtd-voltage-feed>`
     - You know the generator voltage and series resistance, or want to prescribe the gap voltage.
     - Antenna gap
   * - :ref:`Network terminal <dgtd-network-feed>`
     - A circuit drives or terminates the gap.
     - Circuit connection
   * - :ref:`Eigenmode port <dgtd-eigenmode-port>`
     - You model the feed geometry and need the fields or scattering amplitudes of individual modes.
     - Guide cross section

Add the feed to the ``DGTDDomain`` or ``SubGridDGTD`` that contains
it. The examples below call that region ``region``. The HDF5 paths below start
at the file root for a standalone run and at ``/dgtd`` for
a subgrid. For illumination from outside the antenna, see
:ref:`dgtd-scattered-plane-wave`.

The first three methods use the same gap definition. Suppose an imported
mesh labels the air between two conductors ``feed_gap``. The point in the example
lies inside the gap. The conductors face each other along :math:`z`.
Define the waveform once, then choose one of the three gap feeds.

.. code-block:: python

   gap = dict(p1=(0.040, 0.040, 0.0308), polarisation="z", gap="feed_gap")
   region.add(g.Waveform(id="pulse", wave_type="ricker", amp=1, freq=4.5e9))

DGTD computes :math:`V=-L\langle E_z\rangle` from the gap length
:math:`L` along the polarization axis and the volume average of the field.
If you omit ``gap``, the tetrahedron containing ``p1`` defines both the
length and the average. Use a named volume to keep the physical feed
dimensions fixed when refining the mesh.

.. _dgtd-line-feed:

Transmission-line port
----------------------

Use ``TransmissionLine`` to connect a matched, semi-infinite line
directly to the gap. The waveform gives the incident voltage
:math:`V^+` at the gap. The positive ``resistance`` sets the
characteristic impedance :math:`Z_0` in ohms.

.. code-block:: python

   region.add(g.TransmissionLine(**gap, resistance=50, waveform_id="pulse"))

The reflected voltage is :math:`V^-=V-V^+`. The current into the antenna
is :math:`I=(2V^+-V)/Z_0`. For example, a matched 50 Ω load returns no
wave, so the gap voltage equals the incident pulse.

The first line writes ``Vinc``, ``Iinc``, ``Vtotal`` and ``Itotal``
under ``tls/tl1``. To read its reflection spectrum from an open HDF5
file ``out`` for a standalone run, select the frequencies with adequate
incident signal and mesh resolution.

.. code-block:: python

   line = out["tls/tl1"]
   valid = line["valid_S11"][:].astype(bool)
   frequency = line["frequency"][:][valid]
   s11 = line["S11"][:][valid]

For a subgrid, use ``out["dgtd/tls/tl1"]``. Inspect ``source_valid``
and ``mesh_valid`` separately to see why a frequency was excluded.

Magnetic frill on a PEC wall
----------------------------

For a monopole extending from a PEC plane in the positive axial direction,
use ``MagneticFrillSource`` on a standalone 3D RK4 or AB3 domain.
The following feed sits on the bottom face at z = 0, in air.

.. code-block:: python

   base = (0.015, 0.015, 0)
   region.add(g.ThinWire(p1=base, p2=(0.015, 0.015, 0.016), radius=0.002))
   region.add(g.MagneticFrillSource(
       p1=base, polarisation="z", waveform_id="pulse", zcoax=50
   ))

The wire or axial PEC cylinder sets inner radius :math:`a`. The model
assumes the coax has the same uniform lossless dielectric as the aperture.
It uses :math:`b = a \exp(2\pi Z_0 / \eta)` for the outer radius, where
:math:`\eta` is the intrinsic impedance of that dielectric. The whole
annulus must lie on the fitted PEC wall. The magnetic load uses the
azimuthal field to measure current, with voltage :math:`2 V^+ - Z_0 I`.
Each wall triangle sampled by the aperture uses a centered PEC flux.
The drive itself covers only the annulus. Refine the antenna mesh to
check convergence of the feed current.
Inspect ``frills/frill1`` for both radii, the line traces and S11.
Use ``frill1`` as the port ID for power normalization.

.. _dgtd-voltage-feed:

Voltage source
--------------

Use ``VoltageSource`` when the specified waveform is the generator’s
open-circuit voltage :math:`V_g`. With a positive series resistance
:math:`R`, the current into the antenna is :math:`I=(V_g-V)/R`.

.. code-block:: python

   region.add(g.VoltageSource(**gap, resistance=50, waveform_id="pulse", id="feed"))

A 1 V generator with 50 Ω series resistance delivers 0.5 V to a matched
50 Ω load. To reproduce the preceding line drive with this source, double
the waveform amplitude and set :math:`R=Z_0`. This factor of two matters
when comparing absolute fields from the two feeds.

Set ``resistance=0`` to impose the gap voltage during the drive interval.
For this hard source, ``reference_impedance`` sets the wave decomposition
for reporting :math:`S_{11}` and defaults to 50 Ω. A finite-resistance
source uses its series resistance. Read ``Vgenerator``, ``Vtotal``,
``Itotal``, ``Zin`` and ``S11`` under ``ports/feed``. Apply ``valid_S11``
to the reflection spectrum. For a hard source, use ``time_current`` for
the current samples if the run ends before a final current evaluation.

.. _dgtd-network-feed:

Network terminal
----------------

Use ``NetworkTerminal`` for a frequency-dependent feed or load. In this
example the antenna sees a 50 Ω resistor in parallel with a 1 pF
capacitor. ``RationalNetwork`` defines the admittance and
``NetworkTerminal`` connects it to the gap.

.. code-block:: python

   region.add(g.RationalNetwork(id="rc", conductance=1 / 50, capacitance=1e-12))
   region.add(g.NetworkTerminal(**gap, network_id="rc", id="feed"))
   region.add(g.NetworkExcitation(terminal_id="feed", waveform_id="pulse"))
   region.add(g.NetworkPort(terminal_id="feed", reference_impedance=50))

Omit ``NetworkExcitation`` to leave a passive termination on a second
feed. Include ``NetworkPort`` to record voltage, current and spectra
under ``ports/feed``. Its ``reference_impedance`` sets the reporting
reference. The resistor and capacitor in ``RationalNetwork`` determine
the physical load. ``Inetwork`` is positive into the circuit. The solver
uses the opposite current direction for ``Zin`` and the wave amplitudes
at the antenna. Check ``valid_S11`` before plotting reflection.

.. _dgtd-eigenmode-port:

Eigenmode port
--------------

Use ``EigenmodePort`` when the feed itself is part of the geometry.
The port solves Maxwell's equations on the triangles of a uniform cross
section and projects the time-domain electric and magnetic fields onto
the resulting modes. For a single driven mode, the reflected amplitude
in that mode divided by its incident amplitude gives :math:`S_{11}`.
For large apertures, see :doc:`dgtd_cuda_modes` for the optional CUDA
mode solver and its memory requirements.

Coaxial feed in the monopole example
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The worked monopole uses a reference plane 6 mm below the ground disk.
The fundamental coaxial mode is transverse electromagnetic (TEM). Both
fields lie in the cross section. Integrating the electric field from pin
to shield gives the voltage. The voltage and modal power determine the
characteristic impedance of the line.

The following excerpt uses the monopole script’s ``point`` helper and
its own waveform. ``EigenmodeBand`` specifies the analysis frequencies.
The aperture extends just beyond the 4.6 mm bore radius to include every
rim triangle. ``direction="+"`` points along :math:`+z` toward the
antenna. ``EigenmodeExcitation`` launches mode 1 of port 1.

.. literalinclude:: ../../examples/antennas/dgtd_monopole.py
   :language: python
   :start-at: frequencies = tuple
   :end-at: EigenmodeExcitation(
   :dedent: 4

The script sets ``PORT_Z_MM = -6`` and ends the coax bore and pin at
the reference plane. With ``matched=True`` the port continues that section,
places the source in the extension and terminates the far end in a PML.
Native CAD inserts the reference cut before meshing. An imported mesh
must already contain the cut. Earlier benchmark plots on this page used
a physically meshed feed extension and a dedicated absorber.

The script requests seven output frequencies from 3 to 6 GHz within a
band that extends to 18 GHz. Its mesh targets the 3–6 GHz comparison.
For a higher band, check the source spectrum, mesh resolution and the
number of propagating modes. A standalone eigenmode port supports RK4,
AB3 and LTS-AB3. A subgrid supports Verlet and LTS-Verlet.

.. include:: dgtd_modal_drives.inc

Aperture mesh and modal order
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Each triangle in the port aperture inherits the permittivity, permeability and electric and magnetic conductivities
of the adjoining volume. Continue the feed's cross section, material
distribution and conducting sidewalls through the backing. At an
impedance wall the aperture solver evaluates the surface admittance at
each frequency. The time-domain guide uses the assigned surface law.

The port solves a two-dimensional finite element problem before the DGTD
time loop starts. With the default P2 volume, the transverse field uses
second-order Nédélec elements and the longitudinal component uses continuous
P2 elements. The default port order is one for P1 volumes and two for
P2 through P6. For a port convergence study, keep the volume mesh and
order fixed and set ``element_order`` on the port. Choose an integer from
one through the smaller of four and the volume order. On P1 through P4
volumes, ``"match"`` follows the volume order.

The port inherits its geometry from the volume mesh. Keep the aperture
in a single plane, including all its edge and face nodes. Its outline can
follow a curved wall. For example, a P3 volume with the default generated
geometry gives a cubic representation of a coaxial rim and a second-order
modal field. To vary the shape approximation independently, set
``geometry_order`` on ``DGTDMesh``.

On curved triangles the solver maps the transverse Nédélec functions
with the covariant Piola transformation, which preserves tangential line
integrals. It projects the resulting fields onto the DG trace using the
physical area element. The port also uses this area element to compute
modal power and tracking overlap. Impedance walls use the arc length
along the mapped rim.

Launching a higher mode in WR-90
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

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
                              matched=True))
   region.add(g.EigenmodeExcitation(port=1, mode=2, waveform="auto"))

Matched ports
^^^^^^^^^^^^^

With ``matched=True``, DGTD extrudes the reference triangles behind
the port, copies their material assignments and extends the conducting rim.
Each prism is split into tetrahedra. The extension connects to the device
only at the aperture. It contains a uniform launch section followed by a
Cartesian PML. For the WR-90 port above you can also specify each setting
explicitly. The enclosing port supplies its number.

.. code-block:: python

   region.add(g.EigenmodePort(
       port=1, direction="+", modes=(1, 2),
       p1=(0, 0, 0.030), p2=(0.02286, 0.01016, 0.030),
       matched={"length_cells": 30, "pml_cells": 12, "source_clearance_cells": 6},
   ))

.. note::

   DGTD rejects separate ``VirtualWaveguide`` declarations. When migrating
   from FDTD, move the settings into ``matched`` on the corresponding
   ``EigenmodePort``. The legacy FDTD Python and hash declarations will be
   removed in gprMax 5.0. See :ref:`legacy-virtual-waveguide`.

Each axial layer has the median corner-to-corner edge length of the
triangular aperture. The extrusion repeats all geometry nodes, so the
launch and reference cuts have identical transverse maps.
The example places the source 12 layers behind the reference plane and six
layers ahead of the PML. For an imported mesh, put the aperture on existing
triangular faces. With native solids, the mesher inserts the reference plane.
On an exterior conducting end face, the aperture opens into the matched
guide. Its longitudinal walls retain the conductor law assigned to the rim.

The port may coincide with a material change. No straight length is
required in the physical model. Direction ``"+"`` takes material and
wall laws from the increasing-coordinate side of the aperture, and
``"-"`` takes them from the decreasing-coordinate side. A taper can start
at the aperture, including on an imported STEP part. Material on the
detached side does not define a separate incident medium. Keep any
physical junction you want to measure on the device side of the cut.

Use ``matched=False`` for a port on an internal plane of the physical model.
The domain now determines what happens to outgoing waves. For an absorbing
end use a domain PML or a fitted ``PMLSlab``. A PEC end reflects. Optionally
set ``launch_offset`` in metres and extrude the same material cross section
from the reference plane through the launch plane. DGTD checks
all three constitutive axes, conductivities and dispersion poles. Two
material names can describe the same law. If the two cuts have different
triangulations, DGTD projects the reference fields onto the launch cut.
Their areas and coverage must agree. Use a matched guide if independent
meshing gives the cuts different approximations of a curved rim.

The integration step accounts for the peak damping of every port PML, including
undriven ports. A thinner absorber can shorten the standalone time step
or increase the number of DG steps per Yee half step.

Tracking modes and choosing polarizations
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Both Yee and native DGTD ports default to ``tracking="auto"``. Native
DGTD ports require automatic tracking and solve the finite-element problem
at every measurement frequency. They insert intermediate solves when the
overlap drops below ``tracking_overlap``. The Yee midpoint residual test
checks interpolation between solves, so its ``midpoint_refinement`` and
``midpoint_tolerance`` controls apply only to Yee ports.

At the lowest frequency mode 1 has the largest real part of the squared
propagation constant. As frequency increases, the solver compares the fields
on the aperture. It follows the space spanned by a pair of modes before
matching individual modes. This matters in a circular guide, where two
different linear combinations of the TE11 pair can describe the same field.
The HDF5 array ``tracking_frequency`` includes any intermediate solves.
An undriven matched port uses the same auxiliary PML.

For a square or circular guide with a transverse pair, set
``mode_polarizations="y"`` on a z-normal port to label the pair by the
directions +y and −x of its integrated transverse electric field.
For example, on a square air-filled guide with conducting sidewalls,
the following port uses the full volume order and requires fourfold
symmetry of the aperture. The two corners enclose the square cross section.

.. code-block:: python

   region.add(g.EigenmodePort(port=1, direction="+", modes=(1, 2),
                              p1=(0, 0, 0), p2=(0.02286, 0.02286, 0),
                              element_order="match", symmetry="C4v",
                              mode_polarizations="y", matched=True))

DGTD accepts ``mode_polarizations`` for a transverse-vector doublet of
an aperture with rotational order :math:`n \geq 3`. For Cnv this is
the E1 representation (called E in C3v and C4v). For Cn the two modes
must share a repeated root and have conjugate rotation characters
:math:`m=+1,-1`. The integrated transverse electric fields must span two
independent directions. The solver also checks how all six field components
transform under the aperture rotation and any selected mirror.

For example, a circular guide can carry both TE11 and TE21. A shared
polarization direction selects the TE11 axes while TE21 keeps its angular
basis. A request targeting only TE21 raises a polarization error. Declaring
a pair with ``degenerate`` still requires the same polarization checks.

The default ``symmetry="auto"`` checks rotations and reflections of the
conducting rim, wall laws and material tensors at the solved frequencies.
It checks triangle connectivity and high-order geometry nodes separately.
For example, a rim with 32 identical segments
may have a mesh with only eightfold symmetry. The triangulation can then
give two polarizations slightly different propagation constants. When the
fields transform as a pair, the solver represents the requested polarization
as a combination of both modes. Each keeps its own phase and attenuation
between the launch plane and the reference plane.

For a single mirror, use automatic detection or require ``symmetry="Cs"``.
The mirror can be at any angle in the port plane. At each frequency the solver
tests its action on the full electric and magnetic fields. Within a repeated
root it selects even and odd channels when both parities are present. A mirror
can also give two modes the same parity. A mirror alone does not imply equal
propagation constants. Modes with distinct roots keep their individual
eigenfields under Cs. For Cs, C1, C2 and C2v, omit ``mode_polarizations``
and select the desired channel by its mode index. Setting ``symmetry=None``
also disables polarization selection.

For rotation-only symmetry, specify, for example, ``symmetry="C3"``.
The allowed finite planar groups are C1, Cs, Cn and Cnv for integer n ≥ 2.
An explicit group selects that subgroup of the aperture. Automatic detection
counts the vertices at maximum radius about the rim-vertex centroid and tests
only rotation orders dividing that count. Each possible mirror maps a chosen outer
vertex to a vertex in that same set, including itself.
The detector checks the DG face geometry at its original order, independently
of the FEM field order. A rim represented by a regular polygon has finite
rotational symmetry.

The search window uses the relative separation of the effective indices.
It defaults to ``1e-3`` for first-order ports and ``1e-5`` for higher
orders. For example, if a mesh check on a symmetric square guide shows
a relative split of ``3e-5`` that decreases with refinement, add
``tracking_config={"cluster_gap": 1e-4}`` to the port above. This expands
the list of candidate pairs. The field symmetry check still applies and
the eigenpair residual tolerance remains ``1e-7``.

Use ``degenerate=(1, 2)`` to require that the two requested modes form an
eligible group. If the port rejects the pair, check the cross section,
material axes and mesh resolution. A real material asymmetry can split
the modes even when the mesh is symmetric. To follow the split modes
individually, omit the polarization and group declarations and use
``symmetry=None``. Exactly repeated roots still use a reproducible basis.

Reading modal fields and scattering coefficients
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

To inspect the modes on their triangular cross section, add the following
request and run with ``geometry_only=True``. In ``feed.modes.h5``,
``ports/1/vertices`` and ``triangles`` define the corner mesh, and ``barycentric``
locates the samples on the reference triangle. For quadratic and cubic
geometry, ``sample_coordinates`` gives the mapped Cartesian locations in
metres, indexed by triangle, local sample and coordinate. The arrays
``geometry_nodes`` and ``geometry_barycentric`` record the physical geometry
nodes and their reference positions. Each ``fields/Ex/values`` array
is indexed by frequency, mode, triangle and local sample. The other
Cartesian components use the same layout.

Both the field file and the simulation output record ``CrossSectionFEMOrder``
and ``CrossSectionGeometryOrder`` at the port. The ``modal_basis`` subgroup
stores the candidate modes at each
output frequency, including partners needed for a single requested channel.
``native_beta_rad_per_m`` contains the propagation constants and
``native_from_channel`` maps channel amplitudes to native mode amplitudes.
When ``channel_is_eigenmode`` is false, a channel uses several propagation
constants. Use this transform and the native roots for phase translation.
The datasets ``aperture_symmetry_group`` and ``mesh_symmetry_group``
give the finite group at each frequency. ``mirror_point_m`` and
``mirror_angle_rad`` specify the selected line in the transverse coordinates
(y,z), (z,x) or (x,y) for an x-, y- or z-normal port. The angle is measured
from the first axis towards the second. The point and angle are NaN when
the group has no mirror. For each channel, ``mirror_parity`` is +1 for even,
−1 for odd, and 0 for an unverified or inapplicable label.
For Cn, ``angular_index`` gives :math:`m` in the eigenvalue
:math:`\exp(2\pi i m/n)` of the positive rotation acting on a field. For Cnv
it gives the smaller of :math:`m` and :math:`n-m`. A value of −1 denotes an unverified or inapplicable rotational label.
Explicit ``mode_polarizations`` retain their requested orientation and may
combine channels of opposite parity.

The usual ``beta_rad_per_m`` dataset lists the native roots at the selected
indices. Check ``span_overlap``, ``individual_overlap``, ``native_residual``
and the power validity flags before interpreting a closely spaced pair.

.. code-block:: python

   region.add(g.EigenmodeFieldOutput(filename="feed", ports=(1,)))

The HDF5 arrays under ``eigenmode_ports/port1`` have one row per requested
mode and one column per frequency. In the WR-90 example, ``S[0]`` measures reflection
from incident mode 2 into mode 1, and ``S[1]`` measures reflection into mode 2.
Excite one port and one mode per run to build successive network columns.
Read ``beta_rad_per_m`` for phase and attenuation, ``tracking_overlap`` for
branch continuity, and ``coefficient_valid_S`` before interpreting a complex
ratio. Use ``power_wave_valid_S`` when interpreting its squared magnitude as a
power fraction. A lossy guide can have a well-defined complex reflection
coefficient and appreciable reactive modal flux. At those frequencies use
the complex coefficient for phase and amplitude comparisons. Leave out
frequencies with a false power flag when reporting reflected power or gain.
The ``mode_impedance`` array reports the transverse field impedance in ohms.
For a two-conductor TEM mode, ``line_impedance`` gives the circuit impedance
used to renormalize coaxial reflection to a specified reference such as 50 Ω.

.. _dgtd-scattered-plane-wave:

Plane-wave excitation for scattering
====================================

Place a total-field/scattered-field (TF/SF) box around the object to
illuminate it from a prescribed direction. Inside the box, the solver
advances the total electric and magnetic fields. Outside, it advances the
scattered fields. A closed NTFF surface outside the six injection faces
therefore measures scattering directly. This example illuminates a target
centred at (81, 81, 81) mm and records its bistatic radar cross section
(RCS) at two frequencies. Use a larger domain that leaves room outside
the NTFF surface for the absorbing layer.

.. code-block:: python

   region.add(g.Waveform(wave_type="ricker", amp=1, freq=3.5e9, id="pulse"))
   region.add(g.DiscretePlaneWaveAngles(
       p1=(0.045,) * 3, p2=(0.117,) * 3, theta=70, phi=35, psi=90,
       waveform_id="pulse"))
   region.add(g.NTFFSurface(p1=(0.030,) * 3, p2=(0.132,) * 3, id="scatter"))
   region.add(g.NTFFFrequencyTransform(surface_id="scatter", id="band",
                                        frequencies=[3e9, 4e9]))
   region.add(g.NTFFFarField(transform_id="band", id="cut", theta=[40, 70, 100],
                             phi=[35, 35, 35], outputs=["rcs", "Etheta", "Ephi"]))

The incident electric field follows the selected waveform at the upstream
corner of the box. For a uniform lossless medium the solver delays that
waveform at each surface point by the propagation time. Keep both sides
of each injection face in the same local material and clear of the PML.
For the axial illumination of layered soils and lossy or dispersive
materials on CPU and CUDA see :doc:`dgtd_terrain`. For RCS use a uniform
lossless isotropic background. Scatterers can use the DG volume and wall materials
described above. When building native geometry, Gmsh inserts the six
rectangles before meshing. An imported mesh must already resolve them as
interior triangle faces. The uniform lossless TF/SF source works with every
time integrator available on its region on CPU, CUDA and Metal.
The output ``ntff/scatter/frequency/band/far_field/cut/fields/rcs`` is
in square metres. Its normalization uses the incident spectrum evaluated
at the centre of the TF/SF box with the same window as the surface fields.
Use one plane-wave excitation per RCS run. The closed NTFF box must strictly
enclose the physical scatterers, including conducting sheets and the faces
of excluded PEC, PMC and impedance solids. Keep its integration elements
clear of the domain absorber and any port backing PML.

Read the Boolean array ``rcs_valid`` in the transform group before plotting.
The default incident spectral power floor is −40 dB relative to the peak
over the sampled source record. Set ``rcs_incident_floor_db`` on
``NTFFFrequencyTransform`` or ``KSIRFrequencyTransform`` to override the
``DGTDSolver`` value for one transform. For example, use
``rcs_incident_floor_db=-30`` to accept incident power at or above 0.1%
of the peak. A request for a single weak frequency uses
the same full-band reference. Invalid RCS values are NaN. The transform
also records ``incident_relative_power_db``. Each RCS far-field group holds
``rcs_co`` and ``rcs_cross`` in square metres. The co-polar axis is the
incident electric polarization projected into the observation plane. Along
the incident electric axis, the incident magnetic polarization fixes the
cross-polar axis. The two components sum to total RCS.

The incident mask measures illumination bandwidth. To measure numerical
scattering at a deep null, repeat the run with the target replaced by the
background material and compare both polarizations at the same angles.
The sphere driver accepts ``--empty`` and records the maximum residual RCS
in each cut pair for every valid frequency.

The PEC sphere driver uses an axial wave travelling along +x with electric
polarization along +z. Its 40 mm TF/SF box encloses the 32 mm diameter
sphere. A concentric 42 mm NTFF box records the scattered field for
comparison with :ref:`Mie theory <dgtd-mie-reference>`.

.. _dgtd-sphere-orders:

Comparing field and geometry orders
-----------------------------------

From the repository root, the following command runs P2 fields on
quadratic geometry with an 8 mm bulk mesh cap and writes
``runs/pec_sphere/dg_p2_8mm.h5``. Pass ``--geometry-order 1`` with a new
``--output`` directory for a straight-sided control. To vary only the field
order, keep ``--geometry-order`` fixed for both runs.
The :download:`DGTD sphere driver <../../testing/dgtd/pec_sphere/run_dgtd.py>` sets
up the source and geometry. The :download:`sampling code <../../testing/dgtd/pec_sphere/sampling.py>`
defines both observation planes and reads the RCS in square metres.
For a DGTD subgrid inside a Yee host, see :ref:`dgtd-subgrid-plane-wave`.

.. code-block:: console

   python testing/dgtd/pec_sphere/run_dgtd.py --size-mm 8 --gpu 0

The order study in ``testing/dgtd/pec_sphere`` starts from the coarse mesh
preset and runs P1 through P4. Each run uses the default refinement pilot
and LTS-AB3 with up to four levels. Add ``--linear-controls`` for Q1 controls
and ``--no-refinement`` to hold the corner mesh fixed. Use a fresh output
directory for each study and omit ``--gpu 0`` for OpenMP.

.. code-block:: console

   python -m testing.dgtd.pec_sphere.run_orders --modes standalone --gpu 0 --output runs/pec_sphere/orders
   python -m testing.dgtd.pec_sphere.plot_orders --mode standalone --runs runs/pec_sphere/orders --output runs/pec_sphere/figures

Check ``manifest.json`` for completed cases, field and geometry orders,
the number of curved cells, local step counts, solve time and RCS error
against Mie theory. The companion study in ``testing/dgtd/subgrid_pec_sphere``
compares the same geometry choices in a Yee host.

.. figure:: ../../testing/dgtd/pec_sphere/figures/orders.png
   :alt: Angular RCS errors and local step populations for field orders one through four

   Standalone sphere with LTS-AB3. The band RMS error fell from 5.479% at
   P1/Q1 to 0.296% at P2/Q2. On the same 7,094-element cubic mesh, P3/Q3
   gave 0.152% and P4/Q3 gave 0.054%. The right panel counts tetrahedra
   at each occupied step size.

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
depth fixed when refining the mesh. A matched port has its own absorber in
the auxiliary guide.

.. include:: dgtd_pml.inc

Far field
=========

Before meshing, add an ``NTFFSurface`` around the monopole to record
the fields needed for its radiation pattern. During the run, the
near-to-far-field (NTFF) transform samples electric and magnetic fields
on this closed surface. From those samples it computes the far field at
the requested frequencies and angles.

Place the closed ``NTFFSurface`` in a homogeneous, lossless region between
the antenna and the exterior absorber. The monopole's box has a half-width
of 18 mm, leaving 3 mm to the inner PML edge. The example inserts a vacuum
box of half-width 20 mm before adding the conductors. This partitions the
mesh so that a tetrahedron crossing the observation surface cannot also
extend into the absorber.
``NTFFFrequencyTransform`` samples the surface fields. ``NTFFFarField``
specifies angular cuts and field components. Here :math:`\phi=0^\circ` and
:math:`\theta` runs from the positive to the negative antenna axis.

.. literalinclude:: ../../examples/antennas/dgtd_monopole.py
   :language: python
   :pyobject: add_radiation_cut

To request a second cut at :math:`\phi=90^\circ` from the same surface
transform, add a second far-field object with its own ID. Both cuts then
use the same phase origin and frequency samples.

.. code-block:: python

   theta = np.arange(0, 181, 5)
   region.add(g.NTFFFarField(id="cut_yz", transform_id="ff", theta=theta,
                             phi=np.full(theta.shape, 90.0), outputs=("Etheta", "Ephi")))

The CUDA and Metal recorders accumulate up to 64 frequencies per kernel
launch. For each frequency, they track six field components at every node
of each tetrahedron cut by the surface. CUDA uses a complex double for
each sum. Metal uses two complex single-precision values, one for the sum
and one to compensate for rounding error. At P2 the accumulators take
960 bytes per intersected tetrahedron per frequency on either GPU.
Additional angular cuts using the same transform share this storage.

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

   python -c "import gprMax as g; from examples.antennas.dgtd_monopole import make_scene; g.run(scenes=[make_scene()], geometry_only=True, outputfile='monopole_preview')"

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

   from examples.antennas.dgtd_monopole import make_scene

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

.. figure:: ../../testing/dgtd/mesh_refinement/figures/pilot.png
   :alt: Inset-fed patch, pilot marks and selected open PEC edges

   The pilot found both inner ends of the feed slots. The dashed boxes
   count hits after the solve.

.. figure:: ../../testing/dgtd/mesh_refinement/figures/mesh.png
   :alt: Original and automatically refined meshes around the two slots

   In this archived example the local element count more than tripled.
   The entire mesh grew by 5.7% and the smallest step decreased from
   0.0314 to 0.0186 ps.

To rerun the comparison on CUDA from the repository root, use

.. code-block:: console

   python testing/dgtd/mesh_refinement/run_dgtd.py --gpu 0
   python testing/dgtd/mesh_refinement/plot.py --runs runs/mesh_refinement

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

.. _dgtd-read-monopole:

Inspect the output
==================

The run writes the port response and radiation cuts to ``monopole.h5``.
For reflection, read the complex :math:`S_{11}` at frequencies where the port
has a propagating mode and enough incident signal for a meaningful ratio.
Check both ``power_wave_valid_S`` and ``coefficient_valid_S``. For radiation, read
the two polarization components, combine their magnitudes and scale each
angular cut to its own peak.

.. code-block:: python

   import h5py
   import numpy as np

   with h5py.File("monopole.h5") as out:
       mesh = out["dgtd"]
       print(mesh.attrs["order"], mesh.attrs["geometry_order"], mesh.attrs["time_integrator"])
       print(mesh.attrs["tetrahedra"], mesh.attrs["curved_tetrahedra"], mesh.attrs["mesh_sha256"])
       port = out["eigenmode_ports/port1"]
       freq = port["frequency"][:]
       keep = (freq >= 3e9) & (freq <= 6e9)
       keep &= port["power_wave_valid_S"][0, :].astype(bool)
       keep &= port["coefficient_valid_S"][0, :].astype(bool)
       keep &= np.isfinite(port["S"][0, :])
       s11 = port["S"][0, :][keep]
       print(np.column_stack((freq[keep] / 1e9, 20 * np.log10(abs(s11)))))
       transform = out["ntff/box/frequency/ff"]
       cut_freq = transform["frequencies"][:]
       cut = transform["far_field/cut"]
       theta = cut["theta"][:]
       field = np.hypot(abs(cut["fields/Etheta"][:]), abs(cut["fields/Ephi"][:]))
       pattern = field / field.max(axis=1, keepdims=True)

The supplied example requests seven reflection samples and a ``pattern``
array of shape ``(3, 37)``. A CUDA run of this example with automatic
mode tracking used 19,665 physical tetrahedra and 12,240 in the matched
guide. It recorded 14,911 samples over 1.2 ns. All seven requested
frequencies passed both validity checks, with :math:`S_{11}` of −8.16 dB
at 6 GHz. The exact mesh and time step may vary with the Gmsh version.

An earlier run of the separate
:download:`monopole benchmark <../../testing/dgtd/coaxial_monopole/run_dgtd.py>`
used a physical feed section with a PML termination. Its pilot accepted
a mesh of 23,671 tetrahedra. The reflection of −8.15 dB at 6 GHz
corresponds to 15.3% of the incident power returning to the
feed, since the reflected power fraction is :math:`|S_{11}|^2`. The rest
of the incident power enters the device. For the current matched feed,
see the :ref:`refinement example <dgtd-monopole-refinement>`.

If a requested frequency is missing, inspect its validity flag, the incident
pulse spectrum and the modal propagation constant in ``beta_rad_per_m``.
An evanescent mode or weak incident signal can invalidate a power ratio.
Mode tracking can add samples outside the measurement band. For example,
the 18 GHz sample in this benchmark fails the power check. All seven
requested frequencies from 3 to 6 GHz pass both masks.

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

The printed reflection uses the numerical port impedance. The archived
comparison below uses a common 50 Ω reference for all three solvers. COMSOL uses
quadratic Nédélec fields and cubic geometry. A boundary mode analysis
at 6 GHz supplies the fundamental TEM mode of the coax to its Numeric
waveguide port. The gprMax solvers compute their own port modes.
gprMax FDTD maps the same conductor dimensions to a 0.5 mm Yee grid.
Across seven frequencies, the largest differences from COMSOL in
:math:`|S_{11}|` expressed in dB are 4.55 dB for FDTD and 0.050 dB for
DGTD. Each radiation cut is normalized to its own maximum. At 3, 4.5
and 6 GHz the relative :math:`L^2` errors in linear cut amplitude are
14.59%, 27.14% and 9.31% for FDTD and 0.135%, 0.175% and 0.241% for DGTD.
The :download:`mesh comparison <../../testing/dgtd/coaxial_monopole/results/summary.json>`
records three adaptive refinements at 6 GHz and checks at all three
radiation frequencies.

.. figure:: ../../testing/dgtd/coaxial_monopole/figures/monopole_s11.png
   :alt: Magnitude and unwrapped phase of monopole S11 from 3 to 6 GHz.

   Monopole :math:`S_{11}` at the 50 Ω feed plane. The seven frequencies
   are identical for COMSOL, gprMax FDTD and gprMax DGTD.

.. figure:: ../../testing/dgtd/coaxial_monopole/figures/monopole.png
   :alt: Normalized monopole patterns from COMSOL, gprMax FDTD and gprMax DGTD.

   Normalized electric-field magnitude in the :math:`\phi=0^\circ`
   plane at 3, 4.5 and 6 GHz.

Inspect the :download:`complex reflection samples <../../testing/dgtd/coaxial_monopole/results/monopole_s11.csv>`,
:download:`angular samples <../../testing/dgtd/coaxial_monopole/results/monopole_patterns.csv>`
and :download:`exported COMSOL reflection and field samples <../../testing/dgtd/coaxial_monopole/results/comsol_monopole_cut.csv>`.

A microstrip patch antenna on a finite substrate
=================================================

The :download:`microstrip model <../../testing/dgtd/microstrip_patch/run_dgtd.py>`
adds a lossy dielectric substrate between a finite PEC ground plane and a
rectangular PEC radiator. A coaxial probe connects to the radiator through
the substrate. COMSOL and gprMax DGTD build the antenna from the same
:download:`solid dimensions <../../testing/dgtd/microstrip_patch/geometry.json>`.
gprMax FDTD maps those dimensions to a 0.5 mm Yee grid. The feed
cross-sections show how the three solvers represent the circular bore.
All three solvers excite the fundamental coaxial mode. COMSOL uses
a Numeric waveguide port with a boundary mode analysis at 3.7 GHz.
We convert the reflected wave ratios to a common 50 Ω reference.
The pilot refined the P2/Q2 model from 32,267 to 34,054 tetrahedra,
including 3,872 curved elements. The LTS-AB3 solve used four local
step sizes over 5 ns. Run either gprMax solver from the repository root.

.. code-block:: console

   python testing/dgtd/microstrip_patch/run_dgtd.py --gpu 0
   python testing/dgtd/microstrip_patch/run_fdtd.py --gpu 0

.. figure:: ../../testing/dgtd/microstrip_patch/figures/mesh.png
   :alt: Antenna plan and the COMSOL, gprMax FDTD and gprMax DGTD port cross-sections.

   The feed lies at the cross in the top view. The circles in the three
   port views mark the specified radii of the pin and shield bore.
   The COMSOL view joins the corner vertices of the cubic mesh.
   The DGTD view traces the quadratic edges of the solved mesh.

.. figure:: ../../testing/dgtd/microstrip_patch/figures/reflection.png
   :alt: Input reflection for COMSOL, gprMax FDTD and gprMax DGTD across 3 to 5.5 GHz.

   The solvers report reflection at the same feed plane and 50 Ω
   reference impedance. The lowest sampled reflection is −35.36 dB at
   3.700 GHz in COMSOL, −20.93 dB at 3.700 GHz in gprMax FDTD and
   −38.48 dB at 3.725 GHz in gprMax DGTD. Over all 23 frequencies
   the RMS difference in complex reflection from COMSOL is 0.0761
   for gprMax FDTD and 0.0768 for gprMax DGTD.

COMSOL used 145,023 tetrahedra after three refinements at 3.7 GHz.
Repeating six samples on the preceding mesh gave a maximum change
in complex :math:`S_{11}` of 0.00084 near the minimum and a change of
0.01170 at 5.5 GHz.
The :download:`mesh comparison <../../testing/dgtd/microstrip_patch/results/summary.json>`
lists each check.

.. figure:: ../../testing/dgtd/microstrip_patch/figures/patterns.png
   :alt: Principal-plane radiation patterns from all three solvers at three frequencies.

   Total far-field magnitude in the xz and yz planes. Each pair of cuts
   shares a normalization at a given frequency. At 3.75 GHz the relative
   :math:`L^2` difference from COMSOL over both cuts is 1.69% for gprMax
   FDTD and 0.39% for gprMax DGTD. The
   :download:`angular samples <../../testing/dgtd/microstrip_patch/results/patterns.csv>`
   contain eleven frequencies. The
   :download:`complex reflection samples <../../testing/dgtd/microstrip_patch/results/s11.csv>`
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
     - With only ``p1``, give the size from zero as in ``Domain``. With both, give lower and upper corners including PML. Negative coordinates are valid. For an imported mesh, omit both to use its extent.
   * - ``mesh``, ``solver``
     - Both ``None``
     - Optional ``DGTDMesh`` and ``DGTDSolver`` objects. Supply each here or via ``region.add(...)`` once.
   * - ``id``
     - ``"dgtd"``
     - Nonempty region name without path separators.

SubGridDGTD
-----------

Add ``g.SubGridDGTD(...)`` to the main Yee scene. The host supplies the grid spacing and exterior absorber. See :doc:`DGTD_subgrid` for interface placement.

.. list-table::
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``p1``, ``p2``
     - Both ``None``
     - Lower and upper corners of the box on Yee grid planes. Native solids require both. An imported mesh can supply its own bounds.
   * - ``id``
     - ``"dgtd"``
     - Nonempty region name without path separators.
   * - ``interface_matching``
     - ``"auto"``
     - Keyword only. In vacuum ``"auto"`` tries ``"broadband"``, ``"compact"`` and ``"none"`` in that order. Use ``"auto-scan"`` for a :ref:`common profile across shots <dgtd-scan>`. Select ``"broadband-phase"`` explicitly for transmission phase correction. See :ref:`interface matching <dgtd-interface-matching>`.

The DGTD subgrid advances the boundary electric edges and their adjacent
Yee magnetic samples on the finest DG clock. All matching profiles
support both uniform Verlet and LTS-Verlet. The tetrahedra support isotropic
or Cartesian diagonal materials, electric and magnetic conductivity, and
Debye, Lorentz or Drude electric dispersion. Use a homogeneous isotropic
exterior or :ref:`two grid-aligned layers <dgtd-layers>`.
For a dispersive background the material
properties and electric poles must agree across all six faces. Use
:ref:`automatic matching <dgtd-interface-matching>` or select ``"none"``.
Both keep geometric Whitney coupling for dispersive backgrounds. Add sources and
monitors to the grid that owns them. The host supplies the exterior PML.
See :ref:`dgtd-subgrid-integrator` for the time stepper used with DG
ports, sources and impedance walls.

The host Courant factor and the subgrid's ``DGTDSolver(courant=...)``
control separate time steps. A reduced host step, for example
``scene.add(g.TimeStepStabilityFactor(f=0.5))``, makes automatic matching
select ``"none"``. See :ref:`dgtd-interface-matching` for the required
host spacing, step and clearance.

GmshGeometry
------------

Import the complete field volume from CAD or a saved mesh. Use ``global_point = origin + length_scale * cad_point`` for each node. The MSH preview retains the file’s local coordinates and CAD units. Reimport it with the same scale and origin to reproduce its placement. VTKHDF previews and HDF5 results use global metres.

.. list-table::
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``path``
     - Required
     - Path to a ``.geo`` model with physical groups or a ``.msh`` file containing labelled tetrahedra and triangles of uniform linear, quadratic or cubic order.
   * - ``materials``
     - ``{}``
     - Map a physical volume name to one material ID or a sequence of three IDs along x, y and z. An unmapped name is its own material ID.
   * - ``boundaries``
     - ``{}``
     - Mapping from physical surface names to wall or interface IDs, such as ``pec``, ``pmc``, ``yee``, ``interface`` or a declared surface-impedance ID.
   * - ``length_scale``
     - ``1.0``
     - Positive metres per CAD unit. Use ``1e-3`` for a drawing in millimetres.
   * - ``origin``
     - ``(0, 0, 0)``
     - Three finite global coordinates in metres. They locate the file’s local zero, which may lie anywhere relative to the mesh.

STEPGeometry
------------

Supply both DG bounding corners. Use ``STEPGeometry.inspect(path)`` to list
the occurrence names and markers before assigning materials. See
:doc:`dgtd_step` for the antenna example, placement and preview files.

.. list-table::
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``path``
     - Required
     - A STEP assembly file.
   * - ``materials``
     - Required
     - An assignment CSV or a dictionary mapping every occurrence to a material ID or ``None`` for exclusion.
   * - ``origin``
     - ``(0, 0, 0)``
     - Global position of the CAD origin in metres.
   * - ``rotate_deg``
     - ``(0, 0, 0)``
     - Rotations in degrees around x, y and z before translating the assembly.
   * - ``section``
     - ``None``
     - Required for 2D only. Global coordinate in metres along the invariant axis.
   * - ``sheet_faces``
     - ``{}``
     - Optional mapping from metal part names to one planar extremal face per part, such as ``"z-"``.
   * - ``cache_dir``
     - ``None``
     - Optional directory for reusing generated meshes.

DGTDMesh
--------

Use this command for native solids, STEP assemblies or a ``.geo`` file. A ``.msh`` file already supplies the discretization. Preset sizes stay fixed when you change the field order. For an imported ``.geo`` model with its own Gmsh sizing fields, ``DGTDMesh(preset=None)`` uses the sizes in the CAD file.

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
     - Highest frequency to resolve, in Hz. By default gprMax takes the maximum of eigenmode-band limits, NTFF frequencies, explicit ``Convergence`` frequencies and four times the characteristic frequency of eligible waveforms. Set it explicitly when the model supplies none of these.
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
     - Boolean for a DGTD subgrid. Split each Cartesian face tile into two triangles on the coupling surface.
   * - ``geometry_order``
     - ``"auto"``
     - Use 1, 2 or 3 for linear, quadratic or cubic geometry. The default follows ``field_order`` up to 3 on generated meshes and preserves the order of an imported ``.msh`` file.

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
     - Integer 1–6 on standalone CPU or CUDA, 1–4 on Metal or a Yee subgrid. P2 uses a quadratic field in each tetrahedron.
   * - ``time_integrator``
     - ``"auto"``
     - ``"auto"`` selects ``"lts-ab3"`` in standalone domains and ``"lts-verlet"`` in DGTD subgrids. For uniform stepping, choose ``"rk4"`` or ``"ab3"`` in a standalone domain or ``"verlet"`` in a subgrid. Sources, ports, materials and walls retain the selected method.
   * - ``lts_levels``
     - ``4``
     - Integer 1–4. Limits the number of local step sizes for ``"lts-ab3"`` and ``"lts-verlet"``. One level gives uniform stepping. Other integrators ignore this setting.
   * - ``courant``
     - Integrator-dependent
     - Fraction of the DG wave step estimate, in (0, 1]. Defaults to 0.75 for either Verlet method and RK4, and 0.25 for either AB3 method. Absorber, material and AB3 damping limits may further shorten the step.
   * - ``backend``
     - ``"auto"``
     - Use the backend selected by ``g.run``. Explicit choices ``"cython"`` (alias ``"cpu"``), ``"cuda"`` and ``"metal"`` must agree with the run device. Metal uses single precision for :ref:`standalone domains <dgtd-domain-metal>` and :ref:`DGTD subgrids <dgtd-subgrid-metal>`.
   * - ``precision``
     - ``"native"``
     - Choose ``"mixed"`` for FP32 standalone CPU or CUDA fields with FP64 arithmetic. See :ref:`dgtd-mixed-precision`.
   * - ``convergence``
     - ``None``
     - Optional ``Convergence`` policy for a standalone domain. A coupled DGTD subgrid follows its Yee host through the host time window.
   * - ``mesh_refinement``
     - ``False``
     - ``True`` runs one automatic pilot. Pass a ``DGTDMeshRefinement`` object to change the controls.
   * - ``hp_refinement``
     - ``None``
     - ``True`` or ``DGTDHPRefinement(...)`` selects local polynomial orders up to ``field_order``. See :ref:`dgtd-hp`.
   * - ``rcs_incident_floor_db``
     - ``-40``
     - Finite, nonpositive incident power threshold in dB relative to the full-band peak. Sets the default for DGTD RCS and 2D scattering width.
   * - ``receiver_trace``
     - ``"lowest"``
     - Use the lowest-numbered tetrahedron at a shared trace. In 3D choose ``"average"`` for equal weighting on homogeneous interior traces. See :doc:`dgtd_dipoles`.

.. include:: dgtd_mixed_precision.inc

DGTDMeshRefinement
------------------

Add the policy to a standalone scene as in
:ref:`dgtd-monopole-refinement` or pass it to
``DGTDSolver(mesh_refinement=...)``. See :ref:`dgtd-mesh-refinement`.

.. list-table::
   :header-rows: 1
   :widths: 23 19 58

   * - Argument
     - Default
     - Expected input
   * - ``pilot_preset``
     - ``"extremely_coarse"``
     - Any named ``DGTDMesh`` preset. The pilot uses its own sizes and keeps the production frequency and Yee matching setting.
   * - ``max_passes``
     - ``1``
     - Positive integer. Each pass runs a fresh pilot and proposes a new mesh. Extra passes include earlier local sizes. The first rejected pass ends refinement.
   * - ``pilot_duration``
     - ``None``
     - Positive seconds. Automatic sizing uses the source timing, frequency or modal bandwidth and a propagation estimate. The pilot stops within its available record.
   * - ``indicator``
     - ``"auto"``
     - Automatic selection uses magnetic divergence for standalone domains and field gradients for subgrids. It maps marks onto nearby open PEC edges or a closed PEC surface where available. Explicit ``"divergence"`` or ``"gradient"`` applies sizes at cell centres.
   * - ``fraction``
     - ``0.01``
     - Fraction of eligible pilot cells to select, in (0, 1].
   * - ``target_size``
     - ``None``
     - Positive local size in metres. Automatic selection uses 40% of the wall target in a standalone domain and 60% in a subgrid. Subsequent automatic targets shrink by 20% per pass. The ``min_size`` floor still applies.
   * - ``max_work_ratio``
     - ``2.0``
     - Factor of at least one. Limits the candidate's element count, inverse fine step and estimated DG element updates per simulated second relative to the original mesh. Each limit applies separately. The estimate accounts for local strides. Meshing, pilot cost and actual elapsed time are outside this estimate.

Convergence
-----------

.. list-table::
   :header-rows: 1
   :widths: 23 19 58

   * - Argument
     - Default
     - Expected input
   * - ``dft_tolerance``
     - ``1e-3``
     - Maximum fractional change of a complex spectral amplitude between checkpoints. NTFF uses the area-weighted norm of each surface-current distribution.
   * - ``energy_tolerance``
     - ``1e-6``
     - Upper bound on the ratio of current field energy to its sampled peak. The integral includes physical and auxiliary guide tetrahedra and uses the instantaneous permittivity and permeability tensors. Material, wall and circuit auxiliary-state energies are separate from this diagnostic.
   * - ``interval``, ``consecutive``
     - One period / ``3``
     - Positive interval in seconds between checks and number of successive passing intervals.
   * - ``min_time``
     - ``0.0``
     - Earliest time in seconds at which a qualifying interval may start. Set this to cover the propagation delay or ring-down of interest.
   * - ``frequencies``
     - Inferred
     - Frequencies in Hz for receivers and lumped-terminal traces. Eigenmode and NTFF monitors always use their own frequency lists. A model with only receivers or lumped ports must supply a list.

DiscretePlaneWaveAngles, DiscretePlaneWaveVector and DiscretePlaneWaveAxial
--------------------------------------------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 24 19 57

   * - Argument
     - Default
     - Expected input
   * - ``p1``, ``p2``
     - Required
     - Lower and upper corners of the interior TF/SF box, in global metres.
   * - ``theta``, ``phi``
     - Angles source
     - Polar angle from +z and azimuth from +x toward +y, in degrees. The DG source uses the specified angles directly.
   * - ``m_vec``
     - Vector source
     - Three signed integers specifying a nonzero wave normal. With scene ``Discretisation``, standalone DGTD and Yee both normalize ``(mx/dx, my/dy, mz/dz)``. A native DG mesh without reference spacing and a DG patch normalize ``(mx, my, mz)`` directly.
   * - ``axis``
     - Axial source
     - ``"x"``, ``"y"`` or ``"z"`` for propagation in the positive axis direction.
   * - ``psi``
     - Required
     - Polarization angle in degrees with the Yee convention. For propagation along +x, 0 gives electric polarization along −y and 90 gives +z.
   * - ``waveform_id``
     - Required
     - ID of the incident electric waveform in V/m.
   * - ``material_id``
     - ``"free_space"``
     - Background on the two sides of each injection face for the angles and vector sources. The axial source reads the background from the mesh.
   * - ``start``, ``stop``
     - Full record
     - Optional start and stop times in seconds at the upstream corner. Supply both together.

The DG source precomputes the waveform history. It uses continuous
propagation angles and requires no auxiliary one-dimensional grid or
termination settings.

For example, ``m_vec=(1, 1, 0)`` and reference spacings of 1, 2 and
3 mm give an azimuth of 26.565 degrees in both solvers. The same vector
on a native DG mesh without reference spacing gives 45 degrees.
Use ``DiscretePlaneWaveAngles`` to specify incidence independently of the
grid spacing. A DG ``PlaneWaveStudy`` records the resolved polar angle
and azimuth in degrees under ``actual_angles`` for each case.

EigenmodePort
-------------

Place the port on a conformal cut and point it into the device. With
``matched=True`` the cut can coincide with a material change. DGTD builds
the terminated guide from the device side. Use ``matched=False`` for an
internal measurement plane in a continuing physical feed.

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
     - Positive integer N for modes 1 through N, or an increasing tuple of distinct mode indices.
   * - ``mode_solver``
     - ``"cpu"``
     - For 3D DGTD vector ports, ``"cuda"`` enables :doc:`GPU aperture solves <dgtd_cuda_modes>`. This setting is independent of the time stepper.
   * - ``element_order``
     - ``"auto"``
     - Use the smaller of two and the field order. Choose ``"match"`` for P1 to P4 or an integer up to the smaller of four and the field order.
   * - ``symmetry``
     - ``"auto"``
     - Detect finite planar symmetry. Require ``"C1"``, ``"Cs"``, ``"Cn"`` or ``"Cnv"`` (replace n by an integer ≥ 2), or use ``None`` to disable symmetry-assisted pairing.
   * - ``matched``
     - Off
     - ``True`` attaches a matched guide. A dictionary such as ``{"length_cells": 40}`` customizes it. ``False`` keeps the physical feed. Use a physical feed for an open aperture.
   * - ``launch_offset``
     - 0
     - Optional nonnegative separation in metres toward the feed with matching off. A matched guide sets its own offset.
   * - ``anchors``
     - ``"auto"``
     - Optional additional tracking frequencies in Hz within the band.
   * - ``tracking_config``
     - ``None``
     - A mapping or ``EigenmodeTrackingConfig`` with ``residual_tolerance``, ``extra_candidates``, ``cluster_gap``, ``tracking_overlap``, ``subspace_margin``, ``max_depth``, ``min_relative_step`` and ``max_solves``.
   * - ``tracking``, ``verification``
     - ``"auto"``, ``"fast"``
     - Automatic tracking on the modal FEM mesh. Choose ``verification="full"`` to compare against a refined aperture. See :ref:`dgtd-open-verification`.
   * - ``open_aperture``
     - ``False``
     - Use an interior window and require full verification, including 25% and 50% wider windows. The domain supplies the termination.
   * - ``degenerate``
     - ``None``
     - Optional tuple of indices, or disjoint tuples, requiring repeated roots or a verified symmetry pair. Include each index in ``modes``.
   * - ``mode_polarizations``
     - ``None``
     - A global transverse axis or real three-vector for a Cnv E1 doublet or a repeated Cn pair with m = ±1, n ≥ 3 and independent transverse electric moments. The positive port normal crossed with this direction gives its partner.
   * - ``plot_fields``
     - ``False``
     - Write a transverse electric and magnetic field plot per mode at the central solved sample for the numerical port.

EigenmodeFieldOutput
--------------------

Export the positive-normal Cartesian field basis of each selected numerical port on its triangular or line mesh.

.. list-table::
   :header-rows: 1

   * - Argument
     - Default
     - Expected input
   * - ``filename``
     - ``"port_modes"``
     - Basename for ``<filename>.modes.h5`` in the output directory.
   * - ``ports``
     - All prepared ports
     - Sequence of distinct positive port numbers.

Matched guide options
---------------------

Set ``matched=True`` on ``EigenmodePort`` or pass a dictionary of the
settings below. Omitted keys use their defaults. The port number and
direction belong to the enclosing port. DGTD rejects the separate
``VirtualWaveguide`` declaration used by legacy FDTD scenes.

.. list-table::
   :header-rows: 1

   * - Key in ``matched``
     - Default
     - Expected input
   * - ``length_cells``
     - ``30``
     - Total axial layers, at least ``pml_cells + source_clearance_cells + 3``.
   * - ``pml_cells``
     - ``12``
     - At least two layers in the remote absorber.
   * - ``source_clearance_cells``
     - ``6``
     - Positive number of layers between the internal source and the start of the absorber.
   * - ``pml_profile``
     - ``None``
     - Name of a PML profile on the region. ``None`` uses the default Cartesian UPML profile.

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

Each port can have several simultaneous modal drives. All driven channels share a common base waveform. See :ref:`dgtd-coherent-drives`.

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
   * - ``plot_waveform``
     - ``None``
     - Set to ``True`` to save the drive waveform and spectrum in a PNG.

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
     - Series resistance in ohms. Zero imposes a hard voltage constraint during the active drive interval.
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

Rational network loads
----------------------

See :ref:`dgtd-network-feed` for a driven parallel RC circuit.
DGTD averages the electric field over the gap to obtain the terminal voltage.
The network pole currents advance with the electromagnetic fields.
Standalone AB3 uses the same interval prediction for the circuit and
the fields. A subgrid solves the load and the material response at the
electric midpoint. Keep terminals with the same polarization in separate
gap volumes.
For capacitive networks, use a generator voltage continuous across the
start and stop of its drive window. The current calculation uses the
waveform derivative within that interval.
Under ``ports/feed``, ``Inetwork`` is positive into the circuit. The wave
decomposition and ``Zin`` use the opposite current direction, into the antenna.
Voltage and current are sampled at the same time. Use ``valid_S11`` to
select frequencies for a reflection plot.
For both lumped and network ports, ``mesh_valid`` checks the minimum
number of polynomial intervals per wavelength across all materials.
For field degree :math:`p`, wavelength :math:`\lambda` and element
length :math:`\ell`, this count is :math:`p\lambda/\ell`. An affine
cell uses its longest edge. On curved cells, the solver bounds the
stretch of the geometry map along the six reference edge directions
throughout the cell. It uses the largest norm of the Bernstein
coefficients of those directional derivatives. This accounts for
variations between the corners, including a curved face with straight
edges. The wavelength estimate includes directional permittivity,
permeability, conductivity and dispersion at each frequency. Requesting
the full Nyquist spectrum retains the mesh validity mask.

.. list-table::
   :header-rows: 1

   * - Command
     - Required arguments
     - Optional arguments and defaults
   * - ``RationalNetwork``
     - ``id``
     - ``conductance=0`` in S, ``capacitance=0`` in F, ``poles=()`` in 1/s, ``residues=()`` in S/s, ``allow_active=False``. Supply explicit conjugate pairs for complex terms.
   * - ``NetworkTerminal``
     - ``p1`` in m, ``polarisation``, ``network_id``, ``id``
     - ``gap=None`` selects the tetrahedron containing the point. A physical volume name fixes the dimensions of the feed during mesh refinement.
   * - ``NetworkExcitation``
     - ``terminal_id``, ``waveform_id``
     - ``start=None``, ``stop=None`` use the full run. Supply times in seconds for a gated drive.
   * - ``NetworkPort``
     - ``terminal_id``
     - ``reference_impedance=50`` Ω, ``spectrum_limit=10`` elements per wavelength. Use ``"nyquist"`` to retain all frequency bins with validity masks.

PMLThickness
------------

For a standalone DGTD domain this declares Cartesian UPML inside the meshed box.
For a DGTD subgrid, declare the exterior PML on the Yee host and leave
at least one clear Yee cell between the PML and the subgrid.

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

A material ID defines one scalar constitutive law. Assign one ID to an isotropic region or choose an ID for each Cartesian axis of a diagonal medium.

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

Electric dispersion
-------------------

Add poles to a previously declared material ID. In every command, ``material_ids`` lists the material names to update, ``poles`` gives the number of poles and each parameter list contains one value per pole. These inputs are shared with FDTD.

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Command
     - Pole arguments
     - Units and interpretation
   * - ``AddDebyeDispersion``
     - ``er_delta``, ``tau``
     - Relative permittivity increment and relaxation time (s).
   * - ``AddLorentzDispersion``
     - ``er_delta``, ``omega``, ``delta``
     - Relative permittivity increment, resonance frequency (Hz) and damping rate (1/s).
   * - ``AddDrudeDispersion``
     - ``omega``, ``alpha``
     - Plasma frequency (Hz) and collision rate (1/s).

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

These constructors use the same physical dimensions as their FDTD counterparts. DGTD builds their boundaries in Gmsh. For bulk solids, supply ``material_id`` or pass three scalar material IDs in x, y and z order with ``material_ids``. Sheets take one wall ID. All coordinates and radii below are in metres. For overlapping solids, later additions take precedence.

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

.. include:: dgtd_radiation.inc

NTFFSurface
-----------

Collect traces on an axis-aligned box cutting through the tetrahedra. See :ref:`dgtd-radiation` for closed and layered backgrounds.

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
     - Select an enclosed TF/SF plane wave by its zero-based declaration index. RCS requires a single excitation in the model. See :ref:`dgtd-scattered-plane-wave`.
   * - ``rcs_incident_floor_db``
     - ``None``
     - Optional finite, nonpositive incident power threshold in dB relative to the full-band peak. Overrides the solver threshold for this transform.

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

Field sampling arguments
------------------------

.. list-table::
   :header-rows: 1
   :widths: 19 32 49

   * - Object
     - Arguments
     - DGTD interpretation
   * - ``HertzianDipole``, ``MagneticDipole``
     - ``p1``, ``polarisation``, ``waveform_id``, optional ``start`` and ``stop``
     - Position in metres, x, y or z polarisation and gate times in seconds. Supply both times or omit both. A 3D source uses a :ref:`current moment <dgtd-point-dipoles>` in A m or V m.
   * - ``SrcSteps``, ``RxSteps``
     - ``p1``
     - Displacement in metres per shot for dipoles or receivers, including arrays. Declare the steps on the scene.
   * - ``Rx``
     - ``p1``, optional ``id``, ``outputs`` and ``current_loop``
     - Point in global metres. Select any of Ex, Ey, Ez, Hx, Hy and Hz. The default stores all six. Ix, Iy and Iz each require a physical current loop.
   * - ``RxArray``
     - ``p1``, ``p2``, ``dl``
     - Lower and upper coordinates and spacing along each axis, in metres. Equal endpoints select one point on that axis.
   * - ``Snapshot``
     - ``p1``, ``p2``, ``dl``, ``filename``, ``iterations`` or ``time``, optional ``outputs`` and ``fileext``
     - Cartesian sampling volume in metres. Select a zero-based iteration or time in seconds. The default file format is ``.vtkhdf``.


Oriented current receivers
^^^^^^^^^^^^^^^^^^^^^^^^^^

Use the circulation of the magnetic field to measure total current
through a fixed physical aperture. This receiver measures positive z
current in amperes through a 4 mm by 2 mm rectangle centred on the probe.

.. code-block:: python

   region.add(g.Rx(
       p1=(0.030, 0.030, 0.025),
       outputs=["Ez", "Iz"],
       current_loop=(0.004, 0.002, 0.003),
   ))

Supply the full x, y and z widths in metres or a single side length. Each
requested current uses the two widths perpendicular to its axis. Orient
the integral by the right-hand rule around the positive axis. The loop
includes displacement current. Keep the entire path within the mesh and
outside PML. On affine elements the solver splits each leg at element
crossings and uses polynomial Gauss quadrature. Curved meshes use adaptive
subdivision near crossings. In 2D a side parallel to the invariant axis
uses the specified physical length and the field at its projected point.

When switching a scene with ``Discretisation`` between FDTD and standalone
DGTD, omit ``current_loop`` to select the Yee contour automatically.
For example, ``Ix`` uses a rectangle of width ``dy`` and height ``dz``
centred at ``(x + dx/2, y, z)``. Each other component similarly uses its
own positive half-edge. On DG meshes the offsets are relative to the
physical receiver position, so choose grid-aligned points when comparing
with Yee. An explicit ``current_loop`` in DGTD always centres the loop on
the probe and is required for current measurements without reference
spacing or inside a DG patch.

The output group stores ``CurrentLoopWidths_m`` and each current dataset
stores ``CurrentLoopCenter_m``. Field-only receivers, arrays and snapshots
retain their ordinary point-sampling behaviour.

Electric absorption and radiometry
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``SAR`` and ``Radiometry`` select physical volumes in 3D and surfaces in
2D by name. Use an imported Gmsh physical name or supply ``tag`` when
building a bulk solid. Material assignment is independent of the tag.
Here ``pulse`` identifies one active source in the model.

.. code-block:: python

   region.add(g.Material(id="sample", er=3, se=0.08, mr=1, sm=0))
   region.add(g.MaterialDensity(density=1000, material_ids="sample"))
   region.add(g.Box(p1=(0.01,)*3, p2=(0.05,)*3,
                    material_id="sample", tag="target"))
   region.add(g.SAR(frequencies=[0.5e9], tags="target", waveform_id="pulse",
                    averaging_masses=[0.001], id="local"))
   region.add(g.Radiometry(frequencies=[0.5e9], tags="target",
                           waveform_id="pulse", id="weight"))

The solver accumulates electric phasors on selected elements outside PML.
Each element uses the physical DG mass matrix to integrate the squared
field polynomial. Electric loss includes conductivity, dispersive loss and
diagonal material axes. Magnetic and sheet losses are excluded. Assign the
same positive density in kg/m³ to all three constituents of a directional
material for SAR. Radiometry requires no density.

Source scaling and validity follow the FDTD absorption conventions.
Reference a single source waveform, a 3D electric current moment in A m,
incident flux in a homogeneous lossless plane-wave background, or the
incident or accepted power of a native port. Port power uses a rectangular
window. Modal reference frequencies must be in the port band. The mesh
limit counts polynomial intervals per shortest wavelength. With
``spectrum_limit="nyquist"`` unresolved rows remain in the output with
``valid=False`` and NaN values.

The HDF5 groups ``sar/local`` and ``radiometry/weight`` are relative to
the file root for standalone runs and to ``dgtd`` for coupled runs.
``element_indices`` and ``cell_indices`` refer to the same zero-based
one-dimensional element list. ``element_center`` is the mapped reference
barycentre. The fields ``absorbed_power_density`` (W/m³), ``sar`` (W/kg)
and ``normalised_absorption_density`` have frequency as the first axis.
The last quantity divides absorption by the target power, target flux or
squared target amplitude. ``tags/target`` stores integrated power and
mass-average SAR or integrated normalised absorption. A 2D run integrates
over triangle area and reports power and mass per metre of invariant
length.

Optional 3D ``averaging_masses`` are in kg. At each selected element centre
a spherical neighbourhood grows through selected centres in order of
distance. The last shell contributes the same fraction of each tied
element's volume to reach the target mass. Status zero means the selected
mass is insufficient. This spherical estimate is for research only.
IEC/IEEE cubical averaging is available on the FDTD grid.


.. _dgtd-mpi:

Distributed CPU time stepping
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Run a standalone DGTD scene with ``mpi4py`` and an MPI launcher. The
example uses two ranks on one mesh. Each rank advances its own elements.

.. code-block:: console

   mpiexec -n 2 python examples/features/subgrids/dgtd_mpi.py --output sample

Choose ``DGTDSolver(time_integrator="rk4")`` and pass ``mpi=(2, 1, 1)``
to ``gprMax.run`` on each process. This divides the mesh into two groups
along x. Counts along x, y and z multiply to the number of participating
ranks. Use one partition along the invariant axis for a planar scene.
Set ``OMPThreads`` to the CPU threads available to each process.

Rank zero builds the geometry, sorts element centres into balanced groups
and distributes the local operators. Ranks exchange neighbouring trace
values at every Runge–Kutta stage. Only entries needed by probes and
frequency transforms return to rank zero during ordinary time steps.
Snapshots and the final state collect all elements in the original mesh
order. The usual HDF5 result includes ``dgtd/mpi/element_rank`` for the
owner of each element and ``dgtd/mpi/halo_values`` for each rank's number
of incoming scalars per stage. Allow space on rank zero for the full mesh
and assembled output. For large selected absorption volumes, output
communication can account for a substantial share of run time.

Use native double precision, fixed-duration RK4 and an affine tetrahedral
mesh (``geometry_order=1``) or a triangular mesh. The distributed solver
supports electric and magnetic dipoles, homogeneous lossless plane-wave
illumination, bulk poles, PML, receivers, snapshots, frequency-domain
NTFF, SAR and radiometry. It also supports standalone ``GPRStudy`` and
``PlaneWaveStudy`` cases. Ports, magnetic frills, layered illumination,
mixed precision, local time stepping, convergence stopping and coupled
subgrids require another execution mode. For independent scenes consider
the separate MPI task farm.

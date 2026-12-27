*****************************
Build and feed a DGTD antenna
*****************************

Start with a complete monopole. The later sections explain how to change
the materials, geometry and feed without changing the measurement plane.
Use :doc:`dgtd_execution` for mesh settings and :doc:`dgtd_results` to
read the reflection coefficient and pattern.

.. contents:: On this page
   :local:
   :depth: 1

A coax-fed monopole with a radiation pattern
============================================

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
   python -m examples.dgtd.coaxial_monopole.monopole

For a source checkout, install with ``python -m pip install -e .`` from the
repository root and run just the last command there. You can also
:download:`download monopole.py <../../examples/dgtd/coaxial_monopole/monopole.py>`
and run ``python monopole.py`` in its directory. Either command writes
``monopole.h5`` to the working directory. To see the mesh before running
the time steps, use the mesh preview in :ref:`dgtd-first-mesh`.

Read the script from ``make_scene()``. It sets the recording time and the
outer box. ``add_monopole(domain)`` puts the conductors, source, measuring
surface and mesh settings into that box. Finally, ``g.run`` builds the
mesh and advances the fields. Within ``add_monopole``, ``region`` is the
domain passed in. All gprMax coordinates are in metres. The helper
``point(x, y, z)`` accepts drawing coordinates in millimetres measured
from the centre of the ground disk and translates them into global metres.

.. literalinclude:: ../../examples/dgtd/coaxial_monopole/monopole.py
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
example file, use ``from monopole import make_scene`` instead.

.. code-block:: python

   import gprMax as g
   from examples.dgtd.coaxial_monopole.monopole import make_scene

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
   python -m examples.dgtd_subgrid.horn.dgtd_horn --metal --output horn_metal

To run the monopole above, pass ``metal=True`` to ``g.run``.
Leave ``DGTDSolver(backend="auto")`` at its default or set ``backend="metal"``.

.. code-block:: python

   import gprMax as g
   from examples.dgtd.coaxial_monopole.monopole import make_scene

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

.. literalinclude:: ../../examples/dgtd/coaxial_monopole/monopole.py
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

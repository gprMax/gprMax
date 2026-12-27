.. _impedance-surfaces:

********************************************
Surface impedance on volumes and sheets
********************************************

A surface impedance boundary condition (SIBC) models a conductor thick
enough to be electrically opaque. Define its surface response with
``SurfaceImpedance``. Assign the ID to a volume to exclude its interior,
or to a sheet to keep both adjacent cells. Both models block transmission
through the conductor. Waves can still diffract around exposed ends.
The mesh must resolve the wall shape and the surrounding fields. It can
be much coarser than the conductor skin depth.

The metal presets describe smooth,
nonmagnetic bulk metal at 293 K. For the surface-current equations and the
discrete model used by the port solver, see :doc:`impedance_surfaces_theory`.

The `published HTML guide <https://docs.gprmax.com/en/latest/impedance_surfaces.html>`_
renders the shared parameter table that GitHub's source preview cannot expand.

.. contents:: On this page
   :local:
   :depth: 1

First copper model
==================

How much does a copper obstacle change a reflected pulse? This script runs
the same two-dimensional FDTD model twice. The first run uses a perfect
electric conductor (PEC). The second fits a copper surface impedance.
Save the whole block in a Python file and run it in an empty directory
with gprMax installed. All lengths are in metres and all times in seconds.

The z-directed source launches a pulse from x = 30 mm. A probe at 45 mm
records the incident wave and the return from the front of the block
at 60 mm. The 4 mm gaps above and below the block let the wave diffract
around its ends. Only the left and right boundaries absorb outgoing waves.

.. code-block:: python

   from math import inf
   import gprMax as g
   import h5py
   import numpy as np

   def trace(wall):
       s = g.Scene()
       s.add(g.Domain(p1=(0.080, 0.040, inf)))
       s.add(g.DomainMode("TM"))
       s.add(g.Discretisation(p1=(0.001,) * 3))
       s.add(g.PMLThickness(thickness=(8, 0, 0, 8, 0, 0)))
       s.add(g.TimeStepStabilityFactor(0.99))
       s.add(g.TimeWindow(time=1.5e-9))
       if wall == "cu":
           s.add(g.SurfaceImpedance(
               id="cu", preset="copper", fit_frequency_range=(1e9, 15e9),
               fit_order="auto", fit_tolerance=2e-3, plot_fit=False,
           ))
       s.add(g.Box(p1=(0.060, 0.004, 0), p2=(0.064, 0.036, inf),
                   material_id=wall, averaging="n"))
       s.add(g.Waveform(wave_type="ricker", amp=1, freq=5e9, id="pulse"))
       s.add(g.HertzianDipole(p1=(0.030, 0.020, inf),
                              polarisation="z", waveform_id="pulse"))
       s.add(g.Rx(p1=(0.045, 0.020, inf), outputs=["Ez"]))
       g.run(scenes=[s], outputfile=wall, cpu_precision="double",
             hide_progress_bars=True)
       with h5py.File(wall + ".h5", "r") as out:
           field = out["rxs/rx1/Ez"]
           return field[:], field.attrs["SampleInterval"]

   pec, dt_pec = trace("pec")
   cu, dt_cu = trace("cu")
   assert dt_pec == dt_cu and len(pec) == len(cu)
   print("Peak PEC field (V/m)", np.max(np.abs(pec)))
   print("Peak change (V/m)", np.max(np.abs(cu - pec)))

**Check the result.** The two files are ``pec.h5`` and ``cu.h5``.
Both traces should be finite. One double-precision CPU run gave a peak
field near 16,000 V/m and a peak change near 1.1 V/m. Copper is a good
conductor, so a small difference is expected. The difference also
includes diffraction and subsequent reflections. It measures the
change at this probe. Estimating power loss requires a separate measurement.

**Why set the step in both runs?** The impedance model automatically
reduces the stability factor to at most 0.99. Giving the PEC run the
same factor aligns the two sampling grids for subtraction. If you
change the grid or solver, compare at common physical times.

**Try one change.** Move the front of the block from 60 to 55 mm in
both runs. The return now travels 10 mm less. Compare the onset of the
difference signal, allowing about 33 ps for this change in air. Keep
the drive and the probe outside the conductor and the absorbing layer.

Measuring attenuation in a copper waveguide
===========================================

For a modal loss measurement use a uniform rectangular guide and compare
the complex propagation constants. The copper response is fitted
over a wider band than the requested output frequencies.

The model measures 130--150 GHz. The 80--200 GHz fit covers its pulse
and modal anchors. gprMax also checks the
discrete-time response at the modal anchor frequencies. If that check reports an
out-of-band frequency, follow :ref:`impedance-fit-band-help` rather than
ignoring the warning or forcing a lower fit order.

With gprMax installed in the active Python environment, run from the
repository root:

.. code-block:: console

   python examples/features/impedance_surface/rectangular_waveguide_comparison/run_comparison.py --geometry-only
   python examples/features/impedance_surface/rectangular_waveguide_comparison/run_comparison.py
   python examples/features/impedance_surface/rectangular_waveguide_comparison/plot_results.py

The first command builds the voxel geometry and solves the transverse modal
fields without advancing time. Inspect the copper fit PNG and both
``*_eigenmode_fields.png`` files beside the script. Check the intended TE10
pattern and confinement before running the second command.

The full comparison writes ``pec_rectangular_waveguide.h5`` and
``copper_rectangular_waveguide.h5``. The plotter writes
``rectangular_waveguide_eigenmode_comparison.png`` and prints the 140 GHz
effective indices, copper attenuation, and wall-to-centre electric-field
ratios. Expect a small tangential electric field at the copper wall and zero
at the PEC wall. Copper's passive forward effective index has negative
imaginary part, corresponding to positive attenuation.

The walls end before the PML in this example. Its short time record samples
the wave before reflections from the ends return. For longer transmission
measurements, continue the guide into an absorber as described in
:ref:`sibc-pml`. Compare wall-to-centre ratios and the complex effective
index quantitatively. The modal pictures are scaled independently.

SurfaceImpedance parameters
===========================

.. include:: _includes/surface_impedance_parameters.rstinc

Metal presets and bulk conductivity
-----------------------------------

Available presets are ``aluminium``, ``copper``, ``gold``, ``molybdenum``,
``palladium``, ``silver``, ``tungsten``, and ``zinc``. Case-insensitive element
symbols and ``aluminum`` are also accepted. Use a supplied conductivity when
you have a suitable bulk value instead of a named preset:

.. code-block:: python

   scene.add(gprMax.SurfaceImpedance(
       id="custom_wall", conductivity=3.2e7,
       fit_frequency_range=(8e9, 12e9), fit_order="auto",
   ))

Both routes fit the same passive good-conductor model. Fitted bands cannot
exceed 300 GHz and must satisfy the good-conductor applicability check. The
model assumes the real conductor is several skin depths thick. These checks
and the fit construction are derived in :ref:`impedance-metal-theory`.

The selected pole count is available as ``fit_pole_count`` and
``fit_result.selected_pole_count``. More poles cost memory and update time;
the automatic setting avoids an unnecessarily high order for a narrow band.
For example, automatic fitting selects two poles over 8--12 GHz at the
default tolerance.
State-space coefficients are internal and cannot be supplied to the public
constructor. They are saved for reproducibility in :ref:`impedance-output`.

Ideal resistance and exact PMC
------------------------------

Use a constant resistance for an idealised boundary experiment:

.. code-block:: python

   scene.add(gprMax.SurfaceImpedance(id="resistive_wall", resistance=50.0))
   scene.add(gprMax.SurfaceImpedance(id="pmc_wall", resistance=float("inf")))

Assign either ID to a solid wall, just as for copper. Use a constant
resistance for a frequency-independent wall. Use a metal preset or
conductivity when the surface resistance should vary with frequency.
Infinite resistance places an ideal magnetic wall (PMC) at the voxel face.
The built-in ``pmc`` volume uses a different field placement and can shift
the reflection plane by half a cell. See :ref:`impedance-pmc-theory` for
the derivation and the reflected-wave comparison.

Equivalent hash commands
------------------------

The same surface models and geometry can be specified with hash commands:

.. code-block:: text

   #surface_impedance: copper_wall preset copper 80e9 200e9 auto 2e-3 y
   #surface_impedance: custom_wall conductivity 3.2e7 8e9 12e9
   #surface_impedance: resistive_wall resistance 50
   #surface_impedance: pmc_wall resistance inf
   #box: 0.10 0.07 0.05 0.20 0.13 0.10 copper_wall n

These are definitions and a geometry fragment, not a complete input file.
For fitted surfaces, the optional final ``y`` enables fit plots during full
runs as well as geometry-only runs. The default, ``n``, writes fit plots
only during geometry-only runs. See :ref:`input-hash-cmds` for the full
command syntax and :ref:`input-api` for the Python constructor reference.

Building geometry
=================

Draw the metal as a solid body and assign it a surface-impedance ID.
Objects are applied in order. For example, draw a metal box first and an
air box second to cut out a waveguide bore. Only the exposed faces of the
finished body carry the surface response. A curved wall becomes a set of
steps on the grid. Refine the mesh until the mode or scattering result of
interest stops changing appreciably.

Supported geometry
------------------

Surface-impedance IDs can be assigned directly to boxes, spheres,
ellipsoids, cylinders and cones (axis-aligned or oblique), finite-thickness
cylindrical sectors, and finite-thickness triangular prisms. Their
boundaries follow the final occupied cells.
A ``FractalBox`` can also use a
surface-impedance ID as its ``mixing_model_id``, but it must set
``n_materials=1`` because one opaque volume cannot contain a graded set of
surface models, and it must be used with a roughness, grass, or water
modifier. For an unmodified single-material volume, use ``Box`` instead.

Assign one scalar ``material_id``. Directional ``material_ids`` and
dielectric smoothing are unavailable on these boundaries. A line alone
has no surface area, so ``Edge`` and ``MagneticEdge`` cannot carry a wall.
A box must occupy at least one cell in each direction.

Opaque sheets
-------------

Use ``Plate`` for a flat wall with zero geometric thickness. A ``Triangle``
with ``thickness=0`` and a ``CylindricalSector`` with equal extents also
accept an impedance. All three sheet shapes must lie in a plane normal to
the x, y or z axis. For example, this screen lies on the plane
:math:`x=12` mm.

.. code-block:: python

   scene.add(gprMax.SurfaceImpedance(id="screen", resistance=50))
   scene.add(gprMax.Plate(p1=(0.012, 0.004, 0.004),
                          p2=(0.012, 0.020, 0.020), material_id="screen"))

For a complete 3D comparison with air and an oblique copper cylinder, run

.. code-block:: console

   python examples/features/impedance_surface/screen_3d/screen_3d.py

The on-axis receiver behind the finite copper screen measures a peak
electric field about 0.296 times the air reference. This includes waves
that travel around the rim. It is a time-domain observation at one probe.

The wall carries independent surface currents on its two sides. Adjacent
materials may differ. Use this approximation when the conductor is
electrically opaque over the operating band and its thickness is small
relative to the geometric detail of interest. A transmissive film requires
a different material model.

Keep a cell on each side of the sheet. In 2D, span the full invariant
dimension. Keep sheets and diagonal contacts outside PML slabs and modal
windows. Place probes in the adjacent cells to distinguish the two sides.
For a probe directly on the sheet, see :ref:`impedance-split-output` for the extra
field traces and their side labels. A PEC backing constrains the field
on its own side. A magnetic dipole or explicit PMC ``MagneticEdge``
cannot drive or clamp an ambiguous normal sample.

**Measuring absorption next to a sheet.** SAR and radiometry use the
electric field on the side facing each tagged cell. Two neighbouring
cells can share an edge coordinate and see different tangential fields.
A receiver on that edge is optional. To check a shield, close the ends
with conductors and compare tagged cells on the two sides. A finite
sheet with exposed ends allows energy to travel around them. Volume
absorption measures loss in the material filling each cell and excludes
power dissipated in the sheet itself.

**Measuring current near a sheet.** A single-cell ``Ix``, ``Iy`` or
``Iz`` loop reads the primary magnetic samples. A leg crossing a
sheet can encounter two different fields at the same coordinate.
For a contour crossing the sheet, record the magnetic components
and inspect their ``ExtraTraces`` datasets. Integrate each part of
the contour using the field on its own side. A leg divided exactly
in half gives each side half the weight. Place the entire loop in
one medium when you need a one-sided current.

Keep electric sources and network terminals off the boundary's tangential
electric edges. Keep all sources and terminals out of the opaque interior
of a volume. gprMax checks the final positions for each shot, including
after ``SrcSteps`` or a ``GPRStudy`` moves a dipole.

To reuse a wall in another scene, keep the geometry export and its paired
JSON material database together. ``GeometryObjectsRead`` restores the
surface model under its original ID. If the destination already defines
that ID, its coefficients must match. See :ref:`impedance-geometry-theory`
for how the imported cells identify the wall.

The volume must occupy at least one cell along every non-empty axis and there
must be at least one retained cell between the complete impedance region and
each non-symmetry domain boundary. The region may extend to a declared PEC or
PMC symmetry plane, or continue uniformly through a longitudinal PML to its
outer boundary, subject to the requirements in :ref:`sibc-pml`.

Voxel-boundary topology
-----------------------

Two impedance voxels can meet diagonally along an edge, as on a narrow
oblique cylinder. The solver uses independent electric fields for
disconnected regions around that edge. A vertex alone carries no shared
field. A face between two excluded volumes carries no surface response.
These rules also apply to contacts between different impedances.

Inspect narrow necks and gaps after rasterization. An intended connection
that became a point contact may change the physics. Refine until the
shape and the measured response converge. See
:ref:`impedance-geometry-theory` for the field updates.

Contacts and symmetry
---------------------

A diagonal dielectric tensor is sampled component by component beside
an impedance wall. Isotropic PEC, PMC, and impedance volumes may touch. PEC forces a shared
tangential electric component to zero regardless of adjacent-object drawing
order. A diagonal PEC/SIBC contact with separating retained cells produces
a warning; face-sharing contacts do not. Use isotropic materials: directional PEC/PMC
mixtures at an impedance boundary are rejected.

Legacy PMC contacts keep their existing reflection-plane limitation. They
do not turn an adjacent impedance surface into an exact PMC. For a wall at
the voxel face, use infinite surface resistance as described above.

PEC and PMC ``SymmetryBoundary`` planes are supported on all six domain
faces, including intersecting planes. The geometry must also be valid after
reflection across the symmetry plane. No artificial end cap is introduced
where the excluded volume meets it. See :ref:`impedance-geometry-theory`
for the component constraints and retained-area treatment.

Run the contact example to inspect its geometry and contact-field traces:

.. code-block:: console

   python examples/features/impedance_surface/pec_pmc_contacts/pec_pmc_contacts.py --output-dir results/contacts
   python examples/features/impedance_surface/pec_pmc_contacts/pec_pmc_contacts.py --symmetry pmc --output-dir results/symmetry

Use ``--symmetry pec`` for the corresponding PEC plane.

Two-dimensional models
----------------------

Use ``DomainMode(mode="TE")`` or ``DomainMode(mode="TM")`` and
``float("inf")`` for the domain's invariant extent. Extrude the impedance
geometry through that entire dimension. gprMax supports all three choices
of invariant axis; the geometry cannot vary across its synthetic storage
layers. Those layers do not represent a physical thickness. Modal power in
2D is reported per metre along the invariant direction.

Time step and supported solver configurations
=============================================

.. _impedance-automatic-timestep:

Automatic time-step margin
--------------------------

Declaring a ``SurfaceImpedance`` limits the FDTD stability factor to
**0.99**, even if no object ultimately uses the surface. A requested factor
of 1 becomes 0.99. A smaller value such as 0.8 stays at 0.8. If the cap
changes the time step, the build log gives the value used by the run.

To request more margin, use the existing command:

.. code-block:: python

   scene.add(gprMax.TimeStepStabilityFactor(f=0.9))

The equivalent hash command is ``#time_step_stability_factor: 0.9``. A time window
in seconds keeps its duration and adjusts the iteration count. A window
specified as an iteration count instead becomes shorter in physical time.
Use the same explicit factor in comparative PEC runs if samples must share
the same physical times.

The cap provides a margin at the CFL endpoint. The clipped-circulation
analysis is in :ref:`impedance-stability-theory`. Custom PML profiles have
a separate stability condition described in :ref:`pml-higher-order-stability`.

Supported solver configurations
-------------------------------

The CPU, CUDA and Apple Metal FDTD solvers support SIBC walls on the
main grid in 3D and all 2D TE/TM orientations. The same scene, fit band
and port setup work on all three backends. On Apple silicon, select
Metal in single precision with

.. code-block:: python

   gprMax.run(scenes=[scene], metal=True, gpu_precision="single")

For CUDA, use ``gprMax.run(scenes=[scene], gpu=[0])``. Both GPU backends
keep the surface currents and bulk polarization histories on the device
throughout time stepping. They also keep the extra fields on the device.
The HDF5 group ``/surface_impedance_models`` records ``SheetFaceCount``,
``ExtraElectricSamples`` and ``ExtraMagneticSamples``. The initial fit and frequency-domain mode
computation run on the host.

For a 2D A-scan over a buried copper cylinder, run

.. code-block:: console

   python examples/features/impedance_surface/copper_cylinder_2d/copper_cylinder_2d.py --mode TM --metal

Use ``--mode TE`` for a magnetic line source and an axial H receiver.
Replace ``--metal`` with ``--gpu 0`` for CUDA or omit the device flag for CPU.

The following configurations are unsupported.

* the OpenCL field solver;
* MPI domain decomposition and subgrids;
* thin wires in the same grid;
* an impedance boundary which changes along a PML absorption direction;
* a lumped electric source, rational-network terminal, or transmission-line edge
  which overlaps a boundary electric edge;
* a directional PEC/PMC material mixture immediately outside the boundary.

An axial discrete plane wave is unsupported because it samples the completed
geometry to construct its layered auxiliary line. A homogeneous vector/angle
discrete plane wave is supported only when the complete impedance boundary is
strictly inside its total-field/scattered-field box. In 2D this clearance
applies to both in-plane axes. Use ``float("inf")`` on the invariant axis
for both corners of the box.

Measure loss in a waveguide
===========================

Once the wall material and mesh are set, check the port aperture and
termination. Compare the transmitted power to an otherwise identical
perfectly conducting guide.

.. toctree::
   :maxdepth: 1

   impedance_waveguides

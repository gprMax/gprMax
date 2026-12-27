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

Compare the same rectangular guide with PEC and copper walls. For copper,
the surface current produces a tangential electric field at the wall and
attenuates the travelling mode. The PEC case provides a reference for both
effects.

In this fragment, ``scene`` contains the domain and mesh. The coordinates
``lower`` and ``upper`` are opposite corners of a finite-thickness wall.
The complete script below supplies the geometry.
Lengths are in metres, frequencies in Hz, and conductivity in S/m.

.. code-block:: python

   scene.add(gprMax.SurfaceImpedance(
       id="copper_wall", preset="copper",
       fit_frequency_range=(80e9, 200e9),
       fit_order="auto", fit_tolerance=2e-3, plot_fit=True,
   ))
   scene.add(gprMax.Box(
       p1=lower, p2=upper, material_id="copper_wall", averaging="n",
   ))

The model measures 130--150 GHz. The wider 80--200 GHz fit covers its pulse
and modal anchors; a fit band is the range over which the boundary model is
accurate, not the list of output frequencies. gprMax also checks the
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

   python examples/features/impedance_surface/screen_3d.py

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

   python examples/features/impedance_surface/pec_pmc_contacts.py --output-dir results/contacts
   python examples/features/impedance_surface/pec_pmc_contacts.py --symmetry pmc --output-dir results/symmetry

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

   python examples/features/impedance_surface/copper_cylinder_2d.py --mode TM --metal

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

.. _sibc-port-aperture:
.. _choosing-the-port-aperture-for-an-impedance-guide:

Where to place the port and how large to make it
================================================

Place the port across a straight part of the guide. Look along the direction
the wave travels. The port aperture is the rectangular area in which gprMax
calculates the mode, shown by the dashed line in the figures. The port cannot
sit at an end cap or a step where the wall or the material beside it changes
between the grid cells immediately before and after the port plane.

The artificial edge of the rectangle acts as a perfect electric conductor
(PEC). A lossy wall exactly on that edge therefore contributes no wall loss
there in the port calculation. The same happens wherever a wall needs a
field sample outside the rectangle. gprMax reports this replacement when it builds the model. To include a wall's loss, extend the rectangle
at least one grid cell into the opaque metal beyond that surface.

.. figure:: ../../images_shared/sibc_eigenmode_microstrip.png
   :alt: Microstrip cross-section with a rectangular modal window cutting across a copper SIBC ground plane.
   :width: 90%

   **Microstrip.** Include the strip, the substrate and the air around the
   strip where the field spreads out. Extend the rectangle below the top of
   the ground plane. Its sides can cut through a wide ground plane, but a
   narrow window omits some ground loss and fringing field. Keep the metal
   dimensions fixed and widen only the port. Compare the real and imaginary
   parts of the effective index and the measured reflection and transmission.

.. figure:: ../../images_shared/sibc_eigenmode_rectangular_guide.png
   :alt: Rectangular SIBC waveguide with a modal window extending into opaque metal beyond each wall.
   :width: 80%

   **Rectangular waveguide.** Include the air opening and one cell of metal
   beyond each of the four inner wall surfaces. If the rectangle ends at
   the air opening, its PEC edges remove the wall loss from the port mode
   and from the auxiliary guide when ``matched=True``.

.. figure:: ../../images_shared/sibc_eigenmode_cylindrical_guide.png
   :alt: Cylindrical SIBC waveguide inside a rectangular modal window with opaque padding around the curved wall.
   :width: 75%

   **Cylindrical waveguide.** Fit the circular opening inside the rectangle
   and leave metal between the curved wall and each side of the rectangle.
   The grid represents the curve as steps. Refine the transverse mesh and
   compare the mode and S-parameters to see how much those steps matter.

.. _sibc-pml:
.. _continuing-the-guide-into-an-absorber:

How to end the guide without a strong reflection
================================================

If the guide ends before the absorbing layer, a pulse can reflect from its
end and return to the port during the measurement. For a guide
that should continue beyond the model, choose one of two terminations.

* **Domain PML.** Draw the straight guide through the perfectly matched layer (PML)
  to the outer boundary. Leave no gap at that end. For a microstrip, carry
  the finite-thickness strip, ground, substrate and air through the layer
  with the same cross-section. Keep the metal ends clear of any side PML.
* **Matched port.** Set ``matched=True`` on the
  :ref:`eigenmode port <virtual-waveguide>`.
  gprMax copies the port cross-section into an auxiliary guide. A port
  intersecting surface-impedance edges must lie on an internal Yee plane
  with uniform walls and host materials on both sides. Any wall loss omitted
  at the port rim is also omitted from the extension.

The following limits affect how you draw the termination.

* **Changes inside the PML.** A wall cannot end, turn across the absorption
  direction, change impedance or meet a step inside the layer. Keep the
  cross-section unchanged along each direction in which the PML absorbs,
  including the neighbouring cells used by the field update. Different
  materials can still sit side by side, as air and substrate do in a
  microstrip. For a dispersive substrate, use
  ``DispersiveAveraging(enabled=True)`` to sample the bulk and wall
  interfaces consistently.
* **Material limits.** Active impedance walls and anisotropic material at
  a wall inside the PML are unsupported. In a matched port's auxiliary
  guide, all materials in the field region must be isotropic. Electric and
  magnetic conductivities must be finite and nonnegative. High-frequency
  relative permittivity and permeability must be finite and positive.
  Ordinary loss and electrical dispersion (Debye, Lorentz, Drude or their
  mixtures) are allowed under these conditions.
* **PMC symmetry cuts.** Use a direct port and a domain PML when a perfect
  magnetic conductor (PMC) symmetry plane cuts through the open part of the port or a wall carrying
  surface current. A matched port cannot handle that cut. Its edge can
  meet a PMC plane only where every affected electric sample lies in PEC
  or inside an opaque impedance volume. In 2D apply the port-edge rule
  along the physical transverse direction.
* **Internal absorbers.** If you draw a ``PMLSlab`` inside the model,
  extend it sideways into the metal. A slab that stops exactly at the wall
  can miss electric or magnetic samples and be rejected.

These terminations use the CPU, CUDA or Metal main grid. Subgrids and MPI
domain decomposition are unsupported for this coupling. The usual
source clearance and surface fit-band limits still apply. For runnable
2D port examples and a microstrip comparison with a longer line, use

.. code-block:: console

   python examples/features/impedance_surface/matched_port_2d.py --mode TM --wall pmc
   python examples/features/impedance_surface/matched_port_2d.py --mode TE --wall foster --metal
   python -m testing.validation.impedance_surface.validate_microstrip_pml --host all

.. _custom-pml-errors:

If a custom PML profile is rejected
-----------------------------------

HORIPML and MRIPML allow one or two CFS terms for this coupling. Some
two-term HORIPML profiles are unstable. If the build reports an unstable
profile at an electric or magnetic sample, use one CFS term. Reducing the
time step cannot fix that profile. For the specific two-term case with unit
kappa and an unshifted first factor, :ref:`pml-higher-order-stability` gives
the conditions for setting the second alpha grading to ``1.1 * sigma1``.
Passing the profile check alone cannot establish stability for every geometry
and material. Use ``None`` for automatic PML conductivity. An explicit zero
sets the conductivity to zero. The coupling equations and comparisons with
physical guide extensions are in :ref:`impedance-pml-theory`.

.. _checking-the-fit-and-the-measured-response:

How to check wall loss, reflection and transmission
===================================================

1. **Check the wall model before running FDTD.** For a fitted wall such as
   copper, the fit plot compares the impedance used in the simulation with
   the target surface impedance. Look for agreement over the frequencies
   where the pulse carries energy and at every port anchor (a frequency where
   the port mode is solved). If the build
   reports a frequency outside the fit band, follow
   :ref:`impedance-fit-band-help`. The output file records the fitted model,
   coefficients and time step in :ref:`impedance-output`.
2. **Check where the loss comes from.** View the port field on the grid
   geometry. Widen the port with the metal geometry fixed and compare the
   attenuation. A change can mean the smaller port cut off lossy wall or
   fringing field. Then refine the mesh with the port size fixed to check
   the wall shape. To test the fitted impedance or the interpolation of port
   fields between anchors, tighten the fit tolerance or add anchors in
   separate runs. Compare each run with the original to see which change affects the loss.
3. **Check the time record before reading the S-parameters.** Record long
   enough for the pulse and the guide response to decay. Look for a second
   pulse returning from the feed end. If it falls inside the measurement
   window, the reported reflection includes that return. For power-wave
   reflection and transmission, use only frequencies where the power-validity
   mask is true and the scattering coefficient is finite. See
   :ref:`eigenmode-results` for the output fields.

Interpreting build and measurement problems
-------------------------------------------

``non-passive on the discrete band``
    The fitted wall has negative resistance at a frequency checked by the
    time-domain solver. For a passive model, report this fit failure with
    the model input and fit band.

.. _impedance-fit-band-help:

``frequency is outside ... fit band``
    Widen the preset or conductivity fit band to include the reported
    frequency. Each anchor must fit inside the band both at its physical
    frequency and at the frequency used by the discrete-time impedance
    model (the bilinear-warped frequency). Near the Nyquist limit the
    latter can be much higher. A smaller time step reduces the difference.

``Keep impedance sheets and diagonal impedance contacts outside ...``
    Move the sheet or contact out of the absorbing slab or port
    cross-section. A uniform volume wall can continue through a compatible
    PML and intersect a compatible port as described above.

``must have at least one retained cell`` or PML intersection
    If the wall reaches an ordinary domain edge, move it inward to leave
    at least one cell outside the impedance volume. A wall may meet a
    declared PEC or PMC symmetry face or run straight through an end PML.
    For a wall inside a PML, check the material and slab limits in
    :ref:`sibc-pml`.

``eigenmodes require a propagation-invariant boundary``
    Move the port away from the step or end cap. The grid cells on either
    side of the port plane must show the same wall and surrounding material.
    Check the size of the port rectangle against :ref:`sibc-port-aperture`.

Unexpected gain or positive ``Im(n_eff)``
    For a passive forward mode, wall loss gives a negative imaginary part
    of the effective index with the :math:`e^{+j\omega t}` and
    :math:`e^{-j\beta w}` convention. Check that you selected the forward
    mode and used the same sign convention in your comparison. Also check
    that the surface impedance is passive and the wall normal points from
    the metal into the dielectric.

Large source-plane reflection
    Look for a pulse returning from the end of the guide. If it reaches
    the port inside the measurement window, check the termination in
    :ref:`sibc-pml`. If the reflection persists, check that the source and
    monitor anchors span the pulse band, the guide is straight and uniform
    at the port, and the port rectangle leaves room for the wall and field.
    Refine the mesh and compare again.

Metal result disagrees with measurement
    Metal presets assume a smooth, thick conductor. Thin plating and surface
    roughness are outside that model. Check whether the real conductor is
    several skin depths thick and whether its temperature, purity, alloy
    composition and magnetic permeability match the assumed material.


.. seealso::

   :doc:`impedance_surfaces_theory` contains the boundary and ADE equations,
   clipped-field update, stability analysis, and validation evidence.

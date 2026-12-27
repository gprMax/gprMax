***************************************
Measure wall loss in an impedance guide
***************************************

Use the copper and PEC pair in :doc:`impedance_surfaces` as a control.
Keep both ports and their reference planes fixed between runs. Inspect
reflection as well as transmission before attributing a change to loss.

.. contents:: On this page
   :local:
   :depth: 1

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

   python examples/features/impedance_surface/matched_port_2d/matched_port_2d.py --mode TM --wall pmc
   python examples/features/impedance_surface/matched_port_2d/matched_port_2d.py --mode TE --wall foster --metal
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

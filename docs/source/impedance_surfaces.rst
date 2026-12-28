.. _impedance-surfaces:

********************************************
Surface impedance on volumes and sheets
********************************************

Use a surface impedance boundary condition (SIBC) to model loss in an
electrically opaque conductor without resolving its skin depth. The grid
still needs to resolve the shape of the wall and the fields around it.
Choose a volume to exclude the metal interior or a sheet to keep the
materials on both sides. Both block transmission through the metal.
Waves can still diffract around its ends.

Start with the copper block below. To adapt it, choose a
:ref:`surface model <impedance-parameters>`, check the
:ref:`geometry and contacts <impedance-geometry>` and set the
:ref:`time step <impedance-automatic-timestep>`. For waveguides, check
the :ref:`port aperture <sibc-port-aperture>` before measuring loss.

The geometry and time-step rules here apply to the FDTD Yee grid.
For fitted DGTD meshes, see :ref:`dgtd-impedance2d` and
:ref:`dgtd-geometry`. The :doc:`theory guide <impedance_surfaces_theory>`
derives the Yee updates and reports validation results.

.. contents:: On this page
   :local:
   :depth: 1

First copper model
==================

How much does a copper obstacle change a reflected pulse? First define
a copper surface with ``SurfaceImpedance`` and use its ID as the box's
``material_id``. Then compare the result with a perfect electric
conductor (PEC). All lengths are in metres and all times in seconds.

The z-directed source launches a pulse from x = 30 mm. A probe at 45 mm
records the incident wave and the return from the front of the block
at 60 mm. The 4 mm gaps above and below the block let the wave diffract
around its ends. Only the left and right boundaries have a perfectly
matched layer (PML) to absorb outgoing waves.

Save the block below as ``copper_block.py`` or download
:download:`copper_block.py <../../examples/features/impedance_surface/copper_block.py>`.
Run ``python copper_block.py`` in an empty directory with gprMax installed.
The receiver trace is in ``cu.h5``.

.. code-block:: python

   from math import inf
   import gprMax as g

   scene = g.Scene()
   scene.add(g.Domain(p1=(0.080, 0.040, inf)))
   scene.add(g.DomainMode("TM"))
   scene.add(g.Discretisation(p1=(0.001,) * 3))
   scene.add(g.PMLThickness(thickness=(8, 0, 0, 8, 0, 0)))
   scene.add(g.TimeStepStabilityFactor(0.99))
   scene.add(g.TimeWindow(time=1.5e-9))

   scene.add(g.SurfaceImpedance(
       id="cu", preset="copper", fit_frequency_range=(1e9, 15e9),
       fit_order="auto", fit_tolerance=2e-3, plot_fit=False,
   ))
   scene.add(g.Box(p1=(0.060, 0.004, 0), p2=(0.064, 0.036, inf),
                   material_id="cu", averaging="n"))

   scene.add(g.Waveform(wave_type="ricker", amp=1, freq=5e9, id="pulse"))
   scene.add(g.HertzianDipole((0.030, 0.020, inf), "z", "pulse"))
   scene.add(g.Rx((0.045, 0.020, inf), outputs=["Ez"]))

   g.run(scenes=[scene], outputfile="cu", cpu_precision="double")

**Run the PEC reference.** Make these changes to a copy of the script.
Remove the copper fit, assign the built-in PEC material and save the
second run under a different name.

.. code-block:: diff

   - scene.add(g.SurfaceImpedance(
   -     id="cu", preset="copper", fit_frequency_range=(1e9, 15e9),
   -     fit_order="auto", fit_tolerance=2e-3, plot_fit=False,
   - ))

   -                 material_id="cu", averaging="n"))
   +                 material_id="pec", averaging="n"))

   - g.run(scenes=[scene], outputfile="cu", cpu_precision="double")
   + g.run(scenes=[scene], outputfile="pec", cpu_precision="double")

**Compare the traces.** Run this block in the directory containing
both output files.

.. code-block:: python

   import h5py
   import numpy as np

   with h5py.File("cu.h5") as output:
       cu = output["rxs/rx1/Ez"][:]
       dt_cu = output["rxs/rx1/Ez"].attrs["SampleInterval"]
   with h5py.File("pec.h5") as output:
       pec = output["rxs/rx1/Ez"][:]
       dt_pec = output["rxs/rx1/Ez"].attrs["SampleInterval"]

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

.. _impedance-parameters:

Choose a surface model
======================

Choose **one** way to specify the wall.

* For a known metal, set ``preset``. For measured bulk conductivity in
  **S/m**, set ``conductivity``. Both require a fit band in Hz.
* For a constant surface resistance in **Ω**, set ``resistance`` and
  omit the fit options. Use positive infinity for an exact magnetic
  wall at the voxel face.

The Python fragments in this section assume
``import gprMax as g`` and an existing ``scene``. For complete models, see
the :ref:`worked examples <impedance-examples>` at the end of this guide.

.. begin surface_impedance_parameters

.. list-table:: SurfaceImpedance arguments
   :class: api-parameters
   :header-rows: 1
   :widths: 30 20 50

   * - Argument
     - Default
     - Meaning and constraints
   * - ``id``
     - Required
     - Unique identifier shared with the bulk material namespace. Avoid ``+`` and the reserved ``__impedance_`` prefix.
   * - ``preset``
     - None
     - Name or chemical symbol of a bulk metal. Supply exactly one of ``preset``, ``conductivity`` and ``resistance``.
   * - ``conductivity``
     - None
     - Positive finite bulk conductivity in S/m for a good-conductor fit.
   * - ``resistance``
     - None
     - Positive surface resistance in Ω. Use ``float("inf")`` for PMC at the voxel face or the built-in ``pec`` material for zero impedance. Omit all fit options for constant resistance.
   * - ``fit_frequency_range``
     - Required for a fit
     - Increasing pair ``(fmin, fmax)`` in Hz with ``0 < fmin < fmax <= 300e9``. Cover the excitation and :ref:`modal anchors <impedance-fit-band-help>`.
   * - ``fit_order``
     - ``"auto"``
     - Use the smallest pole count from 1 through 64 that meets the tolerance. An integer in that range fixes the count.
   * - ``fit_tolerance``
     - ``2e-3``
     - Positive finite bound on the maximum relative impedance error (0.2% by default). A missed tolerance stops automatic fitting and produces a warning for a fixed order.
   * - ``plot_fit``
     - ``False``
     - Geometry-only runs always write a fit PNG for a fitted model. ``True`` also writes it during full runs.

.. end surface_impedance_parameters

Metal presets and bulk conductivity
-----------------------------------

The presets describe smooth, nonmagnetic bulk metal at 293 K. Choose
from ``aluminium``, ``copper``, ``gold``, ``molybdenum``,
``palladium``, ``silver``, ``tungsten``, and ``zinc``. Case-insensitive element
symbols and ``aluminum`` are also accepted. For a measured
bulk conductivity, supply the value in S/m.

.. code-block:: python

   scene.add(g.SurfaceImpedance(
       id="custom_wall", conductivity=3.2e7,
       fit_frequency_range=(8e9, 12e9), fit_order="auto",
   ))

Both routes fit the same passive good-conductor model. Fitted bands cannot
exceed 300 GHz and must satisfy the good-conductor applicability check. The
model assumes the real conductor is several skin depths thick. These checks
and the fit construction are derived in :ref:`impedance-metal-theory`.

Read the selected order from ``fit_pole_count`` or
``fit_result.selected_pole_count`` on the fitted object. Automatic fitting
selects two poles over 8–12 GHz at the default tolerance. See
:ref:`impedance-fields` for the storage cost. The solver generates the
state-space coefficients internally and records them in
:ref:`impedance-output`. The constructor accepts no custom coefficients.

Ideal resistance and exact PMC
------------------------------

The following definitions give a 50 Ω wall and a perfect magnetic
conductor (PMC). A finite, constant resistance produces a warning at
build time because it omits the frequency dependence and reactance of
a real conductor. Use a fitted model to predict metal loss.

.. code-block:: python

   scene.add(g.SurfaceImpedance(id="resistive_wall", resistance=50.0))
   scene.add(g.SurfaceImpedance(id="pmc_wall", resistance=float("inf")))

Assign either ID to a solid wall, just as for copper. Infinite resistance
places the magnetic wall at the voxel face.
The built-in ``pmc`` volume uses a different field placement and can shift
the reflection plane by half a cell. See :ref:`impedance-pmc-theory` for
the derivation and the reflected-wave comparison.

Equivalent hash commands
------------------------

In a hash input file, define the models before assigning a wall.

.. code-block:: text

   #surface_impedance: copper_wall preset copper 80e9 200e9 auto 2e-3 y
   #surface_impedance: custom_wall conductivity 3.2e7 8e9 12e9
   #surface_impedance: resistive_wall resistance 50
   #surface_impedance: pmc_wall resistance inf
   #box: 0.10 0.07 0.05 0.20 0.13 0.10 copper_wall n

The example above is a fragment of an input file.
For fitted surfaces, the optional final ``y`` enables fit plots during full
runs as well as geometry-only runs. The default, ``n``, writes fit plots
only during geometry-only runs. See :ref:`input-hash-cmds` for the full
command syntax and :ref:`input-api` for the Python constructor reference.

.. _impedance-geometry:

Draw the conductor on a Yee grid
=================================

Choose a volume or a sheet
--------------------------

**Volume.** Use a volume when the thickness or the shape of the conductor
matters. Assign the surface ID to ``material_id``. The last volume drawn at
each cell wins. For example, draw a copper box and then overwrite its
centre with a smaller air box to form a hollow guide. Only exposed faces
of the final set of copper cells carry current. A face shared by two
opaque volumes has no surface update, even if their impedances differ.

Check the geometry at the grid resolution you intend to use.

* A volume must have a resolved cross-section. Curves and slanted walls
  follow the voxel steps. A thin helical wire, a narrow bore or a small
  gap can disappear on a coarse grid. Inspect the final cells and refine
  until the measured response converges.
* A ``Triangle`` needs positive thickness to form a volume. For a
  ``CylindricalSector``, the axial limits must differ. With zero thickness
  these commands produce sheets.
* For a modified ``FractalBox``, use the surface ID as ``mixing_model_id``
  and set ``n_materials=1``. Apply a roughness, grass or water modifier.
  Use ``Box`` for an unmodified block.

**Sheet.** Use a sheet when a metal screen is electrically opaque but
its thickness is negligible at the grid scale. A sheet leaves the bulk
material in each adjacent cell intact. The fields on opposite sides can
differ. Use ``Plate``, a ``Triangle`` with ``thickness=0``, or a
``CylindricalSector`` with equal axial extents. Each face must be normal
to x, y or z. This fragment puts a 50 Ω screen at x = 12 mm.

.. code-block:: python

   scene.add(g.SurfaceImpedance(id="screen", resistance=50))
   scene.add(g.Plate(p1=(0.012, 0.004, 0.004),
                     p2=(0.012, 0.020, 0.020), material_id="screen"))

Keep one cell on each side of the sheet along its normal. If it coincides with
an exposed face of an impedance volume, the volume already supplies the
wall. Both IDs must agree. A sheet buried between two excluded cells has
no effect. Keep sheets and diagonal impedance contacts outside PML slabs
and eigenmode port windows.

Geometry and material limits
----------------------------

An ``Edge`` or ``MagneticEdge`` alone has no surface area. A general tilted zero-thickness sheet is unsupported.
Each surface uses one scalar impedance. Directional ``material_ids`` and
dielectric smoothing cannot represent the wall. For transmission through a thin
film or coupling between its faces, use a model that resolves the
fields through the layer.

Check placement and contacts
----------------------------

#. **Leave room at the domain boundary.** Keep at least one cell between
   the volume and each ordinary domain face. A volume may meet a declared
   PEC or PMC symmetry plane or continue uniformly through a longitudinal
   PML to the outer boundary. See :ref:`sibc-pml`.
#. **In 2D, extrude the entire cross-section.** Use ``DomainMode("TE")`` or
   ``DomainMode("TM")`` with ``float("inf")`` on the invariant axis. Both
   the conductor and the surrounding materials must be uniform along that
   axis. A sheet must span it. In 2D modal power is per metre along the
   invariant axis.
#. **Inspect point and edge contacts.** Two voxels touching at a vertex
   share no field sample there. Two opaque voxels touching diagonally
   along an edge can separate the dielectric into independent regions.
   A corner can therefore change both field connectivity and current
   paths. Check that the discretised contact is intentional.
#. **Check the neighbouring materials.** A diagonal dielectric tensor
   is sampled by component. Use isotropic conductors for PEC or PMC
   contacts. Directional PEC/PMC mixtures at a wall are rejected.
   A PEC voxel clamps the tangential electric field to zero in its
   connected region. A sheet or two diagonal impedance voxels can
   separate the opposite region, leaving its field independent.
   To clamp all regions at the shared edge, draw a PEC ``Edge`` or
   ``Plate`` there after the volumes.
   A diagonal PEC/impedance contact with two separating cells produces
   a warning. A ``pmc`` volume retains its usual reflection plane.
   For an exact magnetic wall at a voxel face, use infinite resistance.
#. **Check symmetry.** PEC and PMC ``SymmetryBoundary`` planes can meet
   a volume on any face, including intersecting planes. Inspect the
   reflected geometry. Cutting through a volume at the symmetry plane
   creates no end cap.

To reuse a wall, keep the exported geometry and its paired JSON material
database together. ``GeometryObjectsRead`` restores the original surface ID.
If the destination already defines that ID, the entire stored definition
must match, including the fit band, tolerance and plotting setting.
Avoid redefining the imported surface. See :ref:`impedance-geometry-theory`
for the representation on disk.

.. _impedance-fields:

Count field samples and surface states
======================================

The build log reports boundary electric edges and surface-current ports.
The HDF5 output records the extra electric and magnetic sample counts.
A flat wall needs a current update even when both extra counts are zero.

When does a field split?
------------------------

Look along a Yee electric edge. Four cells surround it. Remove the
opaque cells and block connections across sheet faces. Each connected
group of remaining cells can carry its own tangential electric field.
One value occupies the ordinary Yee array. Additional values at the same
coordinate are extra field degrees of freedom. The solver stores them
only where the geometry separates the fields.

* A flat volume wall and an ordinary staircase corner each leave one
  connected group. The electric field uses its usual storage.
* Two diagonally opposite opaque cells leave two disconnected groups.
  They require one extra electric value. A single contact at a vertex
  creates none.
* Inside a flat sheet, the two sides have independent tangential electric
  fields. At its free rim the cells connect around the end, so the
  electric field can be shared. Four sheet faces meeting along one edge
  can give four independent values, three of them extra.
* An exposed sheet also splits the **normal magnetic field** into two
  values, one per adjacent cell, when that component is active. This
  adds one magnetic value per such face in 3D and 2D TM. In 2D TE the
  magnetic field points along the invariant axis, so a sheet adds no
  normal magnetic sample.

The regression test checks field separation for all 256 combinations of
cell occupancy and sheet cuts around one edge. A complete structure
can still violate the
:ref:`placement rules <impedance-geometry>` or lose a narrow gap on a
coarse mesh. The :ref:`derivation <impedance-geometry-theory>` explains
how field constraints affect the count.

What costs memory and time?
---------------------------

Each active boundary electric equation has one or two **surface-current
ports**. Here a port is a local contribution to the field update, distinct
from a waveguide source or monitor. Adjacent portions of the same wall
with the same normal and impedance combine. At a corner a single electric
field can drive currents on two faces.

A fitted metal stores one real history value per pole **for each current
port**. A constant resistance, including infinite resistance, has no
pole history. The coefficients are shared by all ports using the same
model. Each time step updates the boundary fields and pole histories.
Dispersive material beside the wall adds its own polarization history.

For the first copper program, the log reports 72 boundary electric
equations and 76 surface-current ports. Each of the four corners needs
a second current. With seven fitted poles the current history uses
:math:`76 \times 7 = 532` real values, or 4,256 bytes in double precision.
There are no extra E or H samples. To inspect the compiled model, run
this after the first program.

.. code-block:: python

   import h5py

   with h5py.File("cu.h5", "r") as result:
       models = result["surface_impedance_models"]
       for key in ("SheetFaceCount", "ExtraElectricSamples", "ExtraMagneticSamples"):
           print(key, models.attrs[key])
       for model in models.values():
           if model.attrs["UsedByCompiledBoundary"]:
               print(model.attrs["ID"], "poles", model.attrs["Order"])

For several surface models, sum each model's current-port count times
its own order. The log gives aggregate counts. The HDF5 file records
the orders and extra field counts, without a per-port geometry map.
Each extra field sample costs one real value, four bytes in single
precision or eight in double. These counts exclude update coefficients,
indices, output buffers and the ordinary Yee arrays. The build's memory
estimate allows for those costs and can overestimate a smooth wall.
A matched port also advances its own auxiliary guide. See
:ref:`impedance-output` for the stored model and :ref:`impedance-storage`
for the update and storage formulas.

Choose a field sample
---------------------

At a split edge or face, an ordinary receiver dataset holds the primary
trace. Its ``ExtraTraces`` attribute points to the other traces at the same
coordinate. An ordinary probe has no such attribute. See
:ref:`impedance-split-output` for Python code to read both sides and
identify them by their region masks.

**Current and absorption.** A single-cell ``Ix``, ``Iy`` or ``Iz`` loop
reads the primary magnetic samples. Keep the loop on one side. For a
contour crossing a sheet, integrate the magnetic field separately on
each side, weighting each part by its length. SAR and radiometry use
the electric field facing each tagged cell. They measure absorption in
the cell material and exclude power dissipated in the wall.

.. _impedance-setup:

Set up the FDTD run
===================

.. _impedance-automatic-timestep:

Align the time steps
---------------------

Declaring a ``SurfaceImpedance`` on the FDTD scene caps the stability
factor at **0.99**, even when no object ultimately uses the surface.
Importing geometry that declares a surface applies the same cap.
If you declare it on a DGTD subgrid, the cap applies to the
host grid only when host geometry references that surface ID.
The build log reports any reduction. A smaller requested value remains unchanged.
For example, use the following setting for additional margin.

.. code-block:: python

   scene.add(g.TimeStepStabilityFactor(f=0.9))

The hash equivalent is ``#time_step_stability_factor: 0.9``. A time window
in seconds adjusts the number of iterations to keep the same duration.
A fixed iteration count gives a shorter record when the step decreases.
Use the same explicit factor in a PEC control run to align the samples.
See :ref:`impedance-stability-theory` for the CFL margin. Custom PML
profiles have a separate :ref:`stability condition <pml-higher-order-stability>`.

Place sources and ports
-----------------------

Keep sources and network terminals outside opaque volumes. A voltage
source, Hertzian dipole, transmission line or network terminal cannot
write to a boundary tangential electric edge. A magnetic dipole or an
explicit PMC ``MagneticEdge`` cannot occupy the normal magnetic sample of
a sheet. gprMax checks dipoles at their final positions for each run.
When ``SrcSteps`` or a ``GPRStudy`` moves a dipole before the first
requested run, its unused starting position may lie on the sheet.

For plane-wave scattering, use a vector or angle specification with a
homogeneous background. Enclose the entire impedance boundary strictly
inside the total-field/scattered-field box. In 2D the clearance applies
to the two physical axes. Use ``float("inf")`` on the invariant axis at
both corners. An axial discrete plane wave samples the geometry to build
a layered auxiliary line and is incompatible with these walls.

Choose a solver
---------------

FDTD supports surface impedance on the CPU, CUDA and Apple Metal main
grid in 3D and all 2D TE/TM orientations. Use ``gpu=[0]`` for CUDA or
``metal=True`` for Apple Metal in ``g.run``. Metal uses native single
precision by default. Setting ``gpu_precision="double"`` selects a hybrid
Metal/OpenMP solve. Metal evaluates the sparse edge and split-field
updates using software binary64 arithmetic, which can be considerably
slower. The GPU calculates modal increments. The CPU applies them to
the shared wall histories and handles PML.
The fit and discrete passivity check run on the CPU. Ports that share
the same wall coefficients and time step reuse the check across anchors.
Set ``mode_solver="cuda"`` or ``mode_solver="metal"`` on a port for the GPU
:ref:`aperture solve <eigenmode-port-cuda>`. During GPU time stepping the
extra fields, surface currents and bulk polarization histories stay on
the device. With :ref:`convergence stopping <shared-convergence>`,
both GPU backends check the energy and wall activity of the main grid
and its auxiliary guides on the device.

OpenCL, MPI domain decomposition, FDTD subgridding and thin wires on
the same grid are unsupported for Yee impedance walls. The
DGTD solver uses a separate implementation. Define the surface inside the
DGTD region. See :ref:`3D antenna models <dgtd-antenna>`,
:ref:`dgtd-impedance2d` and the :ref:`coupled horn <dgtd-subgrid-horn>`.

The :ref:`buried cylinder example <impedance-cylinder>` runs on the CPU,
CUDA or Apple Metal.

Measure wall loss in a waveguide
=================================

Choose how the guide ends at each :ref:`eigenmode port <virtual-waveguide>`.

* **Matched port.** Set ``matched=True`` on an internal Yee plane where
  the impedance walls end. Point ``direction`` into the device. gprMax
  extends the walls and filling on the device side into an auxiliary
  guide with its own absorber. The main grid can contain air behind
  the port.
* **Direct port.** Set ``matched=False`` and keep the cross-section
  uniform across the port plane. To absorb the outgoing wave, continue
  the physical guide :ref:`through the domain PML <sibc-pml>`.

For either choice, use a volume for the wall. Keep impedance sheets
and diagonal impedance contacts outside the modal window.

The :ref:`2D matched guide <impedance-matched-guide>` compares four wall
models. The :ref:`3D copper guide <impedance-waveguides>` uses a PEC
control to measure attenuation per metre.

.. _sibc-port-aperture:
.. _choosing-the-port-aperture-for-an-impedance-guide:

Size the port aperture
----------------------

The dashed rectangle in each figure encloses the modal calculation.
Its artificial outer edge acts as PEC. Extend the window **at least
one grid cell into the opaque metal** past each surface whose loss
you want to include. If the window ends exactly at the surface, gprMax
warns that the mode calculation omits its loss. If the window omits a
magnetic sample needed by a wall inside it, the build stops. Widen
the window to include that sample.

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

Continue a guide through the domain PML
----------------------------------------

For a direct port with a physical continuation, extend the guide
through the domain PML to the outer boundary. Keep the wall and
surrounding materials uniform along each absorption direction, including the adjacent
cells used by the field update. A wall cannot end, turn or change its
impedance inside the layer. For a microstrip, extend the finite-thickness
strip, ground, substrate and air together. Keep the edges clear of side
PMLs. For an internal ``PMLSlab``, extend the slab sideways into the
metal so that it covers all required field samples.

Use passive walls and isotropic materials at walls inside the PML.
Conductivities must be finite and nonnegative. High-frequency relative
permittivity and permeability must be finite and positive. Lossy media
and Debye, Lorentz, Drude or mixed electric dispersion are supported.
Use ``DispersiveAveraging(enabled=True)`` for a dispersive substrate.
See the :ref:`port guide <virtual-waveguide>` for the material and
symmetry limits of an automatically matched guide.

.. _custom-pml-errors:

Check a custom PML profile
---------------------------

HORIPML and MRIPML support one or two CFS terms here. If gprMax reports
an unstable two-term HORIPML profile, use one term. Reducing the time
step cannot repair that profile. For unit kappa and an unshifted first
factor, :ref:`pml-higher-order-stability` gives the conditions for
grading the second alpha as ``1.1 * sigma1``. Use ``None`` for automatic
PML conductivity. An explicit zero sets it to zero. See
:ref:`impedance-pml-theory` for the equations and validation.

.. _checking-the-fit-and-the-measured-response:

Separate wall loss from reflection
----------------------------------

#. Compare the fitted impedance with its target across the excited band
   and at every modal anchor. A build message reporting a non-passive
   discrete band means the fitted surface has negative resistance at a
   checked frequency. Report the failure with the input and fit band.
#. Widen the port while keeping the metal fixed. A change in attenuation
   can indicate missing wall loss or fringing fields. Refine the mesh
   separately to test staircasing. Then vary the fit tolerance and the
   density of modal anchors one at a time.
#. For a two-port measurement, keep the two reference planes fixed.
   Check reflection as well as transmission. Record the entire pulse
   response and check for returns from the guide ends. A return within
   the measurement window contributes to the reported S-parameters.
   Check the :ref:`coefficient and power validity masks <eigenmode-results>`
   before interpreting finite S-parameters as power-wave ratios.
#. Under the :math:`e^{+j\omega t}` and :math:`e^{-j\beta w}` convention,
   a passive forward mode with wall loss has a negative imaginary part
   of the effective index. If you see apparent gain, check mode
   direction, sign convention and passivity. For comparison with a
   measurement, check metal thickness, temperature, roughness and alloy.

.. _impedance-fit-band-help:

Resolve an out-of-band frequency
--------------------------------

For a fitted Yee wall, check two frequencies at every modal anchor.
Both the physical frequency :math:`f` and the frequency evaluated by
the discrete wall model must lie inside the fit band. The latter is
:math:`f_b=\tan(\pi f\Delta t)/(\pi\Delta t)` and can be much higher
near Nyquist. Include anchors in the pulse transitions as well as
the requested measurement band.

If :math:`f` lies outside the band, widen the fit to cover it. If
only :math:`f_b` exceeds the upper limit, widen the fit or reduce
the time step to bring the two frequencies closer. Check the fit
again. See :ref:`impedance-frequency-mapping` for the derivation.

.. _impedance-examples:

Worked surface impedance examples
=================================

.. contents:: In this section
   :local:
   :depth: 1

Run these commands from the directory containing ``examples/`` with
gprMax installed. Each model writes to its own folder under ``results/``.
Use the default output locations so the plotting scripts can find
the files.

.. _impedance-cylinder:

Compare polarizations above a buried copper cylinder
----------------------------------------------------

Launch a 1 GHz pulse 40 mm above conductive soil. A receiver in air
records the response 100 mm from the source. The copper cylinder has
a 20 mm radius and its axis lies 75 mm below the surface. Run both
polarizations on the CPU or append ``--gpu 0`` or ``--metal`` to each
solver command to choose an accelerator.

.. code-block:: console

   python examples/features/impedance_surface/copper_cylinder_2d/copper_cylinder_2d.py --mode TM
   python examples/features/impedance_surface/copper_cylinder_2d/copper_cylinder_2d.py --mode TE
   python examples/features/impedance_surface/copper_cylinder_2d/plot_results.py

.. figure:: ../../examples/features/impedance_surface/copper_cylinder_2d/figures/traces.png
   :width: 90%
   :alt: Electric and magnetic A-scans recorded in air above the buried copper cylinder.

   Compare arrival times and pulse shapes in ``results/copper_cylinder_2d/traces.png``.
   Both traces include the direct wave, ground reflection and cylinder
   echo. The TM receiver measures the axial electric field in V/m and
   the TE receiver measures the axial magnetic field in A/m.

.. _impedance-matched-guide:

Compare four walls in a 2D matched guide
----------------------------------------

The 2D guide has port 1 at the start of the walls and
port 2 at their end, 80 mm away. Each port window extends 4 mm into
the walls. Port 1 launches an automatic pulse. The two ports measure
reflection and transmission at 17 frequencies from 18 to 26 GHz. Run
the four TM cases together.

.. code-block:: console

   python examples/features/impedance_surface/matched_port_2d/matched_port_2d.py
   python examples/features/impedance_surface/matched_port_2d/plot_results.py

.. figure:: ../../examples/features/impedance_surface/matched_port_2d/figures/traces.png
   :width: 100%
   :alt: Two matched ports at impedance wall ends and the resulting TM transmission and reflection

   Air separates the finite walls from the main-grid PML. At 22 GHz the
   guide loses 0.2384 dB with a 5 Ω wall, 0.1402 dB with a four-pole
   Foster fit for a 10,000 S/m conductor and 0.0018 dB with copper.
   The copper and lossless PMC transmission curves nearly overlap.

The four-pole fit spans 12–36 GHz. This covers the 13–31 GHz pulse,
including its transitions, and the :ref:`discrete frequencies
<impedance-fit-band-help>` used at the modal anchors. Its maximum
relative impedance error is 0.111%, within the 0.2% tolerance.

Each port starts with eight automatic anchors. Midpoint refinement
adds up to eleven more in these runs. The table in the figure reports
the final count at port 1. To compare the other polarization, append ``--mode TE`` to
both commands. See the :download:`model <../../examples/features/impedance_surface/matched_port_2d/matched_port_2d.py>`
and :download:`plotter <../../examples/features/impedance_surface/matched_port_2d/plot_results.py>`.

For a comparison with a longer microstrip reference line, run
``python -m testing.validation.impedance_surface.validate_microstrip_pml --host all``
from a source checkout.

.. _impedance-waveguides:

Run a copper guide and a PEC control
------------------------------------

Measure the transmission of the TE10 mode through 12 mm of rectangular
waveguide. The four walls end at the two matched ports, at x = 2 mm
and 14 mm. Air separates each port from the domain PML by 1.2 mm.
The PEC control uses the same 1.6 × 0.8 mm bore, 0.1 mm cells, time
step and 350 ps record as the copper guide.

Both modal windows extend two cells into the three-cell walls. This
places the artificial PEC rim inside opaque metal, leaving the inner
copper surfaces in the mode solve. The 80–200 GHz copper fit covers
the pulse and its modal anchors. See :ref:`impedance-fit-band-help`
if the solver reports a frequency outside the fit.

#. Preview the TE10 fields. Look in
   ``results/rectangular_waveguide_comparison/`` for the copper fit and
   both ``*_eigenmode_fields.png`` files. Check that the field stays
   inside the bore.

   .. code-block:: console

      python examples/features/impedance_surface/rectangular_waveguide_comparison/run_comparison.py --geometry-only

#. Run both guides and plot the measured transmission and wall field.

   .. code-block:: console

      python examples/features/impedance_surface/rectangular_waveguide_comparison/run_comparison.py
      python examples/features/impedance_surface/rectangular_waveguide_comparison/plot_results.py

#. Open ``rectangular_waveguide_eigenmode_comparison.png`` in the results
   directory. The plotter checks the power-wave and coefficient masks
   for both ports before comparing the five measurements from 130 to
   150 GHz. Both guides started with six automatic anchors. Midpoint
   refinement brought the total to 15 for PEC and 17 for copper.

To isolate the copper loss, divide the copper transmission by the PEC
transmission at the same frequency. For a port separation :math:`L` in
metres, the attenuation in dB/m is

.. math::

   \alpha_{\rm dB/m} = -\frac{20}{L}\log_{10}
   \left|\frac{S_{21,\rm Cu}}{S_{21,\rm PEC}}\right|.

At 140 GHz the copper guide gave :math:`S_{21}` of −0.06528 dB.
The ratio gave 5.43991 dB/m, close to the 5.43967 dB/m predicted from
the complex effective index. Peak :math:`S_{11}` stayed below −85 dB
in both guides. For a longer validation line, see the TE10 benchmark
in :doc:`impedance_surfaces_theory`.

.. figure:: ../../examples/features/impedance_surface/rectangular_waveguide_comparison/figures/comparison.png
   :alt: Copper and PEC transmission, measured and predicted copper attenuation, and the wall field.
   :width: 90%

   The measured copper attenuation follows the modal prediction. At the
   midpoint of the guide the peak tangential electric field on the copper
   wall was :math:`2.43\times10^{-4}` of the centre peak. On PEC it was zero.

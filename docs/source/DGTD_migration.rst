*****************************************
Choosing a solver and migrating from FDTD
*****************************************

.. _dgtd-migration:

Migrating from FDTD to DGTD or a DGTD subgrid
=============================================

A circular conductor is easy to describe by its centre and radius.
How closely the numerical boundary follows that circle depends on the
mesh. In the three models below the cylinder, transmitter (Tx) and
receiver (Rx) stay in the same physical positions.

.. figure:: ../../images_shared/solver_meshes.png
   :alt: A cylinder on square Yee cells, on triangles and on a triangular subgrid inside a square grid.

   The same 160 mm by 120 mm section in all three solvers. Blue lines
   mark the structured Yee grid. Green lines mark unstructured triangles.
   The orange box is the coupling interface. The dark region is a perfect
   electric conductor (PEC).

* **Finite-difference time-domain (FDTD)** places electric and magnetic
  field components at staggered locations on a regular grid of Yee cells. This is a good first choice
  for large, grid-aligned structures and voxel data.
* **Discontinuous Galerkin time-domain (DGTD)** fits triangles in 2D
  or tetrahedra in 3D to the geometry. Each element carries a polynomial approximation of the
  fields. Use it when curved or oblique boundaries matter throughout
  the model.
* **FDTD with a DGTD subgrid** keeps the Yee grid outside the fitted
  region. Use it when a local feature such as a feed or a buried pipe
  needs a fitted mesh. Allow room around the feature for the two grids
  to exchange fields.

To adapt an existing script, start with :ref:`solver-migration`.
The :ref:`command table <solver-commands>` covers common changes.
For individual commands, supported dimensions and subgrid settings,
see :ref:`dgtd-api-reference`.

.. contents:: In this section
   :local:
   :depth: 1

.. _solver-mesh-preview:

Preview the same cylinder on three meshes
-----------------------------------------

Start with the :ref:`FDTD script below <solver-migration>`. Apply the
standalone DGTD and subgrid diffs to separate copies of that script.
To preview the meshes without time stepping, set ``geometry_only=True``
in each run. Use ``geometry_order=1`` for the two fitted meshes to
reproduce the straight edges in the figures. Run all three models in
the same directory with gprMax and Gmsh installed.

Open ``cells.vtkhdf``, ``dgtd.dgtd.vtkhdf`` and ``coupled.dgtd.vtkhdf``
in ParaView. Select a surface with edges to inspect the mesh. For the
DGTD cases you can also open the corresponding ``.msh`` files in Gmsh.
The :download:`plotting script <../plots/solver_meshes.py>` reads all
three VTKHDF files from the current directory.

.. figure:: ../../images_shared/solver_mesh_detail.png
   :alt: Enlarged cylinder contours with the original circle overlaid on the staircase and two polygonal boundaries.

   The dashed line is the requested 18 mm radius. The Yee material
   view shows whole cells. It does not show the individual staggered
   field samples. The DG meshes here use straight edges
   (``geometry_order=1``) so the chords are visible. Increase the
   geometry order to fit the curvature more closely.

.. _solver-migration:

Migrate an existing Yee model
-----------------------------

Run the FDTD script once. Then make a copy and choose **either standalone
DGTD or a DGTD subgrid**. Each diff shows only the lines to change.
Remove the lines marked ``-`` and add those marked ``+``. Omit the markers
when copying lines into Python.

All distances are in metres. The cylinder extends along the invariant
z axis, marked by ``inf``. The transmitter and receiver stay in the same
positions in all three runs. A time window in seconds keeps the duration
fixed even when the solvers take different time steps.

.. code-block:: python

   from math import inf
   import gprMax as g

   size = (0.160, 0.120, inf)
   step = (0.004,) * 3
   scene = g.Scene()
   scene.add(g.Domain(p1=size))
   scene.add(g.DomainMode("TM"))
   scene.add(g.Discretisation(p1=step))
   scene.add(g.PMLThickness(thickness_m=0.016))
   scene.add(g.TimeWindow(time=1e-9))

   scene.add(g.Waveform(wave_type="ricker", amp=1, freq=3e9, id="pulse"))
   scene.add(g.HertzianDipole((0.028, 0.060, inf), "z", "pulse"))
   scene.add(g.Rx((0.132, 0.060, inf), outputs=["Ez"]))

   cylinder = g.Cylinder(p1=(0.080, 0.060, 0), p2=(0.080, 0.060, inf),
                         r=0.018, material_id="pec")
   scene.add(cylinder)
   scene.add(g.GeometryView(p1=(0, 0, 0), p2=size, dl=step,
                            filename="cells", output_type="n"))

   print(scene.validate())
   g.run(scenes=[scene], outputfile="fdtd", geometry_only=False)

Compare the :ref:`settings <solver-preflight>` printed by
``scene.validate()`` on each run. This example uses TM fields and records
``Ez`` at ``rxs/rx1/Ez`` in ``fdtd.h5``, ``dgtd.h5`` and ``coupled.h5``.
For TE fields, use ``DomainMode("TE")`` and choose a compatible source
and receiver component.

To use DGTD throughout the model
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Replace the domain and the Yee material view. DGTD writes its own mesh.
The cylinder, source and receiver stay on the scene. The new output name
keeps the original ``fdtd.h5`` for comparison.

.. code-block:: diff

   - scene.add(g.Domain(p1=size))
   + scene.add(g.DGTDDomain(p1=size))  # Required for standalone DGTD.

   - scene.add(g.GeometryView(p1=(0, 0, 0), p2=size, dl=step,
   -                          filename="cells", output_type="n"))
   + scene.add(g.DGTDMesh("coarse", max_frequency=6e9, max_size=0.008,
   +                      geometry_order=2))  # Optional. Overrides automatic sizing.
   + scene.add(g.DGTDSolver(  # Optional. Defaults to P2 and LTS-AB3.
   +     field_order=2, time_integrator="lts-ab3"))

   - g.run(scenes=[scene], outputfile="fdtd", geometry_only=False)
   + g.run(scenes=[scene], outputfile="dgtd", geometry_only=False)

For the simplest switch, remove the Yee-only ``GeometryView`` and omit
both optional calls. gprMax sizes the mesh automatically and uses
**P2 elements with LTS-AB3**. ``scene.validate()`` previews these choices
and ``g.run()`` reports the settings it selected. For this 3 GHz Ricker
pulse, automatic sizing uses the ``normal`` preset at 12 GHz. The optional
mesh above uses ``coarse`` at 6 GHz, so expect a different triangle count.

If all commands are shared, changing the domain alone is enough.
See the :ref:`free-space calculation <solver-shared-model>` and the
:ref:`command table <solver-commands>`. An explicit ``DGTDMesh`` takes
over element sizing. Choose a design frequency that covers your signal
band. Keep ``Discretisation`` for the dipole strength and any PML depths
given in cells. Strict validation can flag the unused sizing role.

The cylinder retains its 18 mm radius because we reused the original
shape. For voxel inputs, recover the original shapes, STEP assembly or
Gmsh geometry before meshing. See :ref:`dgtd-import`. Preview small gaps,
material interfaces and the outer absorbing layer. Move any point source
on an ambiguous interface into the intended material. See :doc:`DGTD_sources`.

To use DGTD only around the target
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Start from the original FDTD script. Keep ``g.Domain``, the transmitter
and the receiver on the Yee grid. Move the cylinder into the subgrid
and add the subgrid to the scene. Remove the material view to keep
the original ``cells.vtkhdf``.

.. code-block:: diff

   - scene.add(cylinder)
   - scene.add(g.GeometryView(p1=(0, 0, 0), p2=size, dl=step,
   -                          filename="cells", output_type="n"))
   + insert = g.SubGridDGTD(p1=(0.048, 0.028, 0),
   +                        p2=(0.112, 0.092, inf), id="insert")  # Required.
   + insert.add(cylinder)  # Required for the target run.
   + insert.add(g.DGTDMesh("coarse", max_frequency=6e9, max_size=0.008,
   +                       geometry_order=2))  # Optional. Overrides automatic sizing.
   + insert.add(g.DGTDSolver(  # Optional. Defaults to P2 and LTS-Verlet.
   +     field_order=2, time_integrator="lts-verlet"))
   + scene.add(insert)  # Required to couple the subgrid to the Yee grid.

   - g.run(scenes=[scene], outputfile="fdtd", geometry_only=False)
   + g.run(scenes=[scene], outputfile="coupled", geometry_only=False)

Without the two optional calls, gprMax again selects ``normal`` at 12 GHz
for this pulse and uses **P2 elements with LTS-Verlet** in the subgrid.
Look for ``insert.DGTDMesh``
and ``insert.DGTDSolver`` in the settings report. The Yee grid keeps
its original spacing and time step.

Both conversions use a single initial mesh. To let a short pilot run
identify where smaller elements would help, add ``mesh_refinement=True``
to either ``DGTDSolver`` call. See :ref:`dgtd-mesh-refinement`.

Place the subgrid corners on Yee grid planes. Here the x coordinates
of 48 and 112 mm correspond to planes 12 and 28 on the 4 mm grid.
Air fills both sides of the interface. For a buried pipe, fill the
subgrid with the same soil as the host before adding the pipe.
Leave enough exterior Yee rows for the selected matching profile.
If you move a dipole into the subgrid, specify its
:ref:`DGTD moment <solver-units>`. The subgrid does not convert its
amplitude using the host spacing. See :doc:`DGTD_subgrid` for matching
profiles, scan checks and output locations.

For :ref:`several subgrids on one Yee grid <dgtd-multiple-subgrids>`,
add a separate ``SubGridDGTD`` for each region. Give each one a unique
ID and leave enough space between them for both matching stencils.
Keep a single ``TimeWindow`` on the host.

**Check the empty subgrid.** Make these changes to a copy of the
original FDTD script to run it without the cylinder.

.. code-block:: diff

   - scene.add(cylinder)
   - scene.add(g.GeometryView(p1=(0, 0, 0), p2=size, dl=step,
   -                          filename="cells", output_type="n"))

   - g.run(scenes=[scene], outputfile="fdtd", geometry_only=False)
   + g.run(scenes=[scene], outputfile="yee_empty", geometry_only=False)

In a copy of the subgrid script, remove the cylinder but keep the insert.

.. code-block:: diff

   - insert.add(cylinder)  # Required for the target run.

   - g.run(scenes=[scene], outputfile="coupled", geometry_only=False)
   + g.run(scenes=[scene], outputfile="coupled_empty", geometry_only=False)

Both runs sample ``Ez`` at the same Yee time steps. Compare the traces
after running both scripts.

.. code-block:: python

   import h5py
   import numpy as np

   with h5py.File("yee_empty.h5") as output:
       reference = output["rxs/rx1/Ez"][:]
   with h5py.File("coupled_empty.h5") as output:
       difference = output["rxs/rx1/Ez"][:] - reference

   relative_difference = np.linalg.norm(difference) / np.linalg.norm(reference)
   print(f"Relative trace difference = {relative_difference:.2%}")

The receiver is beyond the insert, so this measures the change in the
transmitted pulse. To check reflections, place a probe on the transmitter
side in both runs.

To return to FDTD
^^^^^^^^^^^^^^^^^

Reverse the diff for your chosen solver. Remove its ``+`` lines and
restore its ``-`` lines. For standalone DGTD this restores ``g.Domain``.
For a subgrid it puts the cylinder back on the Yee scene.

Before running the restored script, change the output name so you can
compare the receiver trace with the original.

.. code-block:: diff

   - g.run(scenes=[scene], outputfile="fdtd", geometry_only=False)
   + g.run(scenes=[scene], outputfile="yee_restored", geometry_only=False)

.. code-block:: python

   import h5py
   import numpy as np

   with h5py.File("fdtd.h5") as original, h5py.File("yee_restored.h5") as restored:
       np.testing.assert_allclose(original["rxs/rx1/Ez"][:], restored["rxs/rx1/Ez"][:])

If you placed sources or receivers inside a DGTD region, move them back
onto the scene and check the source units again. Choose a Yee spacing
that resolves the shortest wavelength and the smallest feature of interest.
For CAD, voxelise the original assembly with :doc:`inc_STEPtoVoxel`.
When comparing different solvers, refine each mesh independently and
compare a physical measurement at :ref:`common times <solver-shared-model>`.

.. _solver-shared-model:

Compare two solvers at fixed physical times
-------------------------------------------

To isolate the effect of switching solvers, remove the cylinder from
the 2D model and compare the pulses in free space. Does the pulse
reach the receiver at the same time and with the same amplitude when
only the domain constructor changes? This program uses automatic DGTD
mesh sizing. Run the Yee script in a fresh directory.

Both models launch a z-directed pulse in air and record ``Ez`` 40 mm
away. The explicit spacing gives both models the same dipole conversion
and a 20 mm absorbing layer on each active face. A physical time window
keeps the requested duration fixed. The final sample times can differ.

.. code-block:: python

   from math import inf
   import gprMax as g

   size = (0.160, 0.120, inf)
   spacing, prefix = 0.002, ""

   scene = g.Scene()
   scene.add(g.Domain(p1=size))
   scene.add(g.DomainMode("TM"))
   scene.add(g.Discretisation(p1=(spacing,) * 3))
   scene.add(g.PMLThickness(thickness_m=0.020))
   scene.add(g.TimeWindow(time=1e-9))
   scene.add(g.Waveform(wave_type="ricker", amp=1, freq=3e9, id="pulse"))
   scene.add(g.HertzianDipole((0.060, 0.060, inf), "z", "pulse"))
   scene.add(g.Rx((0.100, 0.060, inf), outputs=["Ez"], id="probe"))
   g.run(scenes=[scene], outputfile=prefix + "yee")

Make these two changes to a copy and run it again.

.. code-block:: diff

   - scene.add(g.Domain(p1=size))
   + scene.add(g.DGTDDomain(p1=size))  # Required for standalone DGTD.

   - g.run(scenes=[scene], outputfile=prefix + "yee")
   + g.run(scenes=[scene], outputfile=prefix + "dgtd")

Compare the two traces at the Yee sample times. Run this as a separate
script in the same directory.

.. code-block:: python

   import h5py
   import numpy as np

   prefix = ""

   with h5py.File(prefix + "yee.h5") as output:
       field = output["rxs/rx1/Ez"]
       yee = field[:]
       dt = field.attrs["SampleInterval"]
       t = field.attrs["TimeSampleOffset"] + np.arange(yee.size) * dt

   with h5py.File(prefix + "dgtd.h5") as output:
       field = output["rxs/rx1/Ez"]
       dgtd = field[:]
       dt = field.attrs["SampleInterval"]
       td = field.attrs["TimeSampleOffset"] + np.arange(dgtd.size) * dt

   keep = (td[0] <= t) & (t <= td[-1])
   difference = yee[keep] - np.interp(t[keep], td, dgtd)
   relative_difference = np.linalg.norm(difference) / np.linalg.norm(yee[keep])
   print("Relative L2 difference", relative_difference)

To repeat at 4 mm, change the spacing and output prefix in both solver
scripts. The prefix keeps the two sets of results separate.

.. code-block:: diff

   - spacing, prefix = 0.002, ""
   + spacing, prefix = 0.004, "coarse_"

Then select the coarse results in the comparison script.

.. code-block:: diff

   - prefix = ""
   + prefix = "coarse_"

**Check the comparison.** Inspect ``coarse_yee.h5`` and ``coarse_dgtd.h5``
for the 4 mm run, then ``yee.h5`` and ``dgtd.h5`` for the 2 mm run.
The layers stay 20 mm thick while the spacing halves.
A CPU run gave relative differences of 0.0094 and 0.0024 respectively.
The decrease shows closer agreement at this probe as the two
meshes are refined. It does not measure either solver's absolute error.
The interpolation uses only the shared time interval. A zero reference
trace makes this relative measure undefined. Check the active components
and extend the window if the wave has yet to reach the probe.

.. _solver-preflight:

What to check before changing the domain
----------------------------------------

Call ``scene.validate()`` on both versions. Examine the effective spacing,
PML and ignored options. Preview checks the declarations. Source placement,
material interfaces and the actual port boundaries can still fail during a
build. Run a small model through output before starting a scan.

.. list-table:: Changes that affect a shared model
   :class: api-parameters
   :header-rows: 1
   :widths: 25 38 37

   * - Input
     - What can change
     - Portable choice
   * - A one-cell finite thickness
     - Yee can infer a 2D model. DGTD treats finite bounds as 3D.
     - Use ``inf`` along the invariant axis and set TM or TE explicitly.
   * - No ``Discretisation``
     - Yee infers spacing and defaults to a ten-cell PML. Native DGTD
       defaults to a closed box. Dipole strength conventions also change.
     - Give all three spacings and specify the absorbing layers.
   * - A PML count without a spacing
     - A Yee count and a count of median DGTD mesh edges can give
       different depths. The DGTD layers may fill the entire domain.
     - Supply the spacing or specify depths in metres that fit the grid.
   * - Current outputs without a spacing
     - A Yee cell defines a current loop. A DGTD mesh supplies no
       unique rectangular loop.
     - Specify the reference spacing for both solvers. In a native
       DGTD model give ``Rx`` explicit ``current_loop`` dimensions.
   * - Metric PML on an anisotropic grid
     - Yee requires whole-cell depths on active faces. Both solvers
       disregard invariant and symmetry faces.
     - Use a scalar that fits every active spacing or six depths in
       the order x0, y0, z0, xmax, ymax, zmax.
   * - Sampled input without a time axis
     - A list of amplitudes can have the wrong length on the new clock.
       A file without times can move a pulse even when both runs succeed.
     - Give ``Waveform`` its ``user_time`` array in seconds. For
       ``ExcitationFile`` use an explicit leading ``time`` column in seconds.
   * - A line of receivers
     - DGTD requires a zero invariant step and finite active endpoints.
       A zero step on a varying axis needs a standalone ``Discretisation``.
     - Use finite active endpoints and positive steps on varying axes.
       For a line along x use ``dl=(dx, 0, 0)`` with fixed y and z.
   * - A dipole on a material interface
     - A valid Yee edge can correspond to an ambiguous DGTD point.
     - Put the source strictly inside one material and away from the PML.
   * - An eigenmode port
     - A truncated Yee aperture can have endpoints away from physical walls.
       A closed DGTD aperture needs identifiable rims.
     - Span real walls or design an open aperture with full verification
       and clearance for the larger windows.
   * - A closed radiation surface
     - A point source on or outside the surface invalidates a closed
       antenna measurement. The solvers check the source position.
     - Enclose each radiator and keep the integration surface in a
       homogeneous source-free region.

Keep a measured pulse on the same clock
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Suppose a measurement contains one sample every 2 ps. Use the measured
times even if the number of values happens to match the current model.
The peak in this example stays at 6 ps on either solver's input time
axis. The sampled fields can still differ if the time step is too large
to resolve the pulse.

.. code-block:: python

   import gprMax as g
   import numpy as np

   samples = np.array([0.0, 0.1, 0.5, 1.0, 0.5, 0.1, 0.0])
   seconds = np.arange(samples.size) * 2e-12
   pulse = g.Waveform(wave_type="user", id="measured",
                      user_values=samples, user_time=seconds)

   # An equivalent input for ExcitationFile
   np.savetxt("pulse.txt", np.column_stack((seconds, samples)),
              header="time measured", comments="")

Add either ``pulse`` or ``g.ExcitationFile(filepath="pulse.txt")`` to
the scene and refer to ``waveform_id="measured"`` on the source. Specify
a design frequency for mesh sizing when the signal has no analytic band.
Without times, a file is padded or truncated to the simulation clock.
A ``user_values`` array without times must match the number of samples
exactly. Neither convention preserves the pulse duration across changes
in step size.

Preview the selected settings
-----------------------------

Call ``scene.validate()`` before a large calculation. It returns a
``SceneReport`` after checking the domain and numerical declarations without
allocating fields or generating a mesh. Import ``SceneReport`` and
``SceneSettingsWarning`` from ``gprMax.scene_settings``.

The preview checks the requested time or iteration count on both domains.
On a Yee grid it also gives the sample budget and the time of the last
sample. A physical window rounds up to a whole interval, so that sample
can be slightly later than the requested end. On DGTD the mesh determines
the time step. The terminal reports the sample budget after meshing.

Replace the run call in the :ref:`free-space example <solver-shared-model>`
to preview the settings. Switch the domain to see which numerical
controls each solver uses.

.. code-block:: diff

   - g.run(scenes=[scene], outputfile=prefix + "yee")
   + scene.add(g.DGTDMesh(max_frequency=12e9, max_size=0.003))
   + scene.add(g.DGTDSolver(field_order=3, time_integrator="rk4"))
   + report = scene.validate()
   + print(report.settings, report.defaults, report.ignored)

On DGTD these declarations choose the mesh and time integrator. On FDTD
they are inactive and the existing Yee spacing still determines the grid.
The order in which you add commands to the scene does not affect this
selection. Assign each active setting once, either on the scene or on the
domain. Add the settings for a DGTD subgrid to its own ``SubGridDGTD``.
When the subgrid uses ``interface_matching="auto"``, the preview reports
the policy. The terminal and output file give the selected profile once
the mesh and clearance to nearby objects are known.

``run`` issues a grouped ``SceneSettingsWarning`` for a Python scene when
it supplies numerical defaults or ignores a setting. The warning includes
effective values and remains visible at quiet log levels. A geometry-fixed
scan reuses the initial selection. Use ``scene.validate(strict=True)`` or
``g.run(..., strict=True)`` to make ignored settings errors. Automatic
choices still work in strict mode. Incompatible physical declarations
and duplicate active commands are errors in either mode. Device, material
and mesh checks continue during the build.

The run report includes field precision. ``cpu_precision`` and
``gpu_precision`` set Yee storage on the selected device. Standalone DGTD
uses ``DGTDSolver(precision=...)``. On CPU and CUDA the native DG fields
use double precision. Mixed precision stores the fields in single precision
and evaluates operators in double precision. Metal defaults to single precision.
Use ``gpu_precision="double"`` for double fields on hybrid Metal/OpenMP, or
``DGTDSolver(precision="mixed")`` for mixed standalone storage.

.. _solver-units:

Shared units and defaults
-------------------------

* Use metres and seconds. One argument to either domain gives its extent
  from the origin. For 2D use ``inf`` for the invariant axis and specify
  ``DomainMode("TM")`` or ``DomainMode("TE")``. Give all three spacings,
  including the thickness represented by one invariant layer. A finite
  Yee domain with one cell along one axis selects TM. An explicit
  ``DomainMode("3D")`` in that case triggers an ignored-setting warning.
  Use at least two cells along every active axis.
  If the extent rounds to a different size on a Yee grid, the settings
  warning shows the requested and realized dimensions in metres.
* With ``Discretisation``, automatic DGTD sizing uses the ``normal`` preset
  and limits element size to twice the smallest active spacing
  :math:`\Delta_{\min}`. The :ref:`design band <dgtd-args-mesh>` also
  limits size in each material. When no band is available, a warning
  gives the nominal free-space frequency :math:`c/(10\Delta_{\min})` used
  for sizing. An explicit ``DGTDMesh`` or an imported ``.msh`` takes
  precedence over automatic sizing.
* On Yee and on DGTD with a reference spacing, the default PML has ten
  cells on each active, unsymmetrized face. Without a reference spacing,
  standalone DGTD defaults to zero PML thickness. An explicit count then
  measures median mesh edge lengths.
  ``PMLThickness`` converts counts to physical depth per axis using the
  reference spacing. DGTD uses Cartesian UPML within the domain. Set zero
  thickness for a closed PEC domain. A simple unnamed scene-level
  formulation for the other solver falls back to the native formulation
  with a warning. Incompatible custom profiles require an explicit choice.
* With a reference spacing, ``PlaneWave`` with ``m_vec`` and
  ``DiscretePlaneWaveVector`` both use a direction proportional to
  ``(mx/dx, my/dy, mz/dz)``. In native DGTD it follows ``m_vec``.
  The preview shows the normalized vector. DGTD preserves physical scan
  increments. Yee steps are rounded to cells and reported in metres.
* For standalone DGTD with a reference spacing, gprMax multiplies the
  electric dipole current by one edge length to obtain its moment. The
  magnetic dipole already specifies a moment. In 2D both moments are
  divided by the invariant thickness. Inside a DGTD subgrid or on a
  standalone domain without a reference spacing, supply the moments
  directly. See :ref:`dgtd-point-dipoles` for units and source placement.
* Use ``TimeWindow(time=...)`` to compare the same physical duration.
  ``TimeStepStabilityFactor`` scales each solver's own default step.
  The DGTD report shows the factor and the resulting Courant number.
  A nondefault ``lts_levels`` has no effect with ``rk4``, ``ab3`` or
  ``verlet`` and triggers an ignored-setting warning.
  Interpolate receiver traces using their ``SampleInterval`` and
  ``TimeSampleOffset`` attributes before comparing. DGTD records the
  reference spacing in ``/dgtd`` as ``reference_spacing_m``.

Without an explicit Yee spacing, the Python API uses the pitch recorded
in ``GeometryObjectsRead`` files, or estimates an initial resolution from
the source and analysis bands, media and selected geometry features. The
estimate targets ten cells per shortest estimated material wavelength.
It allows space for PMLs and rounds up the cell count to fit each active
extent. The invariant layer uses the smallest active spacing. With neither
a band nor a recorded voxel pitch, supply ``Discretisation`` explicitly.
Inspect the reported memory requirements, refine at small gaps and compare
at least two resolutions. Automatic sizing cannot establish mesh convergence.

To pass the mesh and solver directly to the domain, replace the domain
line in the :ref:`free-space example <solver-shared-model>`.

.. code-block:: diff

   - scene.add(g.DGTDDomain(p1=size))  # Required for standalone DGTD.
   + scene.add(g.DGTDDomain(
   +     p1=size,
   +     mesh=g.DGTDMesh(max_frequency=12e9, max_size=0.003),
   +     solver=g.DGTDSolver(time_integrator="rk4", courant=0.6),
   + ))

An explicit mesh wins over automatic sizing. Choose either an explicit
Courant factor or ``TimeStepStabilityFactor``. Without ``Discretisation``,
native DGTD conventions apply, including integrated dipole moments and
mesh-based PML counts and zero PML when omitted. Two corners allow a
translated domain. For a Yee model containing a DGTD subgrid use
:doc:`DGTD_subgrid`.

For time and frequency stopping criteria see :ref:`shared-convergence`.
For waveguide junctions see :doc:`DGTD_eigenmode`.

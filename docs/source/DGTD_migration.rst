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
see :doc:`DGTD_API_reference`.

.. contents:: On this page
   :local:
   :depth: 1

.. _solver-mesh-preview:

Preview the same cylinder on three meshes
------------------------------------------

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
------------------------------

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
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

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
on an ambiguous interface into the intended material. See :doc:`DGTD`.

To use DGTD only around the target
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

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

.. _solver-sphere-comparison:

Check sphere scattering against Mie theory
------------------------------------------

How much accuracy can you gain by fitting only the region around the
target? To measure this, we replace the 2D cylinder with a 3D perfectly
conducting sphere of radius 16 mm in air. Mie theory gives an analytical
reference for its radar cross section (RCS) from 2 to 5 GHz.

For this sphere, adding a **DGTD subgrid** reduced the root mean square
(RMS) error across the band from **8.3090% to 0.0899%** while keeping
the surrounding Yee grid. **Standalone DGTD** gave the lowest RMS error
at **0.0298%**. Both fitted models met the accuracy targets.

.. list-table:: Relative error in linear RCS over both principal planes
   :class: api-parameters
   :header-rows: 1
   :widths: 25 33 14 16 12

   * - Model
     - Mesh
     - Band RMS
     - Worst frequency error
     - Result
   * - FDTD
     - 0.625 mm Yee cells
     - 8.3090%
     - 10.4353%
     - Fail
   * - DGTD
     - 22,700 curved and straight tetrahedra
     - 0.0298%
     - 0.0377%
     - Pass
   * - FDTD with a DGTD subgrid
     - 0.625 mm Yee cells and 1,260 tetrahedra in a 40 mm cube
     - 0.0899%
     - 0.1384%
     - Pass

.. figure:: ../../images_shared/solver_sphere_comparison.png
   :alt: The fitted models follow the Mie pattern at 5 GHz and stay below the 0.2 percent error limit at all seven frequencies.

   At 5 GHz the two fitted solutions nearly coincide with the Mie
   curve in the x-y plane. The logarithmic plot on the right separates
   their errors. The dashed line marks the limit at each frequency.

The test requires an RMS error of **at most 0.1%**
across seven frequencies and an error of **at most 0.2% at each
frequency**. The second limit catches a large error at a single
frequency that the average could hide. Standalone DGTD had its largest
error at 2 GHz. The coupled model had its largest error at 5 GHz,
where the exterior grid has the fewest cells per wavelength.

The standalone model also needs a resolution check. At a 7 GHz mesh
design frequency, 18,404 tetrahedra gave a band RMS error of 0.0845%.
The 2 GHz error of 0.2113% exceeded the per-frequency limit. Raising
the design frequency to 8 GHz reduced the worst error to 0.0377%.
Both runs use the same pulse, observation surface and time window.

Why refine the surrounding grid?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In FDTD the curved wall follows the steps of the Yee cells. In the
coupled model the tetrahedra follow the wall, but the scattered wave
still crosses the coupling interface and travels through Yee cells
to the measurement surface. Refining only the sphere mesh can leave
a substantial error in the recorded pattern.

To test this, keep the DGTD mesh settings fixed and halve the Yee
spacing from 1.25 to 0.625 mm. The coupled RMS error falls from
**0.2826% to 0.0899%**. The largest error falls from 0.4350% to
0.1384%. Over the same refinement, the FDTD RMS error falls from
16.9640% to 8.3090%. The smaller cells also shorten the Yee time
step. This test measures the combined effect of refining the host
and the interface.

The fine host contains eight times as many cells as the coarse host
before adding the DGTD subgrid. For this single sphere, standalone DGTD
gives the smallest error. A subgrid is useful when the rest of an
existing Yee model needs to stay on its Cartesian grid. Check both
resolutions against the accuracy your measurement requires.

Reproduce the comparison
^^^^^^^^^^^^^^^^^^^^^^^^

Run from a source checkout or a workspace created with
``python -m gprMax.examples copy``. Choose a new output directory.
The fine Yee grid has 192 cells along each axis. Omit ``--gpu 0``
for CPU execution. Omit ``--check-resolution`` to skip the three
coarser controls.

.. code-block:: console

   python examples/rcs/pec_sphere/compare_solvers.py --gpu 0 --check-resolution --output sphere-comparison

Alternatively, save :download:`compare_solvers.py <../../examples/rcs/pec_sphere/compare_solvers.py>`
and :download:`plot_pec_sphere_rcs.py <../../examples/rcs/pec_sphere/plot_pec_sphere_rcs.py>`
in the same directory and run the first script there. The script reports
a pass or fail for each configuration. A failed accuracy check still
produces output so you can examine where the error arises.

* ``timings.csv`` contains the solve time, elapsed time and errors for
  each run. Use ``--repeat 3`` to measure median times on your hardware.
* ``angular_rcs.csv`` contains the first run of each configuration and
  the Mie reference in square metres. Compare it with the
  :download:`recorded angular data <_includes/solver_sphere_rcs.csv>`.
* ``solver_sphere_comparison.png`` compares the three main models.

The recorded calculations used double precision on NVIDIA TITAN RTX
GPUs with Gmsh 4.15.2. Changing the mesh generator or its version can
change the elements and the measured errors.

What stays fixed across the three models?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The sphere is centred in a 120 mm cube with a 15 mm absorbing layer.
A 3.5 GHz Ricker pulse travels along +x with electric field along z.
A 70 mm total-field/scattered-field box encloses the target. An 80 mm
near-to-far-field surface records the scattered wave. Each run requests
2.4 ns of physical time. The solver determines the time step.

Both fitted models use cubic fields and cubic geometry (P3/Q3).
Standalone DGTD uses an 8 GHz mesh design frequency. An 88 mm vacuum
partition keeps the tetrahedra on both sides of the fitted observation
surface clear of the absorber. In the coupled model the sphere belongs
to a subgrid with a 7 GHz mesh design frequency. The host supplies the plane wave and
the monitor. The subgrid uses :ref:`broadband phase matching
<dgtd-interface-matching>`. These placements are visible in the scene
builder below.

.. literalinclude:: ../../examples/rcs/pec_sphere/compare_solvers.py
   :language: python
   :start-at: CASES =
   :end-at: return scene

How the errors are calculated
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

At each frequency, sample the x-y and x-z planes from forward (0°)
to backward (180°) scattering in 3° steps. Compare the 61 directions
in each plane with the perpendicular and parallel Mie solutions,
respectively. Concatenate the two cuts into one 122-component vector
:math:`\sigma_f` in square metres. Use linear values for the norm,
even when plotting the pattern in dBsm.

.. math::

   e_f = 100\,\frac{\lVert \sigma_f - \sigma_f^{\mathrm{Mie}}\rVert_2}
                    {\lVert \sigma_f^{\mathrm{Mie}}\rVert_2},
   \qquad e_{\mathrm{RMS}} = \sqrt{\frac{1}{7}\sum_f e_f^2},
   \qquad e_{\max} = \max_f e_f.

Each of the seven frequencies from 2 to 5 GHz in 0.5 GHz steps has
equal weight. The worst-frequency error bounds the angular norm at
those samples. Individual directions, especially near a null, can have
larger relative errors.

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
* On either domain with a reference spacing, the direction of
  ``DiscretePlaneWaveVector`` is proportional to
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

.. _shared-convergence:

Stopping when the transient has settled
---------------------------------------

By default both domains run to the requested ``TimeWindow``. For a pulse
with a long decay, set a generous upper bound and add one convergence
policy to the scene. Apply these changes to the Yee script in the
:ref:`free-space example <solver-shared-model>`. The same policy works
with either domain.

.. code-block:: diff

   - scene.add(g.TimeWindow(time=1e-9))
   + scene.add(g.TimeWindow(time=6e-9))

   - g.run(scenes=[scene], outputfile=prefix + "yee")
   + scene.add(g.Convergence(frequencies=(2e9, 3e9, 4e9)))
   + g.run(scenes=[scene], outputfile="pulse")

Read the stopping reason and sample counts from the output.

.. code-block:: python

    import h5py

    with h5py.File("pulse.h5", "r") as out:
        domain = out["dgtd"] if "dgtd" in out else out
        stop = domain["convergence"].attrs
        print(stop["reason"], stop["completed_samples"], stop["requested_samples"])

For example, a CPU run of this Yee model reported ``converged 636 1273``.
The completed count can change with the grid, time step and tolerances.

The default policy requires **both** of the following for three consecutive
intervals after significant drive activity, ``min_time`` and any requested
snapshots.

* The sum of electric and magnetic field energy divided by its largest
  sampled value is at most ``energy_tolerance=1e-6``.
* The worst relative change of the cumulative complex DFT between
  checkpoints is at most ``dft_tolerance=1e-3``. Each channel is compared
  against its own spectral scale. A change in phase counts.

For a receiver or a recorded terminal, give frequencies in Hz. If omitted,
the scene uses the eigenmode and frequency-transform bins when available,
otherwise it uses active analytical source frequencies. Specify the analysis
frequencies for sampled waveforms and impulses. Port waves and surface
transforms always use their own bins. A dark monitor alone cannot trigger a
stop. A continuous drive generally runs for the full window.

On CUDA and Metal Yee grids, each check reduces field energy and source
activity on the GPU, including matched guides and impedance-wall histories.
CUDA and native single-precision Metal also reduce surface DFTs on
the GPU when memory permits a copy of the preceding spectrum.
Otherwise the host compares the spectra from the first check onward. The host handles the new receiver samples, terminal
histories and the final stopping decision.

Set ``interval`` in seconds to change the check spacing. The default is one
period of the lowest positive monitored frequency, rounded up to a sample.
For example, ``g.Convergence(interval=1e-10, consecutive=4, min_time=2e-9,
frequencies=(10e9,))`` requires four successful checks after 2 ns or the
end of the excitation, whichever is later. FDTD GPU checks synchronize
with the host at each checkpoint. Very short intervals can cost
more than the steps saved. Check a longer reference run when weak late
echoes matter. A reflection close to the precision limit can keep the
relative DFT change above tolerance for the full window. The tolerances
measure recent changes. Use an independent reference to assess accuracy.

Read ``Iterations`` for the completed sample count. The HDF5 group
``/convergence`` on FDTD or ``/dgtd/convergence`` on DGTD contains
``reason`` (``converged`` or ``time_window``), requested and completed
counts, frequencies, check times, energy, DFT changes and the pass history.
See :doc:`output` for the timing of the recorded quantities.

A policy nested inside ``DGTDSolver`` is specific to DGTD and follows
the same frequency inference rules as a scene-level policy.

Use a standalone grid. On FDTD, convergence supports receivers, 3D voltage
terminals, passive networks with optional excitation, eigenmode ports and
rectangular frequency-domain NTFF or KSIR transforms. A 2D Yee voltage
source has no automatic terminal monitor. Add an ``Rx`` to check a trace
or use the bins of a port or frequency transform. Fixed windows are
required for coupled subgrids, domain-decomposed MPI, studies, active
networks, transmission lines, magnetic frills, SAR, radiometry,
time-domain transforms and pre-recorded incident surfaces.

For radar cross section, both ``NTFFFrequencyTransform`` and
``KSIRFrequencyTransform`` accept ``rcs_incident_floor_db=-40``. This
masks bins with weak excitation relative to the full incident spectrum.
Omitting the setting preserves the Yee nonzero-power check and the DGTD
solver threshold (default −40 dB).

Matched ports at an interface
-----------------------------

Both domains accept a matched termination on the eigenmode port. For a
separate 3D guide, the following port places the reference plane on the
lower z face. Disable the main PML on that face and add ``feed`` to the
guide scene alongside its band and excitation.

.. code-block:: python

    feed = g.EigenmodePort(
        port=1, p1=(0, 0, 0), p2=(0.02286, 0.01016, 0),
        direction="+", modes=1, matched=True,
    )

Use ``matched={"length_cells": 40, "pml_cells": 16}`` to tune the
auxiliary guide or ``matched=False`` to keep a physical feed. Both solvers
take these settings directly on ``EigenmodePort``.

Automatic tracking on either solver can insert extra frequencies for low
overlap or a high interpolated Maxwell residual while
preserving the DFT bins on ``EigenmodeBand``. Use the port's ``anchors``
for initial solves. ``EigenmodeExcitation.frequency`` and
``EigenmodeExcitation.frequencies`` are ignored with a warning. Set
``tracking="legacy"`` for the older FDTD tracking method. Manual degenerate
groups select that method unless automatic tracking is requested explicitly.
DGTD always tracks automatically and solves its finite-element equations
at every measurement bin. Both solvers accept ``tracking_config`` on the port.
On either domain, set ``mode_solver="cuda"`` or ``mode_solver="metal"``
on a 2D or 3D port to use the :ref:`GPU mode solver <dgtd-cuda-modes>`.
The default is CPU, even when time stepping runs on the GPU.

On a standalone Yee grid, CPU, CUDA and Metal support 2D matched guides and
passive surface-impedance walls. A matched aperture crossing an impedance
wall must lie on an internal plane. The wall and filling can end at that
plane. See :ref:`virtual-waveguide` for the supported materials and
:ref:`sibc-port-aperture` for the size of the modal window.

Before switching from a legacy FDTD model, remove each separate
``g.VirtualWaveguide(...)`` declaration and set ``matched=True`` on the
corresponding port. Transfer any custom settings into the dictionary,
omitting ``port``. DGTD rejects separate declarations. FDTD still accepts
the legacy form with a ``FutureWarning`` and retains its internal-plane
requirement, two-sided uniformity check and original Yee sampling.
The Python ``VirtualWaveguide`` and hash ``#virtual_waveguide`` declarations
will be removed in gprMax 5.0. See :ref:`legacy-virtual-waveguide`.

The direction points into the device. The matched guide copies the
cross-section on that side, including transverse material changes. There
is no extra straight section to draw. The auxiliary source clearance is
internal to the guide. On a Yee grid the first device cell supplies the
half-step samples. On a conformal DG mesh the device elements touching
the aperture supply the material trace. Check the mesh at narrow gaps,
edges and tapers. A valid propagating mode and a resolved aperture are
still necessary.

Material behind a matched cut is detached over the aperture. To model a
real junction between two distinct guides, retain the junction on the
device side, or use the physical feed. The matched guide cannot infer an
independent input medium from geometry it replaces. See
:doc:`eigenmode_port` and :doc:`DGTD` for the placement, boundary and
backend limits and for CAD geometry support.

From a source checkout, run
``python -m examples.features.eigenmode_ports.matched_contact.matched_contact`` or download
:download:`matched_contact.py <../../examples/features/eigenmode_ports/matched_contact/matched_contact.py>`
to compare the two solvers on a dielectric-filled parallel-plate input
guide. The script puts the input port first at an air-to-dielectric cut
and then at the exterior face. It compares both results with the analytic
reflection from a second, physical junction 24 mm inside the device.

.. _solver-commands:

Where does each command go?
---------------------------

Choose the column for the object receiving the command. For standalone
FDTD or DGTD, start with ``scene.add(...)``. A coupled model uses **both**
of the last two columns. The **Yee host** column describes ``scene.add(...)``
and **Inside subgrid** describes ``subgrid.add(...)`` on a ``SubGridDGTD``.
Coordinates alone do not transfer a command from the host to the subgrid.

* **Accepted** means the solver uses the command. Some entries name its
  effect or the required owner instead.
* **Restricted** means the solver accepts only some configurations. The
  :download:`command map <_includes/solver_api.csv>` lists the conditions.
* **Ignored** means the setting appears in ``scene.validate().ignored``
  and a normal run warns. Pass ``strict=True`` to ``validate`` or ``run``
  to turn this into an error.
* **Rejected** means the placement or feature is unsupported. A check
  may happen when adding the object, preparing the model or running it.
  A successful preview does not check every physical constraint.

.. list-table:: Domain, mesh and time controls
   :class: api-parameters
   :header-rows: 1
   :widths: 30 14 21 15 20

   * - Command
     - FDTD
     - Standalone DGTD
     - Yee host
     - Inside subgrid
   * - ``Domain``
     - Required
     - Rejected
     - Required
     - Rejected
   * - ``DGTDDomain``
     - Rejected
     - Required
     - Rejected
     - Rejected
   * - ``SubGridDGTD``
     - Makes a coupled model
     - Rejected
     - One per subgrid
     - Rejected
   * - ``Discretisation``
     - Cell sizes
     - Reference spacing and automatic mesh sizing
     - Cell sizes
     - Rejected
   * - ``DGTDMesh``, ``DGTDSolver``
     - Ignored
     - Scene or domain
     - Ignored
     - Accepted
   * - ``DGTDMeshRefinement``, ``DGTDHPRefinement``
     - Ignored
     - Scene or solver
     - Ignored
     - In the subgrid solver only
   * - ``TimeWindow``
     - Accepted
     - Accepted
     - Host and all subgrids
     - Rejected
   * - ``TimeStepStabilityFactor``
     - Yee step
     - Scales default Courant factor
     - Yee step
     - Rejected
   * - ``Convergence``
     - Restricted
     - Scene or solver
     - Rejected
     - Rejected

On a bounded standalone DGTD domain an explicit ``DGTDMesh`` or a fixed
``.msh`` file disables the mesh sizing role of ``Discretisation``. Its
physical conversions still apply. The preview reports the unused sizing
role, so strict mode can flag even this partial change. Avoid combining
``TimeStepStabilityFactor`` with an explicit ``DGTDSolver(courant=...)``
on a standalone domain.

.. list-table:: Geometry, boundary conditions, sources and outputs
   :class: api-parameters
   :header-rows: 1
   :widths: 30 14 21 15 20

   * - Command
     - FDTD
     - Standalone DGTD
     - Yee host
     - Inside subgrid
   * - ``GmshGeometry``, ``STEPGeometry``
     - Rejected
     - Domain only
     - Rejected
     - Accepted
   * - ``Box``, ``Material``
     - Accepted
     - Accepted
     - Accepted
     - Accepted
   * - ``Edge``, ``MagneticEdge``, ``GeometryObjectsRead``, ``GeometryView``
     - Accepted
     - Rejected
     - Accepted
     - Rejected
   * - ``MagneticAveraging``, ``DispersiveAveraging``
     - Accepted
     - Ignored
     - Accepted
     - Rejected
   * - ``PMLThickness``
     - Outer grid
     - Outer domain
     - Outer grid
     - Rejected
   * - ``Waveform``, ``ExcitationFile``
     - Accepted
     - Accepted
     - Accepted
     - Shared with host
   * - ``HertzianDipole``, ``MagneticDipole``
     - Yee source
     - Check reference spacing
     - Yee source
     - Native DGTD moment
   * - ``Rx``, ``RxArray``, ``Snapshot``
     - Yee fields
     - DGTD fields
     - Yee fields
     - DGTD fields
   * - ``EigenmodePort``
     - Restricted
     - Restricted
     - Restricted
     - Restricted
   * - ``VirtualWaveguide``
     - Restricted
     - Rejected
     - Restricted
     - Rejected

For a matched DGTD guide use ``EigenmodePort(matched=True, ...)``. Check
the 2D and 3D restrictions before moving an aperture, terminal network or
far-field request.

.. rubric:: Check the DGTD subgrid mesh before running

This preview configures a 3 GHz mesh and second-order fields on one
subgrid. The two settings use the subgrid ID as a prefix in the report.

.. code-block:: python

   import gprMax as g

   scene = g.Scene()
   scene.add(g.Domain((0.09,) * 3))
   scene.add(g.Discretisation((0.003,) * 3))
   scene.add(g.PMLThickness(4))
   scene.add(g.TimeWindow(time=1e-9))
   scene.add(g.Waveform(wave_type="ricker", amp=1, freq=1e9, id="pulse"))

   subgrid = g.SubGridDGTD((0.024,) * 3, (0.048,) * 3, id="insert")
   subgrid.add(g.DGTDMesh(max_frequency=3e9))
   subgrid.add(g.DGTDSolver(field_order=2))
   scene.add(subgrid)

   report = scene.validate(strict=True)
   print(report.settings["insert.DGTDMesh"])
   print(report.settings["insert.DGTDSolver"])

Moving the two ``subgrid.add(...)`` calls to ``scene.add(...)`` makes
strict validation fail. Without strict mode the host ignores both
commands and the subgrid uses its own defaults. The constructor arguments
``SubGridDGTD(..., mesh=..., solver=...)`` are equivalent to adding the
two settings to the subgrid.

.. rubric:: Look up any public command

Browse the :doc:`DGTD_API_reference` by task or use the downloadable table.

:download:`Download the complete command map (CSV) <_includes/solver_api.csv>`
and filter **Public name**. The map separates 2D and 3D for standalone
DGTD and for subgrids. **Restricted** means that only certain options,
dimensions, geometries or backends work. Check **Notes** for these limits,
the required owner and differences in units. **Nested** means to pass the
object as an argument to another command. **N/A** covers cases outside that
column, including result types and post-processing helpers.

The last columns give the call signature, accepted keyword names and
source locations. A valid keyword can still have solver-specific limits.

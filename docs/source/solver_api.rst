Switching between FDTD and DGTD
================================

Switch a scene
--------------

Try a shared, two-dimensional model before converting a larger simulation.
This Python script runs both solvers and reads the results. Install gprMax
and Gmsh, then run it in an empty directory. The domain constructor is
the only change to the input. Repeat at a second spacing to see how the agreement changes.

Both models launch a z-directed pulse in air and record ``Ez`` 40 mm
away. The explicit spacing gives both models the same dipole conversion
and a 20 mm absorbing layer on each active face. A physical time window
keeps the requested duration fixed. The final sample times can differ.

.. code-block:: python

   from math import inf
   import gprMax as g
   import h5py
   import numpy as np

   def model(domain, *, duration=1e-9, spacing=0.002, **domain_settings):
       scene = g.Scene()
       scene.add(domain(p1=(0.160, 0.120, inf), **domain_settings))
       scene.add(g.DomainMode("TM"))
       scene.add(g.Discretisation(p1=(spacing,) * 3))
       scene.add(g.PMLThickness(thickness_m=0.020))
       scene.add(g.TimeWindow(time=duration))
       scene.add(g.Waveform(wave_type="ricker", amp=1, freq=3e9, id="pulse"))
       scene.add(g.HertzianDipole(p1=(0.060, 0.060, inf),
                                  polarisation="z", waveform_id="pulse"))
       scene.add(g.Rx(p1=(0.100, 0.060, inf), outputs=["Ez"], id="probe"))
       return scene

   def probe(path):
       with h5py.File(path, "r") as out:
           field = out["rxs/rx1/Ez"]
           dt = field.attrs["SampleInterval"]
           times = field.attrs["TimeSampleOffset"] + np.arange(field.size) * dt
           return times, field[:]

   def compare(spacing, prefix):
       def run(domain, name):
           stem = prefix + name
           g.run(scenes=[model(domain, spacing=spacing)], outputfile=stem,
                 hide_progress_bars=True)
           return probe(stem + ".h5")

       t, yee = run(g.Domain, "yee")
       td, dgtd = run(g.DGTDDomain, "dgtd")
       keep = (td[0] <= t) & (t <= td[-1])
       diff = yee[keep] - np.interp(t[keep], td, dgtd)
       return np.linalg.norm(diff) / np.linalg.norm(yee[keep])

   print("4 mm relative L2 difference", compare(0.004, "coarse_"))
   print("2 mm relative L2 difference", compare(0.002, ""))

**Check the comparison.** Inspect ``coarse_yee.h5`` and ``coarse_dgtd.h5``
for the 4 mm run, then ``yee.h5`` and ``dgtd.h5`` for the 2 mm run.
The layers stay 20 mm thick while the spacing halves.
A CPU run gave relative differences of 0.0094 and 0.0024 respectively.
The decrease shows closer agreement at this probe as the two
meshes are refined. It does not measure either solver's absolute error.
The interpolation uses only the shared time interval. A zero reference
trace makes this relative measure undefined. Check the active components
and extend the window if the wave has yet to reach the probe.

What to check before changing the domain
----------------------------------------

Call ``scene.validate()`` on both versions. Examine the effective spacing,
PML and ignored options. Preview checks the declarations. Source placement,
material interfaces and the actual port boundaries can still fail during a
build. Run a small model through output before starting a scan.

.. list-table:: Changes that affect a shared model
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
     - DGTD preview rejects a positive invariant step, an implicit
       step on a varying axis or an infinite active endpoint.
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

Use the :download:`API comparison table <_includes/solver_api.csv>` for
the accepted parameters and restrictions in 3D, 2D and coupled models.

.. _solver-sphere-comparison:

Which solver would you use for a metal sphere?
----------------------------------------------

Suppose you need the radar cross section (RCS) of a perfectly conducting
sphere in air from 2 to 5 GHz. You want the angular pattern to agree with
the analytical Mie solution to within **2% RMS** across the band. Is it worth
meshing the whole domain, or just the sphere's surroundings?

We ran the same scattering experiment three ways. The sphere has a radius
of 16 mm and sits at the centre of a 120 mm cube. In FDTD its radius spans
only 6.4 cells, so the grid gives it a stepped outline. The other two
models fit curved tetrahedron faces to the sphere.

.. list-table:: Three runs per configuration on one NVIDIA TITAN RTX, median values
   :header-rows: 1
   :widths: 20 33 16 14 17

   * - Solver
     - Spatial resolution
     - RCS error
     - Solve
     - Total run
   * - FDTD
     - 48 × 48 × 48 cells, 2.5 mm
     - 33.987%
     - 1.023 s
     - 1.709 s
   * - DGTD
     - 11,218 tetrahedra
     - 0.247%
     - 6.336 s
     - 10.670 s
   * - FDTD with a DGTD subgrid
     - Same Yee grid with 1,242 tetrahedra in a 40 mm cube
     - 1.069%
     - 2.804 s
     - 13.070 s

**On this GPU, choose standalone DGTD.** Both fitted meshes met the
2% target. The subgrid advanced the fields more than twice as fast as
standalone DGTD, but setting up the coupled model took enough time to
reverse the result overall. If you need less than 1% error, only standalone
DGTD met that target here.

**On the CPU, the subgrid was the faster choice at 2%.** In a
:download:`single CPU run per model <_includes/solver_sphere_cpu.csv>`
with two OpenMP threads on an Intel Xeon Silver 4210, the errors agreed
with the GPU results to the precision shown. FDTD took 1.32 s overall,
the subgrid 49.52 s and standalone DGTD 305.48 s. The subgrid is worth
trying when a small, detailed region sits inside a large regular grid.
Measure the total time again for your own hardware and recording window.

**For a quick first look, try FDTD.** We also ran a separate CUDA
study changing only ``Discretisation`` in the FDTD model.
The error fell to 17.07% at 1.25 mm and 8.34% at 0.625 mm. The finest
grid used 64 times as many cells as the original grid. The
:download:`FDTD resolution study <_includes/solver_sphere_fdtd_spacing.csv>`
shows each run. Compare solvers at your required accuracy before choosing
one for a long study.

.. figure:: ../../images_shared/solver_sphere_comparison.png
   :alt: At 3.5 GHz both fitted meshes track the Mie curve. Across seven frequencies the error stays below 0.5% for DGTD and 2% for the subgrid.

   Left, the scattering pattern from forward (0°) to backward (180°) in
   the horizontal plane. Right, the relative error over both planes on
   a logarithmic scale. The figure shows the first CUDA run of each model.

Reproduce the comparison
^^^^^^^^^^^^^^^^^^^^^^^^

From the repository root or a workspace created with
``python -m gprMax.examples copy``, run the following command.
Omit ``--gpu 0`` for a CPU run and ``--repeat 3`` for a single pass.

.. code-block:: console

   python examples/rcs/pec_sphere/compare_solvers.py --gpu 0 --repeat 3 --output sphere-comparison

Use a fresh output directory for each comparison. The script writes an
HDF5 file for each run, a plot and ``timings.csv``.
You can also save :download:`compare_solvers.py <../../examples/rcs/pec_sphere/compare_solvers.py>`
and its helper :download:`plot_pec_sphere_rcs.py <../../examples/rcs/pec_sphere/plot_pec_sphere_rcs.py>`
in the same directory. The :download:`measurements behind the table <_includes/solver_sphere_timings.csv>`
include the errors at each frequency.

The script imports ``gprMax as g`` and ``numpy as np``. Call
``build_scene("fdtd")``, ``build_scene("dgtd")`` or ``build_scene("hybrid")``
to get a single model. The three share the excitation and observation
surfaces. For the subgrid, put the sphere **inside the patch** so only DGTD represents
its surface. In the standalone model the extra vacuum box keeps the
plane-wave injection elements clear of the absorbing layer.

.. literalinclude:: ../../examples/rcs/pec_sphere/compare_solvers.py
   :language: python
   :start-at: CASES =
   :end-at: return scene

How the comparison works
^^^^^^^^^^^^^^^^^^^^^^^^

* **Excitation and output.** A 3.5 GHz Ricker pulse travels along +x
  with the electric field along z. Each model uses a 15 mm absorbing
  layer, a 1.6 ns requested window and the same closed 80 mm near-to-far
  surface. The Yee clock rounds the last sample up to 1.6033 ns.
* **Mesh and stepping.** Both DGTD regions use the ``coarse`` preset
  at 6 GHz with quadratic fields and geometry (P2/Q2). Standalone DGTD
  uses LTS-AB3. The subgrid uses LTS-Verlet with broadband interface
  matching. These runs use fixed meshes. See :ref:`dgtd-monopole-refinement`
  to try local mesh refinement.
* **Accuracy.** At each of seven frequencies spaced 0.5 GHz apart, take
  61 directions at 3° intervals in each of the x-y and x-z planes.
  Compare the two cuts with the perpendicular and parallel Mie solutions
  respectively. Use linear RCS in square metres for this calculation.
  The table reports the root mean square of the seven relative errors,
  giving each frequency equal weight.

  .. math::

     e_f = \frac{\lVert \sigma_f - \sigma_f^{\mathrm{Mie}}\rVert_2}
                 {\lVert \sigma_f^{\mathrm{Mie}}\rVert_2},
     \qquad \mathrm{error}\,(\%) = 100 \sqrt{\frac{1}{7}\sum_f e_f^2}.

* **Timing.** For the table, each model ran three times in double precision with two
  OpenMP threads, Gmsh 4.15.2 and a warm CUDA kernel cache. **Solve**
  uses the solver's ``time_loop_seconds`` attribute in the :doc:`output`
  file. **Total run** measures the entire ``g.run`` call, including
  mesh generation, setup, solving, far-field evaluation and writing the
  file. Mie evaluation and plotting happen outside both timers.
  Hardware, mesh generation and first-use compilation can change the times.

Choosing for other models
-------------------------

.. list-table::
   :widths: 28 31 41
   :header-rows: 1

   * - Model
     - Start with
     - What to check
   * - Layered soil, a voxel survey, or a large regular grid
     - ``Domain`` for FDTD
     - Check cells per shortest material wavelength, the smallest gap
       and the staircase error at curved interfaces.
   * - A curved or oblique interface, a thin fitted feature, or a STEP assembly
     - ``DGTDDomain`` for DGTD
     - Check part boundaries, element quality, local sizes and polynomial
       orders. Small elements and high orders can limit the time step.
   * - A small detailed region inside a much larger Yee grid
     - ``Domain`` with ``SubGridDGTD``
     - Check the interface restrictions in :doc:`DGTD_subgrid`.
       The host controls the run and the output clock.
   * - A model invariant along one axis
     - Either domain with an infinite extent and ``DomainMode``
     - Choose TE or TM from the source polarization. Confirm the model,
       material variation and requested components fit the reduction.

For a first comparison use the same physical time, excitation band and
probe coordinates. Refine the grid or mesh independently until the quantity
of interest changes less than your tolerance. Then compare run time and
memory at that accuracy. Equal cell and element counts have different costs.

The :ref:`standard installation <installation-pypi>` includes Gmsh on
x86-64 Linux and Windows and on Intel and Apple Silicon Macs. A build
on ARM Linux skips this dependency. If Gmsh is missing, FDTD still runs.
Starting a model with ``DGTDDomain`` or ``SubGridDGTD`` raises an
``ImportError`` with installation instructions.

What happens to each command?
------------------------------

.. list-table::
   :header-rows: 1
   :widths: 32 34 34

   * - Scene declaration
     - FDTD
     - Standalone DGTD
   * - ``TimeWindow``, ``Waveform``, ``Material``, common solid primitives,
       dipoles, ``Rx``, ``Snapshot``, ``EigenmodePort``
     - Yee cells, edges and faces
     - Fitted elements and field interpolation. Check the comparison
       table for material, port and output restrictions.
   * - ``Discretisation``
     - Sets cell spacing. A missing value can be inferred as described below.
     - Reference spacing for physical conversions and automatic mesh sizing.
       An explicit mesh disables only the sizing role.
   * - ``DGTDMesh``, ``DGTDSolver`` added to the scene
     - Ignored with a warning
     - Control element size, order, time integration and precision.
       Omitted choices use reported defaults.
   * - ``MagneticAveraging``, ``DispersiveAveraging``
     - Apply Yee averaging controls
     - Ignored with a warning
   * - ``PMLThickness``, ``TimeStepStabilityFactor``
     - Grid layers and a fraction of the Yee stability limit
     - Absorbing layer depth and a fraction of the DGTD stability limit
   * - ``Convergence``
     - Optional early stopping on a supported standalone grid
     - Optional early stopping for a supported standalone domain
   * - STEP solids
     - Voxelize with ``STEPtoVoxel``, then read the saved grid
     - Add ``STEPGeometry`` to the domain to mesh the CAD interfaces

A solver-specific numerical control may become inactive. A physical
feature without a supported representation raises an error. For example,
a DGTD scene containing a legacy virtual guide must move the termination
settings onto ``EigenmodePort``. Check the CSV before moving a specialized
source, boundary, material law or output between domains.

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

For example, these two numerical controls can stay on a shared scene.

.. code-block:: python

    scene = model(g.DGTDDomain)
    scene.add(g.DGTDMesh(max_frequency=12e9, max_size=0.003))
    scene.add(g.DGTDSolver(field_order=3, time_integrator="rk4"))
    report = scene.validate()
    print(report)
    print(report.settings, report.defaults, report.ignored)

On DGTD these declarations choose the mesh and time integrator. On FDTD
they are inactive and the existing Yee spacing still determines the grid.
The order in which you add commands to the scene does not affect this
selection. Assign each active setting once, either on the scene or on the
domain. Add the settings for a coupled patch to its own ``SubGridDGTD``.
When the patch uses ``interface_matching="auto"``, the preview reports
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
and evaluates operators in double precision. Metal uses single precision.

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
* With ``Discretisation``, automatic DGTD sizing uses the normal P2
  preset and limits element size to twice the smallest active spacing.
  The design band also limits size in each material. A nonzero analytical
  waveform contributes four times its frequency. When no band is available
  a warning gives the nominal free-space frequency used for sizing.
  Geometry remains conformal.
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
* The electric dipole current is multiplied by one edge length to give
  the DGTD moment. The magnetic dipole already specifies a moment. In 2D
  both moments are divided by the invariant thickness. These conversions
  preserve the waveform for other sources.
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

For a DGTD-only model, pass the mesh and solver directly to the domain
when creating the scene.

.. code-block:: python

    scene = model(
        g.DGTDDomain,
        mesh=g.DGTDMesh(max_frequency=12e9, max_size=0.003),
        solver=g.DGTDSolver(time_integrator="rk4", courant=0.6),
    )
    print(scene.validate())

An explicit mesh wins over automatic sizing. Choose either an explicit
Courant factor or ``TimeStepStabilityFactor``. Without ``Discretisation``,
native DGTD conventions apply, including integrated dipole moments and
mesh-based PML counts and zero PML when omitted. Two corners allow a
translated domain. For a Yee model containing a DGTD patch use
:doc:`DGTD_subgrid`.

STEP input remains solver-specific. Add ``STEPGeometry`` directly to
``DGTDDomain`` or ``SubGridDGTD`` to mesh the original CAD solids and
interfaces. For FDTD, use the :doc:`inc_STEPtoVoxel` toolbox and
``GeometryObjectsRead``.
Compare part assignments, scale, rotation centre and final bounds when
using the same CAD model in both workflows.

.. _shared-convergence:

Stopping when the transient has settled
---------------------------------------

By default both domains run to the requested ``TimeWindow``. For a pulse
with a long decay, set a generous upper bound and add one convergence
policy to the scene. The same call works with either domain.

.. code-block:: python

    scene = model(g.Domain, duration=6e-9)
    scene.add(g.Convergence(frequencies=(2e9, 3e9, 4e9)))
    g.run(scenes=[scene], outputfile="pulse")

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

Set ``interval`` in seconds to change the check spacing. The default is one
period of the lowest positive monitored frequency, rounded up to a sample.
For example, ``g.Convergence(interval=1e-10, consecutive=4, min_time=2e-9,
frequencies=(10e9,))`` requires four successful checks after 2 ns or the
end of the excitation, whichever is later. FDTD GPU checks synchronize
fields and new observations to the host. Very short intervals can cost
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

Automatic FDTD tracking can insert additional mode-solve frequencies while
preserving the DFT bins on ``EigenmodeBand``. Use the port's ``anchors``
for initial solves. ``EigenmodeExcitation.frequency`` and
``EigenmodeExcitation.frequencies`` are ignored with a warning. Set
``tracking="legacy"`` for the older FDTD tracking method. Manual degenerate
groups select that method unless automatic tracking is requested explicitly.
DGTD uses its own finite-element tracking and verification settings.

On a standalone Yee grid, CPU, CUDA and Metal support 2D matched guides and
passive surface-impedance walls. An aperture crossing an impedance wall
still needs an internal plane and a locally uniform wall and host medium.
The ordinary volume-material rule below applies away from those walls.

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

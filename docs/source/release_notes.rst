*************
Release notes
*************

Unreleased
==========

These changes reduce per-time-step host overhead in the Apple Metal backend
and correct both homogeneous plane-wave launch and eigenmode ports cut by
PMC symmetry planes. They also introduce a tetrahedral time-domain solver
for geometry-conforming models.

Switching solvers and stopping transients
-----------------------------------------

* Install ``gprMax[dgtd]`` for the Gmsh mesher on x86-64 Linux and
  Windows and on Intel and Apple Silicon Macs. On ARM Linux, supply
  Gmsh separately. FDTD runs without Gmsh.
* FDTD and DGTD accept a size or two opposite domain corners. The
  lower corner can be negative. Use ``Domain(lower, upper)`` or
  ``DGTDDomain(lower, upper)``. FDTD output records the physical
  origin, and ``GeometryObjectsRead`` uses the saved ``origin_xyz``
  unless you set ``p1`` explicitly.
* Choose ``Domain`` or ``DGTDDomain`` on a Python scene. The shared
  declarations, solver-specific settings and STEP workflows are listed
  in :ref:`dgtd-migration`. Preview the active settings with ``Scene.validate()``.
  Runs warn when numerical controls are inactive or selected automatically.
  Pass ``strict=True`` to reject inactive settings.
* Standalone FDTD and DGTD accept ``scene.add(g.Convergence(...))``.
  Both solvers and the CST toolbox use ``energy_db=-30`` for early stopping.
  DFT checking is optional. Set ``dft_tolerance=0.01`` to require a 1% limit.
  Replace the former ``energy_tolerance`` ratio with its value in dB.
  For example, ``energy_tolerance=1e-6`` becomes ``energy_db=-60``.
  The requested ``TimeWindow`` remains the upper bound.
  See :ref:`shared-convergence` for supported excitations and outputs.
* Both solvers accept ``rcs_incident_floor_db`` on frequency-domain NTFF
  and KSIR transforms. This setting marks weakly excited bins invalid.
  Existing thresholds are preserved when the option is omitted.

Volume ports and CST projects
-----------------------------

* In 3D FDTD, ``VoltageSource``, ``TransmissionLine`` and ``NetworkTerminal``
  accept :ref:`tagged voxel volumes <fdtd-volume-terminal>` through
  ``gap`` and ``polarisation``. Points and endpoint pairs retain their
  existing Yee-edge behaviour.
* In 3D DGTD, ``VoltageSource``, ``TransmissionLine`` and ``NetworkTerminal``
  use :ref:`finite-radius lines <dgtd-terminal-geometry>` for point and
  endpoint placements. Set ``radius="auto"`` (default) or a positive
  radius in metres. A warning gives the resolved radius. With one point
  the assumed length is 1/10 of the design free-space wavelength. Two
  endpoints set the length. A named gap supplies the physical geometry.
  Existing point and line models can therefore give different impedances.
* A :ref:`tagged Plate <dgtd-args-sheet>` defines a rectangular current sheet for 3D DGTD.
  Standalone runs use the upwind electric flux including the imposed
  magnetic jump. Subgrids use the central trace.
* Eligible standalone LTS-AB3 runs automatically try local mesh refinement
  beside feeds while preserving the requested field order and dimensions.

Opaque sheets and diagonal contacts
-----------------------------------

* FDTD accepts scalar surface impedances on plates, flat triangles and
  zero-thickness cylindrical sectors. Each side of the sheet reflects
  independently. Oblique volumes may leave diagonally touching voxels.
  Separate field samples keep disconnected regions isolated on CPU,
  CUDA and Metal. See :doc:`impedance_surfaces` for placement limits.

Matched eigenmode ports
-----------------------

* FDTD and DGTD now accept ``EigenmodePort(..., matched=True)`` for a
  terminated guide, ``matched=False`` for a physical feed, or a dictionary
  of guide settings. For ordinary volume materials the matched guide uses
  the device-side cross-section. The physical feed can end at a material
  change or at a standalone domain face. See :ref:`dgtd-migration` for placement
  and boundary conditions.
* The FDTD declarations ``VirtualWaveguide`` and ``#virtual_waveguide``
  **will be removed in gprMax 5.0**. They currently
  emit a ``FutureWarning`` and retain the original internal-plane and
  two-sided material checks. DGTD rejects both legacy forms.
  Remove the separate declaration and set ``matched=True`` on the same
  ``EigenmodePort``, or ``matched=true`` on its ``#eigenmode_port`` line.
  See :ref:`legacy-virtual-waveguide` for custom settings.

DGTD and Yee–DGTD subgrids
--------------------------

* The :doc:`CST toolbox <inc_CST>` imports supported tetrahedral
  frequency-domain projects. DGTD controls meshing and convergence.
  For example, a run on ``antenna.cst`` stores results in
  ``antenna/Result/`` and ``antenna/DGTD/``. Use ``--output`` to
  create a separate project copy.
  Edge ports use automatically sized lines. Rectangular face ports use
  :ref:`fitted current sheets <dgtd-args-sheet>`. The toolbox reads the
  saved port modes and excitation selection. CST can display active
  S-parameters, directivity, gain, realized gain and both polarization
  components. The importer reads diagonal
  media, mass density, loss tangents, electric Debye, Lorentz and Drude
  poles, general dispersion terms and opaque impedance walls. Inspect
  passive fit errors for sampled data in ``--inspect`` or ``materials.json``.
* :doc:`DGTD_plane_wave` describes the ``PlaneWave`` command. It accepts
  angles, an axis or an integer normal. The existing FDTD commands select
  the same source when placed in a DGTD domain or subgrid.
* When an isolated waveguide mode crosses cutoff, the DGTD tracker uses
  electric-field overlap to preserve its phase reference. This corrects
  a phase error in broadband transmission through a straight guide.
* :doc:`DGTD` solves Maxwell's equations on a Gmsh mesh with P1–P6 fields
  (P2 by default) on Cython/OpenMP, CUDA or Metal. Standalone runs support
  LTS-AB3 (default), AB3 and RK4. All three work with plane waves,
  hard and resistive voltage sources, transmission lines, magnetic
  frills, network loads and modal feeds.
  Domain and port absorbers integrate their damping profiles over the
  tetrahedra. The mesh reader accepts signed physical group tags returned
  by Gmsh 4.11 for reversed surfaces.
* Set ``mode_solver="cuda"`` or ``mode_solver="metal"`` on a 2D or 3D FDTD or
  DGTD ``EigenmodePort`` for :ref:`GPU aperture solves <dgtd-cuda-modes>`.
  Larger apertures use refined shift-and-invert Arnoldi. The port solver
  defaults to CPU and can be selected independently of time stepping.
  The DGTD mode search accounts for modes localised near strongly
  reactive impedance walls.
* CUDA and Metal combine broadband Yee modal sources at each aperture and
  reduce convergence diagnostics on the device, including SIBC walls
  and matched guides. Planar DGTD now evaluates port and plane-wave
  loads, records spectra and scores P1 mesh refinement on both GPUs.
  Both support layered plane waves and retarded-time KSIR and far fields.
* Metal indirect command replay updates driven dipole and terminal
  amplitudes at each step. This fixes stale point-source amplitudes in
  small Yee-coupled tetrahedral regions.
* Metal now supports HSG ports and matched auxiliary guides. Native Metal
  uses FP32 fields. Select ``gpu_precision="double"`` for software binary64
  on Metal with OpenMP, or ``DGTDSolver(precision="mixed")`` for standalone
  mixed storage. See :doc:`accelerators` for performance considerations.
* :ref:`Distributed DGTD <dgtd-mpi>` supports CUDA and Metal ranks with host-staged
  trace exchange. The RK4 solver supports both triangular and affine
  tetrahedral meshes.
* :ref:`Joint mesh and field order refinement <dgtd-hp>` reuses the
  mesh pilot to try larger elements at higher degree. Enable it with
  ``DGTDMeshRefinement(hp_refinement=True)``. Trials preserve the
  accepted sampling interval and fine step. The default ceiling is P4.
  Standalone domains can request P5 or P6. The :ref:`HDF5 report
  <dgtd-hp-report>` records the decision and any timing comparison.
* Eligible affine tetrahedral runs support compact mixed-order storage
  on OpenMP, CUDA and Metal. Rebuild the Cython extensions when updating
  an existing source checkout to use high-order PML.
* ``DGTDMesh(geometry_order="auto")`` fits generated geometry with linear
  elements for P1 fields, quadratic elements for P2 and cubic elements
  for P3 through P6. Select 1, 2 or 3 to set the geometry order independently.
  Imported ``.msh`` files keep their stored order. The solver uses
  separate affine and mapped kernels. On curved cells the solver
  integrates the physical volume and surface operators, adjusts the
  empirical :ref:`wave step estimate <dgtd-curved-cfl>` for changes in
  the trace and gradient bounds, and accounts for geometry stretch in
  the port ``mesh_valid`` check. See the :ref:`PEC sphere order study
  <dgtd-sphere-orders>` for the standalone and subgrid comparisons.
* :doc:`DGTD_subgrid` couples a triangular mesh in 2D or a tetrahedral
  mesh in 3D to a Yee host. Subgrids support P1–P4 fields on CPU, CUDA
  and Metal. The DG region supports conductivity,
  Cartesian diagonal materials and multipole Debye, Lorentz or Drude
  electric dispersion. Align the subgrid with the Yee grid and place the
  exterior PML on the host. LTS-Verlet (default) and uniform Verlet
  support all :ref:`interface matching profiles <dgtd-interface-matching>`.
  Shared electric edges and adjacent Yee magnetic samples advance on
  the finest DG step. Both methods support DG sources, ports, network
  terminals and impedance walls. See
  :ref:`dgtd-subgrid-ringdown` for closed-cavity energy measurements.
* ``DGTDSolver(time_integrator="auto")`` selects LTS-AB3 for a standalone
  domain and LTS-Verlet for a DGTD subgrid in a single process.
  Both LTS methods accept ``lts_levels`` from 1 to 4 and
  allow up to four step sizes by default. A standalone model records
  one output interval per eight fine steps at four levels. Subgrid
  output remains synchronised to the Yee host. Use ``TimeWindow(time=...)``
  to compare runs of equal physical duration.

Discrete plane waves
--------------------

* Angle and vector sources now launch equivalent waves from reflected model
  corners, including impulses starting at zero. Previously a negative stride
  could change the pulse shape, amplitude and arrival time. Reflected angles
  now use the same integer approximation. This can change the reported vector
  and auxiliary grid size, particularly for unequal cell sizes. The correction
  changes absolute timing even for positive strides: the incoming corner is
  now one launch band beyond the source, a nominal delay of
  :math:`M\,\Delta s/v`. Recheck time gates, phase references and superposed
  waves. See :ref:`dpw-launch`. The two-line layered axial source is unchanged.

Rough surfaces
--------------

* ``#add_surface_roughness`` and ``#add_surface_water`` on the ``xminus``,
  ``yminus`` and ``zminus`` faces of a fractal box now reach the requested
  limits. Previously the rough surface and the water surface on these faces
  were both one cell short, so opposite faces were not mirror images. Models
  with roughness on a minus face change by one cell along the face normal,
  including models that set a seed. The plus faces are unchanged.

Execution
---------

* CUDA and Metal now support :doc:`impedance_surfaces` on 2D TE/TM and 3D main
  grids, including direct eigenmode ports, matched guides and uniformly
  extruded walls in longitudinal PML. The boundary update keeps each
  wall's pole histories on the GPU. Existing CPU inputs work with
  ``gpu=[0]`` on a supported CUDA device or ``metal=True`` on Apple silicon
  in single precision.
* In 2D models with MPI domain decomposition, ``inf`` now resolves to the
  global domain face on a partitioned in-plane axis. Previously, the local
  grid size could truncate geometry or output regions and misplace sources
  or receivers. Rerun affected models. Models using ``inf`` only on the
  invariant axis are unaffected.
* Metal far-field (KSIR and equivalent-current) frequency-domain collection no
  longer spends most of its time in Python: whether each kernel argument is a
  buffer view is now cached per type, instead of being tested with ``hasattr``
  on PyObjC buffer proxies for every argument, surface component and time step.
  The same applies to the Metal SAR collector.
* Metal far-field frequency-domain accumulation is submitted without waiting
  for each dispatch to complete; the command queue is synchronised before any
  download, as before.
* Metal eigenmode-port monitors synchronise only when their DFT phases are
  re-anchored (every 1024 steps) rather than on every time step.
* On an Apple M2 Pro, the User Guide waveguide-fed horn (eigenmode port,
  virtual waveguide, equivalent-current far field) now solves in 5.3 s
  instead of 45.9 s in the reported benchmark. Before/after Metal outputs
  were unchanged; comparison with CPU double precision gave a maximum
  relative difference of 2.36e-5 and a directivity difference of 0.0014 dB.
  Speedups depend on the model and hardware.

Eigenmode ports
---------------

* DGTD eigenmode ports detect single mirrors and finite cyclic and dihedral
  groups of the aperture and mesh. The default basis for a repeated root
  can change to even/odd or angular channels. Both the field export and
  the simulation output record the verified labels in ``modal_basis``.
  DGTD ``mode_polarizations`` requires a verified transverse-vector
  doublet with independent electric moments. For single-mirror apertures,
  select the even or odd mode by index. See :doc:`DGTD_eigenmode` for the angle
  and rotation conventions.

* Driven and receiving Yee eigenmode ports now use ``tracking="auto"`` and
  midpoint refinement by default. Additional cross-section solves can
  increase setup time and change the modal basis and S-parameters. The
  measurement frequencies stay fixed. Set ``tracking="legacy"`` to reproduce
  the previous default. Existing manual ``degenerate`` groups retain legacy
  tracking unless explicitly overridden.
* Automatic Yee tracking uses an in-band midpoint residual limit of ``3e-4``
  and ten times that limit outside the band. The per-interval limits are
  saved in ``mode_tracking/midpoint_tolerances``. Set
  ``tracking_config={"midpoint_refinement": False}`` to warn about
  interpolation errors without refining them. See :doc:`eigenmode_tracking`.
* Automatic mode tracking now defaults to ``verification="fast"``. Set
  ``verification="full"`` to retain the finer-mesh comparison and, for open
  waveguide ports, the larger-window checks.
* Eigenmode ports whose cross-section touches a PMC symmetry boundary now
  solve the correct modes. The port window was closed with artificial PEC on
  every edge, which is right on a PEC symmetry plane but turned a PMC plane
  into an electric wall: for a rectangular guide split along its broad wall,
  TE10 became evanescent across its band. Window edges on a PMC face now leave
  tangential E free and use the image-theory ghost value of tangential H,
  matching the FDTD PMC symmetry update. A quarter model of the User Guide
  horn, with PEC and PMC symmetry planes and the feed guide continued into the
  PML, reproduces the full model's S11 to within 0.0004 dB and 0.002 degrees.
* Surface-impedance walls that cross a PMC symmetry plane keep their boundary
  equations on the cut. A rectangular guide with 20 ohm walls, halved by a PMC
  plane, now gives the modal attenuation of the full guide to round-off.
* Virtual waveguides now reject a port whose aperture is cut by a PMC symmetry
  boundary, rather than closing it with PEC. A window edge on a PMC face is
  still accepted where every affected electric-field sample lies in physical
  PEC or the excluded interior of an opaque surface-impedance volume, as in
  4.0.2. Live surface-impedance boundary samples do not qualify for this exception.
* Automatic mode verification treats a window edge on a PMC symmetry plane as
  a physical wall, so a closed guide reduced by symmetry is classified like the
  full guide instead of reporting insufficient exterior geometry.

Transmission lines and excitation files
---------------------------------------

* In FDTD, the start and stop times of ``TransmissionLine`` and
  ``#transmission_line`` now gate only the excitation. The line can receive
  signals before the generator starts and continues to load the antenna
  after it stops. Previously, the voltage and current froze at the stop
  time, which distorted S11, input impedance and admittance. Use a
  zero-amplitude waveform for a passive receiving line.
* ``ExcitationFile`` and ``#excitation_file`` now accept UTF-8 tables with
  a byte order mark. The first column retains its correct name, including
  an optional leading ``time`` column.

Geometry import
---------------

* ``#geometry_objects_read`` no longer crashes the interpreter when importing
  a geometry file that contains ``/rigidE``/``/rigidH`` alongside ``/ID`` on
  NumPy 2.0.x and 2.1.x. The per-component rigidity transparency comparison
  now runs on a contiguous copy of each window, avoiding an upstream NumPy
  ufunc bug (a strided unsigned array compared against a negative integer,
  fixed in NumPy 2.2.0). Rigid imports remain bit-identical on every NumPy
  version, and the reader now rejects files whose ``/ID`` shape is not
  exactly one larger than the rigid arrays on every axis with a clear error
  instead of undefined behaviour. Using NumPy >= 2.2 is recommended
  regardless.

Fractal surface materials
-------------------------

* ``#add_surface_water`` and ``#add_grass`` again accept a user-defined
  ``water`` or ``grass`` material without dispersion. They previously stopped
  with ``AttributeError: 'Material' object has no attribute 'tau'``.

Source and receiver names
-------------------------

* In ``src_steps``/``rx_steps`` runs, generated names such as ``Rx(x,y,z)`` now
  follow the position used in each model run, with global grid indices under
  MPI. They previously kept the position from the input. Names given by the
  user are unchanged.

The `changes since 4.0.2
<https://github.com/gprMax/gprMax/compare/v.4.0.2...master>`_ lists revisions
merged since the last release.

4.0.2 (Caol Ila)
================

This maintenance-led release collects corrections since 4.0.1, improvements
to eigenmode tracking and geometry conversion, and smaller modelling and
post-processing additions. Automatic eigenmode tracking remains experimental
and opt-in; ``tracking="legacy"`` is still the default.

For installation and upgrades, follow :ref:`installation`. Supported Python
versions remain 3.11--3.13, with CPU wheels for Linux x86-64, Windows x86-64,
and Intel and Apple Silicon macOS. CUDA, OpenCL, Metal and MPI still require
their optional bindings and system runtimes; see :doc:`accelerators` and
:doc:`hpc`. No new mandatory CAD dependency is added to the core installation.

Before reusing reference results, read the changes below to DPW termination,
PMC/PML intersections, eigenmode acceptance, seeded fractal/grass geometry,
CAD voxelisation and antenna placement. Study receiver selection also adds
output metadata that third-party readers may need to handle. This release
does not change the historical main-grid CFL timestep calculation.

NTFF temporal windows
---------------------

* KSIR, equivalent-current NTFF, and layered NTFF frequency transforms accept
  ``hann_end`` in the Python API and hash commands. It leaves the first 80%
  of the sample interval unchanged, then applies a falling half-cosine taper.
  The default remains ``rectangular`` and the full symmetric ``hann`` is
  unchanged. Full Hann is not recommended for transient amplitudes/RCS;
  end-only tapering also needs care and does not repair insufficient decay.
  See :ref:`ntff-frequency-windows`. Port-normalised gain/efficiency still
  require ``rectangular``.

SAR and radiometry temporal windows
-----------------------------------

* The Python API accepts the same optional ``hann_end`` temporal taper for
  SAR and radiometry as for NTFF, with ``WindowTaperFraction=0.2`` recorded in
  HDF5. Rectangular remains the default; existing full Hann weights are
  unchanged. Both hash commands continue to use rectangular windows.
* Document that full Hann can bias source-normalised transient absorption
  and spatial weights, and that an end taper must not suppress genuine
  late-time fields. See :ref:`sar-temporal-windows`. SFCW/FMCW frequency-band
  windows are different operations and are unchanged.
* Enforce the existing rectangular-only restriction for incident/accepted
  port-power normalisation before time stepping instead of failing during
  finalisation after the solve.

Input validation and rounding
-----------------------------

* ``inf`` in the centre of ``#sphere`` and ``#ellipsoid`` now follows the documented 2D
  single-point convention (interior reference layer on the invariant axis, domain faces on
  in-plane axes) instead of crashing with a raw ``decimal.InvalidOperation``; in 3D models
  it is rejected with the standard "'inf' is only allowed in a coordinate when the model is
  in 2D mode" error. NaN centres are rejected with a clear message.
* The spatial discretisation of ``#snapshot`` and ``#geometry_view``, and the step size of
  ``#rx_array``, must be finite; ``inf``/NaN previously crashed in the internal rounding
  helper and now raise a clear "step size must be a finite value" error. In 2D models,
  write any finite value on the invariant axis for snapshots (one plane is exported
  regardless) and zero for ``#rx_array`` axes that should not step.
* The internal rounding helper ``round_int`` now raises ``ValueError`` for non-finite
  input instead of exposing a raw ``decimal.InvalidOperation`` or the cryptic
  "cannot convert NaN to integer" error. Its finite rounding behaviour is unchanged.
* Decimal-boundary flooring in ``round_float`` no longer drops a value one
  unit below an exact decimal boundary. The main-grid CFL calculation retains
  its historical rounding explicitly, rather than inheriting this helper
  change. Invalid decimal-place and allocation-rounding arguments now fail
  with informative errors.
* Domain dimensions, time windows, waveform parameters, material-bin counts,
  grass-blade counts, subgrid refinement ratios and single-use hash-command
  arguments receive earlier validation. Invalid or missing values produce
  clearer errors instead of failing later in numerical routines. Input files
  and included text are read as UTF-8, with clearer decoding errors.
* Material and mixing-model builders, and selected geometry commands, attach
  the validation reason to ``ValueError`` instead of logging it and raising
  an empty exception. Logging outside exception handlers no longer emits a
  spurious ``NoneType: None`` traceback. These diagnostic changes preserve
  the validation conditions, including the Peplinski density checks below.
* ``#rx_array`` rejects negative steps before rounding and rejects sub-cell
  steps on axes with a nonzero extent. Zero remains valid on a fixed axis;
  the coordinate tolerance scales with cell size rather than assuming a
  millimetre-scale model.
* Peplinski soils require positive bulk density below particle density and
  sand/clay fractions whose sum does not exceed one. Invalid combinations
  now fail before material generation. Permittivity evaluation rejects
  non-finite or non-positive evaluation frequencies; this is not a blanket
  ban on signed Fourier frequencies used internally by broadband sources.
* Transmission lines reject time windows too short for their auxiliary
  line, and a DPW angle request that cannot meet its specified tolerance
  reports the failure explicitly. Material databases reject smoothing for
  conductor entries. Nested directional material assignments resolve the
  constituent for each axis correctly.

Toolbox antenna models
----------------------

* The GSSI 2 GHz toolbox model now rounds its centre-bottom placement once,
  preserving its integer-cell geometry and one-cell feed gaps. Previously
  off-grid positions could distort the antenna or collapse its receiver edge.
  Off-grid placements warn with the actual position; existing grid-aligned
  placements at the default orientation retain their geometry and loading.
* An optional ``rotation`` keyword accepts 0, 90, 180 or 270 degrees and
  rotates this antenna in the x-y plane, including both feeds and its receiver.
  At 90/270 degrees the field output
  is ``Ex`` rather than ``Ey``. Port voltages retain the global positive-axis
  convention; see :doc:`inc_GPRAntennaModels` for polarity and survey guidance.
  Other antenna models and the solver's coordinate rounding are unchanged.
* The GSSI 400 MHz subgrid example uses the contributed antenna's supported
  2 mm resolution. The antenna design itself has not been rescaled to 1 mm.

Fractal volumes and rough surfaces
----------------------------------

* ``#add_surface_roughness`` and ``#add_grass`` now reject, with a clear
  error message, a surface footprint that discretises to a single cell in
  both in-plane directions (including footprints that only round down to
  it, e.g. 1.4 x 1.4 cells at the model discretisation). Such a footprint
  has a one-sample spectrum, so after the DC component is removed the
  height field is identically zero and the generator previously crashed
  with a raw ``FloatingPointError: divide by zero``. Footprints of at
  least 2 cells in one in-plane direction - including 1-cell-wide strips
  (1 x N or N x 1 cells) - are unaffected by this guard.
  The same guard protects the serial, 2D TE-shadow and MPI-distributed
  fractal-surface generators.
* **Same-seed fractal geometry can change:** fractal volumes and rough
  surfaces now centre their spectral filters on the actual FFT DC position.
  Regenerating them with the same seed can therefore give different geometry
  when any fractal-generation dimension is odd-sized or a single cell. These
  are the dimensions of the fractal being generated, not necessarily those of
  the overall model domain. Fractals whose generation dimensions are all even
  are unaffected, and previously exported geometry is unchanged; reuse it
  where earlier geometry must be reproduced exactly. The separate grass
  random-stream correction below can change grass even on even-sized grids.
* **Seeded grass geometry changes:** blade curvature and root-walk generators
  now use six independently derived random streams instead of restarting
  each stream with the same seed. This removes artificial correlations that
  constrained the bending and root walks. A specified seed still reproduces
  the geometry with unchanged inputs in this release, but does not reproduce
  the older correlated geometry. Keep exported geometry if the earlier
  realisation is required.
* Grass construction supports MPI domain decomposition, with consistent
  geometry across ranks, including runs without an explicit seed. Whole-number
  fractal seeds are validated before generation; the two-cell TE construction
  continues to preserve invariance.

Discrete plane waves
--------------------

* **New default termination of the auxiliary 1D grid:** the absorbing layer
  at the end of each plane wave's 1D grid is now designed for the solver
  precision: ``sum(|m_i|) * N`` cells with ``N = 160`` in double and ``N = 20``
  in single precision, grading order 6 and a design target of -320 dB for the
  reflection of the conductivity profile. The previous peak conductivity was
  too large by a factor of the relative permittivity of the background medium.
  The reflection reached by a discrete broadband pulse depends on the model:
  in the test models, the double-precision error relative to an infinite 1D
  grid falls from between -121 and -191 dB to between -214 and -302 dB.
  Single-precision results change only at round-off level.
  ``termination="legacy"`` restores the previous termination and reproduces
  the previous results exactly, except that the axial-y ``Ex`` correction
  below is kept. See :ref:`dpw-termination`.
* **Cost of the new default:** in double precision the layer is eight times
  longer than before (160 instead of 20 cells per unit of ``sum(|m_i|)``).
  This improves absorption but increases the memory of the 1D grid and can
  increase CPU time substantially for plane waves with large integer direction
  mappings. It is not an execution-speed improvement; ``pml_cells=20`` or
  ``40`` keeps most of the earlier cost at reduced accuracy.
* New optional Python-API keyword arguments ``termination``, ``pml_cells``,
  ``pml_order`` and ``pml_r0_db`` on ``DiscretePlaneWaveAngles``,
  ``DiscretePlaneWaveVector`` and ``DiscretePlaneWaveAxial``, set per plane
  wave. The environment variable ``GPRMAX_DPW_TERMINATION`` applies them to a
  whole run, including hash-command input files.
* Axial plane waves: the hard source of the 1D grid now sits a fixed distance
  before the total-field box, so the incident pulse arrives at the same time
  for every termination with at least 20 cells and for ``"extended"``. A layer
  thinner than 20 cells advances the arrival by ``(20 - N) * sum(|m_i|)`` 1D
  cells and is reported with a warning; use at least 20 cells when the arrival
  time matters.
* **Fixed leakage of axial plane waves along y:** the electric TF/SF
  correction for ``Ex`` on the y faces used the material of ``Ey`` and the
  wrong index on the upper face. Axial y plane waves with an ``Ex`` component
  leaked -12 to -23 dB into the scattered-field region; leakage is now below
  -295 dB in double precision. Fixed on CPU/MPI, CUDA, OpenCL and Metal. The
  correction applies whatever the termination, including ``"legacy"``, so
  earlier results of affected models change. Re-run affected models.
* ``#plane_wave_angles`` and ``#plane_wave_vector`` now reject TFSF boxes
  whose face lies on a domain boundary, with a message naming the face. A
  face on the boundary has no scattered-field region beyond it, and the
  non-axial auxiliary 1D grid has no cells outside the domain projection:
  the correction at such a face wrote onto the wall plane (its magnetic-side
  partner is structurally skipped there) while sampling the 1D grid one cell
  outside the buffer, since the kernels compile with bounds checking off.
  Affected models previously built and produced silently wrong fields - in
  test models, total-field amplitudes off by factors of 2.2 to 33 with the
  incident wave leaking into the scattered-field region. Move the box at
  least one cell inside on every axis, or use ``#plane_wave_axial`` for
  normally incident waves that fill or half-fill the domain, whose box may
  span the domain (its two-sided 1D grid keeps valid samples beyond both
  faces).
* A vector/angle discrete plane wave whose active TFSF correction nodes use
  incompatible electromagnetic properties is now rejected. The check follows
  the actual correction kernels and compares only the properties each
  corrected component reads: electric parameters and dispersion for E,
  magnetic parameters for H. A differently named material with equivalent
  component properties is accepted; PEC/PMC on the boundary is rejected.
  Where equivalence cannot be established reliably, a warning is issued
  instead. Such models previously ran and could produce silently incorrect
  incident fields. Use ``#plane_wave_axial`` for layered or half-space
  models.

Scenes, studies and subgrids
----------------------------

* ``gprMax.run(scenes=[scene], n=N)`` can repeat a single scene definition
  without a bare ``IndexError``. Source and receiver stepping work with or
  without ``geometry_fixed=True``; omitting geometry reuse rebuilds the
  definition each time. Run counts are validated before model construction,
  and warnings identify likely redundant repeats or unused scene definitions.
  Multiple distinct scenes are not automatically cycled to satisfy ``n``.
* Completed models no longer remain alive through subgrid references held by
  their scene definitions. This prevents memory accumulating across multi-scene
  runs while retaining reusable scene definitions and geometry-fixed runs.
* Snapshot times are resolved again when a scene is rebuilt, avoiding a
  previously cached iteration being interpreted as a physical time.
* Studies can select receiver recording per case using ``record=False``
  (Python API or study CSV). A muted receiver retains its identity and output
  group but has ``Recorded=0`` and no field datasets. Older files without this
  attribute remain readable. Merged output uses ``MergedOutputSchemaVersion=2``
  and stores unrecorded samples as **NaN columns, not zeros**, with per-input
  flags in ``trace_metadata/rxs/rxN/Recorded``. See :doc:`studies` and
  :doc:`output` before adapting external readers.

* A subgrid whose Outer Surface (``is_os_sep`` main grid cells outside it) is
  not at least one main grid cell inside the domain is now rejected when the
  model is built, with a message naming the axis. Previously such a model
  failed once time stepping started, with a segmentation fault, an
  ``OverflowError`` or an ``IndexError``. A subgrid whose Outer Surface lay
  exactly on the domain's upper edge used to run; it is now rejected too.
* Unsupported MPI/subgrid combinations are rejected before a distributed
  solve starts, with configuration-specific messages. This does not add
  MPI domain-decomposed subgrid support.

PMC symmetry boundaries and PML
-------------------------------

* Fixed missing PML corrections where an upper PMC symmetry boundary meets
  a perpendicular PML. These intersections could produce incorrect fields
  and late-time instability. Electric and magnetic corrections now include
  the required staggered boundary samples on CPU/MPI, CUDA, OpenCL and Metal;
  ordinary PMLs and internal MPI rank boundaries retain their existing extents.
* ``#pml_cells`` now validates and stores the thickness of the faces that
  carry PML. The invariant axis of a 2D model and faces with a declared
  ``#symmetry_boundary`` carry none, so the documented single-value form
  works in 2D models, requested invariant-axis cells are dropped with a
  message, and a thickness that only overflows through a symmetry face is
  accepted. Previously every 2D model raised "too many cells" for any
  positive single value, and the only escape was the six-value form with
  explicit zeros.
* Explicit ``sigma.max=0`` is honoured in distributed PML construction rather
  than being mistaken for an omitted value. Invalid thickness and kappa
  inputs report the relevant constraint, including ``kappamin >= 1``.

Geometry commands and saved models
----------------------------------

* A volumetric hash command such as ``#box: ... a n c`` now raises a clear
  ambiguity error when ``n`` is a material ID, instead of silently replacing
  the directional assignment with isotropic material ``a`` and tag ``c``.
  The guard also covers ``y``, ``Y``, and ``N`` and the other tagged volume
  primitives. Use ``... a n tag=c`` for an explicitly tagged isotropic volume,
  descriptive directional material names, or the unambiguous Python API.
  Ordinary tagged geometry and existing material IDs remain supported.
* ``#magnetic_edge`` / ``MagneticEdge`` supports active magnetic components
  in 2D: the invariant component in TE and in-plane components in TM. Inactive
  orientations are rejected. The documented ``inf`` convention places or
  spans the appropriate reduced-axis samples.
* ``#helix`` / ``Helix`` adds a 3D helical volume with a circular wire section,
  arbitrary axis, handedness and fractional turns. It is a rasterised volume,
  not an unresolved thin-wire source. Fully PEC helices are checked for
  connectivity of their rasterised Yee edges; other materials have resolution
  checks and warnings. See :doc:`helix` for the geometric definition and
  limitations.
* Impedance geometry can round-trip through ``GeometryObjectsWrite`` and
  ``GeometryObjectsRead`` with its companion JSON material database. The
  continuous surface model and boundary markers are restored, the timestep
  margin is applied, and conflicting destination model IDs are rejected.
  Existing SIBC solver/backend restrictions remain; see
  :doc:`impedance_surfaces`.
* Geometry imported into a two-cell TE model preserves invariant voxel and
  Yee-component layers, including files with component arrays. Thickness
  clipping and volume-loop bounds are corrected for partially out-of-domain
  primitives.
* Geometry-view and geometry-object filenames preserve dots in the requested
  basename, including numbered runs, rather than treating everything after
  the final dot as a replaceable extension. VTKHDF tuple shapes are corrected
  for scalar and vector field-data arrays.

STLtoVoxel and geometry import
------------------------------

* **STLtoVoxel cells now match the STL:** the converter fills the cells whose
  centres are inside each closed surface, on a grid whose lower corner is a
  whole number of cells from the origin, using the shared CAD voxelizer.
  Previously objects were 8--21 % too large and shifted by up to one cell
  (a 20 mm cube at 2 mm gave 1101 cells instead of 1000). Converted files
  therefore differ in cell count and grid shape; re-convert STL geometry used
  in existing models and place it with the printed ``p1``.
* **``#geometry_objects_read`` clips placements outside the domain:** a file
  placed with ``p1`` outside the model domain, which the toolboxes suggest
  whenever the source model has negative coordinates, used to shift the whole
  object onto the domain face (voxel-only files), crash with an
  ``IndexError``, or silently write its cells into the middle of the grid
  (files with ``/ID``, ``/rigidE`` and ``/rigidH``; a cube spanning
  [-2, 2] mm at 1 mm placed at the printed origin wrote all 64 cells at the
  origin face instead of the 8 inside the domain). The in-domain part is now
  imported with its own values and the rest is dropped; a file that misses
  the domain entirely on any axis is rejected with a clear error. Under MPI
  such placements still abort during the build; that needs a separate fix in
  the geometry view construction.
* STLtoVoxel writes the grid origin as ``origin_xyz`` and prints the
  ``GeometryObjectsRead`` ``p1`` that keeps the STL coordinates. New options
  ``--rotate``, ``--rotate-about``, ``--scale``, ``--translate``,
  ``--supersample`` and ``--pad-cells``; the settings are recorded in the
  ``conversion_settings`` attribute. The ``parallel`` argument of the
  ``convert`` functions is deprecated and ignored.
* STLtoVoxel accepts ``-o`` / ``--output-dir`` / ``--output`` to choose the
  directory for its HDF5 geometry and companion JSON material database,
  creating missing parent directories. The default remains beside the input
  STL. Voxelisation, placement and existing material-database contents are
  unchanged by the directory choice.
* Imported-geometry grids from STLtoVoxel, CAD and GeometryImport no
  longer gain an empty upper cell when a bound lies on a cell face.
* **Faces on cell centres are voxelised consistently** (CAD and
  STLtoVoxel): a face lying on the plane of the cell centres, such as the top
  of 35 um copper on 70 um cells, was cut as its own triangles and could come
  out as wedges (an 8-element patch array lost 23 % of its copper, the
  ``PROBE_FED`` example half its patch at 70 um), and whether it did depended
  on the grid's origin, so ``--pad-cells`` changed the result. A cell centre on
  a face square to an axis is now inside when the face is a lower side of the
  solid and outside when it is an upper side (a thin part left empty is kept by
  thin-feature preservation, as before), whatever the origin. Edges within
  rounding of a cell centre are decided the same way. For inclined faces,
  the converter resolves ties in global coordinates before choosing the
  sweep axis. Repeating a conversion can change cells whose centres lie
  on an edge or face.
* ``GeometryObjectsRead`` names both cell sizes when the file's resolution
  differs from the model's, and warns when ``p1`` is rounded to a cell corner.

Eigenmode tracking
------------------

* The opt-in automatic tracker supports symmetry-aware subspace continuation
  for PEC, dielectric and SIBC ports. Symmetry is tested about the certified
  active port region, not necessarily the centre of the full numerical
  window. Unequal exterior PEC or unretained SIBC padding can be excluded only
  when proved inactive; active air padding remains part of the problem.
  Additional native Yee-grid symmetry groups and mirror orientations are
  supported. This does not extend SIBC to unsupported execution backends.
* Automatic tracking now resolves longitudinal families and symmetry subgroups
  before selecting polarisation within each eligible doublet. Crossing recovery
  excludes spatially unresolved reference candidates, even when their
  eigenproblem residual is small.

* Broadband automatic tracking checks the Maxwell residual of interpolated
  propagating profiles at interval midpoints. ``midpoint_tolerance`` defaults
  to ``1e-3``; exceedances warn without changing the accepted anchors unless
  ``midpoint_refinement=True`` is requested. Refinement uses the shared solve
  budget. Cutoff handling excludes ineligible channels from excitation and
  physical modal references while retaining successfully tracked profiles
  for diagnostics; inspect the stored validity masks near cutoff. See
  :doc:`eigenmode_tracking` for controls and output diagnostics.

* Shared two-direction ``mode_polarizations`` inputs remain supported in both
  legacy and automatic tracking during the deprecation period, including the
  Python and hash-command forms. Both directions and their signs are preserved;
  valid nonorthogonal pairs remain available. Per-mode/per-group mappings
  require legacy tracking. These forms emit a visible deprecation warning and
  will be removed in **gprMax 5.0**. Prefer one global direction when its inferred
  orthogonal partner matches the intended basis. For a +z-normal port, ``"y"``
  implies y/-x and is not phase-equivalent to an explicit y/+x pair. See
  :doc:`eigenmode_tracking` for compatibility and migration examples.

* Residual acceptance limits change: the general ``residual_tolerance`` default
  increases from ``1e-8`` to ``1e-7``. Mixed-mode acceptance, previously limited
  to a fixed ``1e-9``, now uses the configurable tolerance, including legacy
  degenerate groups. At the default this is a 100-fold relaxation of the mixed
  eigen-residual limit, alongside additional reconstructed Maxwell-residual
  checks where available. Higher-order modes and lossy metallic-waveguide modes
  can have larger numerical residuals, so the previous limits could reject
  otherwise admissible modes. The new ``1e-7`` limit remains a stringent
  residual requirement while accommodating these cases; spatial resolution,
  field consistency, degeneracy, propagation, and power checks still apply.
  To retain the previous mixed-mode limit, explicitly
  set ``EigenmodeTrackingConfig(residual_tolerance=1e-9)``; this also tightens
  the other residual checks. The degeneracy and propagation-branch constraints
  still apply. See :doc:`eigenmode_tracking_theory`.

CAD modelling and STEP exchange
-------------------------------

* The optional :doc:`CAD library <CAD>` supports sketches, solids, sheet
  geometry, assemblies and file exchange. Install ``gprMax[cad]`` to
  work with OpenCASCADE. Run the :doc:`examples <CAD_examples>` without
  starting a solver.
* Load STEP files with ``cad.read_step``. FDTD, DGTD and the command-line
  converter use the same occurrence locations, rotation axes and pivots.
  Rotations act about the global origin by default. Select ``"bbox"``
  to rotate about the centre of the assembly bounds.
* Use ``python -m gprMax.cad voxelize`` to write a reusable HDF5 grid or
  add the assembly to a scene. :doc:`CAD_voxelization` describes the
  material assignments and the coordinates of the imported port markers.
* The CST reader exposes the resolved geometry as a CAD assembly. It can
  read supported STEP operations embedded in saved project histories.

Output processing and plotting
------------------------------

* ``evaluate_saved_surface_dft`` reads KSIR surface DFTs saved by scene
  objects as well as stand-alone monitors, so saved fields can be reevaluated
  at other observation angles without rerunning FDTD. Missing saved DFTs,
  ambiguous names and incompatible conventions receive explicit errors.
  This correction does not add reevaluation of equivalent-current surface
  DFTs.
* Merge and trace-export tools select only the requested numbered file series,
  avoiding similarly prefixed models and previous merged outputs. Receiver
  paths, absent ``nrx``/``Name`` attributes and muted receivers are handled
  consistently in plotting, exports and Marimo. Invalid grid selections and
  missing or unrecorded receivers produce useful diagnostics rather than
  unrelated lookup errors.
* Gathered B-scan plots no longer overwrite the first individual receiver's
  plot. Waveform previews use the solver's
  time-window-to-sample-count convention and accept ``-o`` / ``--output`` to
  save a PNG at a chosen path.
* A-scan and waveform spectra retain all non-negative FFT bins for zero,
  impulse and DC-peaked traces instead of showing an empty or truncated
  frequency axis. Marimo applies the receiver half-step fallback when reading
  magnetic fields from legacy files without explicit timing metadata.
* ImpulseResponse supports the built-in ``gauspulse`` waveform and preserves
  raw CSV waveform identifiers. AntennaPatterns dB rings are anchored at the
  0 dB peak and critical-angle calculations handle their permitted limits.
* Geometry conversion, head extraction, AntennaPatterns, SFCW, FMCW,
  ImpulseResponse and SEG-2/SEG-Y/DT1 exports add input/output alias checks
  and safer staged or recoverable writes. These protect source data and
  existing destinations against the covered validation/write failures;
  multi-file exports are not a single filesystem-wide atomic transaction.
  DT1/HD and PNG-to-HDF5 outputs preserve dotted basenames.
* Head-only geometry extraction crops component IDs, rigid masks and tag
  arrays together with the voxel data, retaining a consistent geometry file.

Execution and documentation
---------------------------

* Metal submits command buffers without waiting after every dispatch and
  sizes PML launches to their slabs, while retaining synchronisation before
  host reads and required transfers. This reduces unnecessary host/device
  waiting; the speedup depends on the model and device.
* Snapshot device allocation validates the selected backend before allocating
  arrays. Example-resource errors identify the operation and path more clearly.
* Eigenmode source/receiver and PML logs format coordinates as ordinary numbers
  rather than NumPy scalar representations; this changes logging only.
* Python user-object argument documentation is expanded for model-building
  tools, and source-install instructions follow the default ``master`` branch.

Review numerical reference results and regenerate affected derived data where
appropriate. For migration from v3, use :doc:`migration_v3_v4`. The
`4.0.2 change history
<https://github.com/gprMax/gprMax/compare/v.4.0.1...v.4.0.2>`_ will identify the
released revisions once the 4.0.2 tag is published.

4.0.1 (Caol Ila)
================

This maintenance release collects corrections since 4.0.0 and refinements to
the existing eigenmode-port functionality. Automatic mode tracking remains
experimental and opt-in; ``tracking="legacy"`` remains the default.

For installation and upgrades, follow :ref:`installation`. Python 3.11--3.13
remains supported, with CPU wheels for Linux x86-64, Windows x86-64, and Intel
and Apple Silicon macOS. GPU and MPI execution still require their optional
bindings and system runtimes; see :doc:`accelerators` and :doc:`hpc`.

Corrections that can change model results
------------------------------------------

* **Discrete plane waves on unequal cell spacings:** correct the z-derivative
  coefficient in the ordinary, non-dispersive CPU auxiliary ``Ey`` update.
  The previous expression could produce incorrect fields or numerical
  instability when ``dx != dz`` and that derivative was active. MPI uses
  the same corrected CPU path. The axial, dispersive and GPU implementations
  already used the correct coefficient. Models with ``dx == dz`` are
  unaffected by this particular correction. Re-run affected CPU/MPI models
  rather than reusing their previous traces.
  (`PR #864 <https://github.com/gprMax/gprMax/pull/864>`_)

* **PML calibration:** automatic boundary-PML ``sigma.max`` calibration now
  samples the entrance plane on the negative faces, consistently with the
  positive faces. Calibration can change when the sampled material
  cross-section differs along the PML normal. Models whose material
  cross-section is constant along that normal are unaffected. This correction
  does not make material discontinuities along the PML normal a
  reflection-free termination.
  (`PR #856 <https://github.com/gprMax/gprMax/pull/856>`_)

* **Modal boundaries:** correct PEC/PMC modal constraints, the default
  eigenvalue guess, and agreement between eigenmode-port windows and their
  virtual waveguides. These corrections also apply with legacy tracking,
  so keeping that tracker does not guarantee identical results to 4.0.0.
  User-specified eigenvalue guesses remain unchanged.
  (`PR #846 <https://github.com/gprMax/gprMax/pull/846>`_,
  `PR #848 <https://github.com/gprMax/gprMax/pull/848>`_)

.. important::

   Every modal port window has a PEC transverse rim. An SIBC wall exactly on
   that rim is treated as PEC in the modal solve and matched guide, removing
   its modelled surface loss there. To retain its impedance, place the wall
   inside the window with at least one opaque voxel beyond it. Open structures
   also need enough transverse space that the artificial PEC rim does not
   materially affect the mode. See :doc:`eigenmode_port`.

Eigenmode tracking and surface-impedance refinements
----------------------------------------------------

* ``tracking="auto"`` adds experimental frequency-dependent mode assignment,
  automatic degeneracy detection and mode-quality diagnostics. Review those
  diagnostics when using it; legacy tracking remains the default.
  ``anchors="auto"`` selects frequency anchors and does **not** enable
  automatic tracking. See :ref:`eigenmode-mode-tracking` and the new TE11 and
  mode-crossing examples in :doc:`examples_advanced`.

* Degenerate-mode polarisation controls accept a shared direction, two shared
  directions, or exact mode assignments. Exact mode mappings require
  ``tracking="legacy"`` and declared degenerate pairs; with automatic
  tracking, use shared directions instead. Invalid, non-transverse or
  insufficiently distinct directions are rejected. See :doc:`eigenmode_port`
  for the Python API and equivalent hash-command forms.

* CPU SIBC/PML and matched guide coupling support uniformly extruded
  heterogeneous, lossy and electrically dispersive retained hosts, subject
  to the documented material and geometry restrictions. SIBC remains
  unsupported on GPU backends, MPI and subgrids. See
  :doc:`impedance_surfaces` and :ref:`virtual-waveguide`.

Reliability, installation and toolboxes
---------------------------------------

* DebyeFit uses loss magnitude when normalising imaginary-part error, avoiding
  a singularity at unit loss. Optimizer adapters honour the iteration budget,
  preserve keyword arguments and support parallel differential evolution.
  Inputs are validated before fitting; invalid parameters raise ``ValueError``
  instead of exiting Python. Zero-strength poles are omitted from exported
  materials, including lossless fits. The Rawdata conductivity/sign convention
  and the legacy weight solver's limitations are clarified in
  :doc:`inc_DebyeFit`. Re-run affected fits rather than reusing their old error
  estimates or automatic pole counts.

* Accept valid asymmetric PML thicknesses while rejecting overlapping
  opposing slabs. MPI validates global thicknesses before partitioning and
  coordinates checks that a boundary slab fits its owning partition.
  Internal ranks with no native PML are not required to contain one.
  (`PR #845 <https://github.com/gprMax/gprMax/pull/845>`_,
  `PR #857 <https://github.com/gprMax/gprMax/pull/857>`_,
  `PR #858 <https://github.com/gprMax/gprMax/pull/858>`_)

* Guard source-build setup execution for Windows multiprocessing, and include
  the CUDA complex-number header only for models that need complex dispersive
  coefficients.
  (`PR #842 <https://github.com/gprMax/gprMax/pull/842>`_,
  `PR #844 <https://github.com/gprMax/gprMax/pull/844>`_)

* GeometryImport and STLtoVoxel assignment-template preparation expose
  ``--overwrite`` and report existing files cleanly instead of producing an
  unhandled traceback. Existing templates remain protected unless replacement
  is explicitly requested.
  (`PR #851 <https://github.com/gprMax/gprMax/pull/851>`_,
  `PR #862 <https://github.com/gprMax/gprMax/pull/862>`_)

* DT1 export tolerates non-ASCII metadata in the companion HD text file by
  replacing unsupported characters, rather than failing the export. This
  does not introduce a new Unicode DT1 format. A-scan plotting errors identify
  the actual receiver, and DebyeFit/optimizer option dictionaries no longer
  share mutable defaults across calls.
  (`PR #847 <https://github.com/gprMax/gprMax/pull/847>`_,
  `PR #850 <https://github.com/gprMax/gprMax/pull/850>`_,
  `PR #854 <https://github.com/gprMax/gprMax/pull/854>`_)

* Align retained development-only Python plane-wave initialisation and curl
  coefficients with the corresponding Cython expressions. Normal solver
  execution continues to use the compiled, precomputed path; this does not
  enable a supported alternative Python solver.
  (`PR #860 <https://github.com/gprMax/gprMax/pull/860>`_,
  `PR #864 <https://github.com/gprMax/gprMax/pull/864>`_)

* Repair hosted documentation builds, expand real-hardware Metal NTFF
  qualification, and clean up duplicate kernel metadata, MPI initialisation
  and type annotations without introducing runtime circular imports.
  (`PR #839 <https://github.com/gprMax/gprMax/pull/839>`_,
  `PR #841 <https://github.com/gprMax/gprMax/pull/841>`_,
  `PR #852 <https://github.com/gprMax/gprMax/pull/852>`_,
  `PR #853 <https://github.com/gprMax/gprMax/pull/853>`_,
  `PR #861 <https://github.com/gprMax/gprMax/pull/861>`_)

Review numerical reference results for models affected by the corrections
above. For the larger transition from version 3, use :doc:`migration_v3_v4`.
The `complete change history
<https://github.com/gprMax/gprMax/compare/v.4.0.0...v.4.0.1>`_ records the
changes between the release tags once 4.0.1 is published.

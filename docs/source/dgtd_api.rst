.. _dgtd-api-reference:

*************************
DGTD Python API reference
*************************

.. contents:: Constructors and settings
   :local:
   :depth: 1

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

With standalone Adams–Bashforth stepping, the dipole reference uses
the current applied over each fine integration interval, including
partial intervals at the start and end of a pulse. The transform uses
the interval midpoints. Receiver fields still use the output clock.
Resolve the signal on both clocks and check the result after reducing
the output interval. If no current is applied during the run, extend
the time window or check the source gate before normalizing.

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

   mpiexec -n 2 python examples/dgtd/mpi/dgtd_mpi.py --output sample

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

******************
DGTD API reference
******************

.. _dgtd-subgrid-api:
.. _dgtd-api-reference:

Command placement and defaults
==============================

Use this section to look up a Python command, check which grid owns it and
choose its arguments. For a first model, start with :ref:`dgtd-migration`,
then see :doc:`DGTD` or :doc:`DGTD_subgrid`. The :doc:`input_api` describes
commands shared with FDTD.

.. contents:: Commands by task
   :local:
   :depth: 1

Read the command tables
-----------------------

In a **standalone** model, use the **3D DG** or **2D DG** column. Add
one ``DGTDDomain`` to the scene. Put the time window and other run
settings on the scene. Add imported geometry directly to the domain.
The scene and its standalone domain share one set of declarations.
For example, ``scene.add(g.PMLThickness(0))`` and
``domain.add(g.PMLThickness(0))`` set the same boundary thickness.
Choose one location for that setting.

In a **coupled** model, read two columns. **Yee host** covers commands
on the main scene, including ``Domain`` and each ``SubGridDGTD``. Use
**3D subgrid** or **2D subgrid** for objects inside that subgrid.
Call ``subgrid.add(...)`` to place a source or receiver on the fitted mesh.
Coordinates alone do not change which grid owns the object.

* **Yes** means the command applies to this grid. **Check** means that
  options, geometry, device support or source placement can restrict it.
* **Option** means to pass the object as an argument to another command.
  **Ignored** means that the setting has no effect on this grid. Use
  ``strict=True`` to turn ignored settings into errors.
* **No** means the solver rejects that placement. A dash means that
  the column does not apply, for example to a whole-model operation.

Select a command name for its arguments. The tables below each group
explain details specific to DGTD. The :download:`complete command map
<_includes/solver_api.csv>` also lists restrictions, accepted keywords
and signatures for all three configurations, including standalone FDTD.
Use global coordinates in metres and times in seconds unless a command
specifies other units.

What happens if I omit the mesh and solver?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For generated geometry, gprMax selects the ``normal`` mesh preset and
infers a design frequency from the model. If a measured waveform has
no known band, supply ``DGTDMesh(max_frequency=...)`` in Hz. See
:ref:`solver-units` for the role of a reference spacing. A supplied
``.msh`` file keeps its mesh.

.. list-table:: Defaults for a generated mesh in a single process
   :header-rows: 1
   :widths: 30 20 30 20

   * - Region
     - Field order
     - Time integrator
     - Courant factor
   * - ``DGTDDomain``
     - P2
     - ``lts-ab3``
     - 0.25
   * - ``SubGridDGTD``
     - P2
     - ``lts-verlet``
     - 0.75

Both use up to four levels of local time stepping and quadratic geometry at P2.
The :ref:`migration examples <solver-migration>` show where to override
these defaults. For :ref:`distributed standalone DGTD <dgtd-mpi>`,
select ``time_integrator="rk4"`` and native precision. In 3D, use
straight tetrahedra (``geometry_order=1``).

Preview a configuration
^^^^^^^^^^^^^^^^^^^^^^^

This complete example checks the mesh and field settings for an
80 mm closed cavity. The source and receiver are 40 mm apart. The
mesh targets a band up to 6 GHz. The pulse has a characteristic
frequency of 2 GHz.

.. code-block:: python

   import gprMax as g

   scene = g.Scene()
   scene.add(g.TimeWindow(time=2e-9))
   scene.add(g.PMLThickness(0))
   scene.add(g.Waveform(wave_type="ricker", amp=1, freq=2e9, id="pulse"))

   region = g.DGTDDomain((0.08, 0.08, 0.08))
   region.add(g.DGTDMesh(max_frequency=6e9))
   region.add(g.DGTDSolver(field_order=3))
   region.add(g.HertzianDipole((0.02, 0.04, 0.04), "z", "pulse"))
   region.add(g.Rx((0.06, 0.04, 0.04), outputs=["Ez"]))
   scene.add(region)

   report = scene.validate(strict=True)
   print(report.settings["DGTDMesh"])
   print(report.settings["DGTDSolver"])

Look for ``geometry_order=3`` and ``field_order=3``. The automatic
geometry order follows the field order up to cubic. This check creates
no mesh or output files. To inspect the actual elements, run
``g.run(scenes=[scene], outputfile="cavity", geometry_only=True)``.
For a coupled preview, see the :ref:`subgrid example <solver-commands>`.

Domain, time window and run settings
------------------------------------

Create one ``Scene`` and pass it to ``run(scenes=[scene], ...)``.
The host supplies the clock in a coupled model. For a 2D calculation
set one upper coordinate to ``float("inf")`` and specify
``DomainMode("TM")`` or ``DomainMode("TE")``. A finite one-cell thickness
can select 2D on a Yee grid and still define a 3D DGTD domain.

.. csv-table::
   :class: api-parameters
   :header: Python name, 3D DG, 2D DG, Yee host, 3D subgrid, 2D subgrid
   :widths: 35 13 13 13 13 13

   :py:obj:`.Scene`, Yes, Yes, Yes, —, —
   :py:obj:`.run`, Yes, Yes, Yes, —, —
   :ref:`DGTDDomain <dgtd-args-domain>`, Yes, Yes, No, No, No
   :py:obj:`.Domain`, No, No, Yes, No, No
   :ref:`SubGridDGTD <dgtd-args-subgrid>`, No, No, Yes, No, No
   :py:obj:`.DomainMode`, Yes, Yes, Yes, No, No
   :py:obj:`.Discretisation`, Check, Check, Yes, No, No
   :py:obj:`.TimeWindow`, Yes, Yes, Yes, No, No
   :py:obj:`.TimeStepStabilityFactor`, Check, Check, Yes, No, No
   :py:obj:`.Convergence`, Check, Check, No, No, No
   :py:obj:`.Title`, Yes, Yes, Yes, No, No
   :py:obj:`.OutputDir`, Yes, Yes, Yes, No, No
   :py:obj:`.OMPThreads`, Yes, Yes, Yes, No, No
   :py:obj:`.DispersiveAveraging`, Ignored, Ignored, Yes, No, No
   :py:obj:`.MagneticAveraging`, Ignored, Ignored, Yes, No, No
   :py:obj:`.SubGridHSG`, No, No, Check, No, No

In a standalone domain, ``Discretisation`` supplies a reference spacing
for dipoles, PML counts, wave vectors and current loops. It also limits
automatic element sizes. An explicit ``DGTDMesh`` or a fixed ``.msh``
file takes over mesh sizing. See :ref:`solver-units` before changing or
removing the spacing. ``SubGridHSG`` refines a Yee grid. A DGTD subgrid
alone needs no ``subgrid=True`` flag.

.. _dgtd-args-domain:

DGTDDomain
^^^^^^^^^^

Add one ``g.DGTDDomain(...)`` to the scene to use DGTD throughout the simulation.

.. list-table::
   :class: api-parameters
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

.. _dgtd-args-subgrid:

SubGridDGTD
^^^^^^^^^^^

Add each ``g.SubGridDGTD(...)`` to the main Yee scene. The host
supplies the grid spacing, clock and exterior absorber. See
:ref:`dgtd-multiple-subgrids` for placement and output paths.

.. list-table::
   :class: api-parameters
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
     - Unique region name without path separators. Additional unnamed subgrids use ``"dgtd2"``, ``"dgtd3"`` and so on.
   * - ``mesh``, ``solver``
     - Both ``None``
     - Keyword only. Supply a ``DGTDMesh`` and a ``DGTDSolver`` here or add them to this subgrid with ``subgrid.add(...)``.
   * - ``interface_matching``
     - ``"auto"``
     - Keyword only. In vacuum ``"auto"`` tries ``"broadband"``, ``"compact"`` and ``"none"`` in that order. Use ``"auto-scan"`` for a :ref:`common profile across shots <dgtd-scan>`. Select ``"broadband-phase"`` explicitly for transmission phase correction. See :ref:`interface matching <dgtd-interface-matching>`.

In 2D the subgrid must span the invariant axis from zero to
``float("inf")``. See :ref:`dgtd-2d-coupling` for planar placement
and :ref:`dgtd-2d-interface-matching` for the profiles.

In 3D the DGTD subgrid advances the boundary electric edges and their
adjacent Yee magnetic samples on the finest DG clock. All matching profiles
support both uniform Verlet and LTS-Verlet. The tetrahedra support isotropic
or Cartesian diagonal materials, electric and magnetic conductivity, and
Debye, Lorentz or Drude electric dispersion. Use a homogeneous isotropic
exterior or :ref:`parallel grid-aligned layers <dgtd-layers>`.
For a dispersive background the material
properties and electric poles must agree across all six faces. Use
:ref:`automatic matching <dgtd-interface-matching>` or select ``"none"``.
Both keep geometric Whitney coupling for dispersive backgrounds. Add
sources and monitors to the grid that owns them. The host supplies
the exterior PML.
See :ref:`dgtd-subgrid-integrator` for the time stepper used with DG
ports, sources and impedance walls.

The host Courant factor and the subgrid's ``DGTDSolver(courant=...)``
control separate time steps. A reduced host step, for example
``scene.add(g.TimeStepStabilityFactor(f=0.5))``, makes automatic matching
select ``"none"``. See :ref:`dgtd-interface-matching` for the required
host spacing, step and clearance.

Convergence
^^^^^^^^^^^

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 23 19 58

   * - Argument
     - Default
     - Expected input
   * - ``dft_tolerance``
     - ``None`` (off)
     - Set a fraction such as ``0.01`` for a 1% limit. The solver checks the maximum fractional change of a complex spectral amplitude between checkpoints. In 3D, NTFF uses the area-weighted norm of each surface-current distribution. KSIR checks each field component and its normal derivative separately.
   * - ``energy_db``
     - ``-30`` dB
     - Maximum field energy level in dB relative to its sampled peak. Supply a finite negative value. More negative values require greater decay. The integral includes physical and auxiliary guide elements and uses the instantaneous permittivity and permeability. The solver reports joules in 3D and joules per metre in 2D. Material, wall and circuit auxiliary-state energies are separate from this diagnostic.
   * - ``interval``, ``consecutive``
     - One period / ``3``
     - Positive interval in seconds between checks and number of successive passing intervals.
   * - ``min_time``
     - ``0.0``
     - Earliest time in seconds at which a qualifying interval may start. Set this to cover the propagation delay or ring-down of interest.
   * - ``frequencies``
     - Inferred
     - Frequencies in Hz for receiver and terminal traces. The solver uses eigenmode or transform bins when available, then active analytical source frequencies. For sampled or impulse sources without a frequency monitor, supply a list or use ``interval`` for energy alone. With the DFT test enabled, an explicit list requires a receiver or recorded terminal.

Mesh, field order and CAD imports
---------------------------------

Give each region its own mesh and solver. For a standalone domain
you may also put these settings on the scene. For a coupled model,
place them on the subgrid. The Yee host ignores DGTD mesh and solver
commands added directly to the scene.

Use ``region.add(...)`` for Gmsh imports and CAD assemblies. See
:doc:`CAD_solvers` for a shared scene example. Generated meshes support
refinement. A ``.msh`` file fixes the elements. The host can read and
write voxel data and produce a ``GeometryView``. The corresponding
DGTD preview uses ``run(geometry_only=True)`` and writes a fitted mesh.

.. csv-table::
   :class: api-parameters
   :header: Python name, 3D DG, 2D DG, Yee host, 3D subgrid, 2D subgrid
   :widths: 35 13 13 13 13 13

   :py:obj:`.GeometryObjectsRead`, No, No, Yes, No, No
   :py:obj:`.GeometryView`, No, No, Yes, No, No
   :py:obj:`.GeometryObjectsWrite`, No, No, Yes, No, No
   :ref:`DGTDMesh <dgtd-args-mesh>`, Yes, Yes, Ignored, Yes, Yes
   :ref:`DGTDSolver <dgtd-args-solver>`, Check, Check, Ignored, Check, Check
   :ref:`DGTDMeshRefinement <dgtd-args-refinement>`, Check, Check, Ignored, Option, Option
   :ref:`DGTDHPRefinement <dgtd-args-hp>`, Option, Option, Option, Option, Option
   :ref:`GmshGeometry <dgtd-args-gmsh>`, Check, Check, No, Check, Check
   :ref:`CADGeometry <dgtd-args-cad>`, Yes, No, Check, Yes, No

.. _dgtd-args-mesh:

DGTDMesh
^^^^^^^^

Use this command for native solids, STEP assemblies or a ``.geo`` file. A ``.msh`` file already supplies the discretisation. Preset sizes stay fixed when you change the field order. For an imported ``.geo`` model with its own Gmsh sizing fields, ``DGTDMesh(preset=None)`` uses the sizes in the CAD file.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 31 21 48

   * - Argument
     - Default
     - Expected input
   * - ``preset``
     - ``"normal"``
     - In increasing resolution: ``extremely_coarse``, ``extra_coarse``, ``coarser``, ``coarse``, ``normal``, ``fine``, ``finer``, ``extra_fine``, ``extremely_fine``. ``very_coarse`` and ``very_fine`` are aliases for the corresponding ``extra_`` presets.
   * - ``max_frequency``
     - Inferred
     - Highest frequency to resolve, in Hz. By default gprMax takes the maximum of eigenmode-band limits, NTFF, KSIR, SAR, radiometry and positive DGTDVolumeDFT frequencies, explicit ``Convergence`` frequencies and four times the frequency of nonzero analytical waveforms. This includes drives that reference a waveform declared in another subgrid. Impulses and user waveforms supply no band. Set this explicitly if no band is available.
   * - ``elements_per_wavelength``
     - Preset
     - Positive target number of bulk edges per material phase wavelength.
   * - ``elements_per_attenuation_length``
     - ``None``
     - Optional positive target number of bulk edges per 1/e decay length of field amplitude. The smaller of the phase and attenuation targets controls bulk spacing.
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
   * - ``terrain_intervals``
     - ``8``
     - Number of roughness intervals in each active direction. Use an integer of at least 2. The moisture field uses twice this count.
   * - ``feed_refinement``
     - ``True``
     - Grade native 3D line meshes. Eligible standalone LTS-AB3 runs can also try one local mesh reduction near line supports and volume feeds. See :ref:`dgtd-feed-resolution`.
   * - ``match_yee``
     - ``False``
     - Boolean for a DGTD subgrid. Split each Cartesian face tile into two triangles on the coupling surface.
   * - ``geometry_order``
     - ``"auto"``
     - Use 1, 2 or 3 for linear, quadratic or cubic geometry. The default follows ``field_order`` up to 3 on generated meshes and preserves the order of an imported ``.msh`` file.

.. _dgtd-args-solver:

DGTDSolver
^^^^^^^^^^

Add this command when changing the polynomial representation, time update or backend.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 32 20 48

   * - Argument
     - Default
     - Expected input
   * - ``field_order``
     - ``2``
     - Nominal field degree, an integer from 1 to 6 in standalone domains or 1 to 4 in Yee subgrids on CPU, CUDA and Metal. P2 uses a quadratic field in each triangle or tetrahedron.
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
     - Use the backend selected by ``g.run``. Explicit choices ``"cython"`` (alias ``"cpu"``), ``"cuda"`` and ``"metal"`` must agree with the run device. Metal defaults to single precision for :ref:`standalone domains <dgtd-domain-metal>` and :ref:`DGTD subgrids <dgtd-subgrid-metal>`.
   * - ``precision``
     - ``"native"``
     - Choose ``"mixed"`` for FP32 standalone fields with FP64 arithmetic on CPU, CUDA or hybrid Metal/OpenMP. See :ref:`dgtd-mixed-precision`.
   * - ``convergence``
     - ``None``
     - Optional ``Convergence`` policy for a standalone domain. A coupled DGTD subgrid follows its Yee host through the host time window.
   * - ``mesh_refinement``
     - ``False``
     - ``True`` runs one automatic pilot. Pass a ``DGTDMeshRefinement`` object to change the controls.
   * - ``rcs_incident_floor_db``
     - ``-40``
     - Finite, nonpositive incident power threshold in dB relative to the full-band peak. Sets the default for DGTD RCS and 2D scattering width.
   * - ``receiver_trace``
     - ``"lowest"``
     - Use the lowest-numbered element at a shared trace. Choose ``"average"`` for equal weighting on homogeneous interior traces in 2D and 3D. See :ref:`dgtd-receivers`.

.. _dgtd-args-refinement:

DGTDMeshRefinement
^^^^^^^^^^^^^^^^^^

For the defaults below, use ``DGTDSolver(mesh_refinement=True)``.
To customise the pilot, replace ``True`` with a ``DGTDMeshRefinement``
object. A standalone scene also accepts the object directly, as in
:ref:`dgtd-monopole-refinement`. For subgrids, use the solver argument
on each region. Multiple subgrids share one pilot run per pass.
See :ref:`dgtd-mesh-refinement`.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 25 24 51

   * - Argument
     - Default
     - Expected input
   * - ``pilot_preset``
     - ``"extremely_coarse"``
     - A named ``DGTDMesh`` preset gives the pilot its own sizes. Use ``"production"`` to keep the model's preset and size overrides. Both choices keep the production frequency and Yee matching setting.
   * - ``max_passes``
     - ``1``
     - Positive integer. Each pass runs a fresh pilot and proposes a new mesh. Extra passes include earlier local sizes. The first rejected pass ends refinement.
   * - ``pilot_duration``
     - ``None``
     - Positive seconds. Automatic sizing includes drive gates and sampled waveform tables, the frequency or modal bandwidth, and a material transit estimate. The pilot stops within its available record.
   * - ``indicator``
     - ``"auto"``
     - In 2D the default uses peak field gradients. Any indicator places marks on adjoining wall edges when present. In 3D the default uses magnetic divergence for standalone domains and field gradients for subgrids, with projection onto nearby open PEC edges or a closed PEC surface where available. Explicit ``"divergence"`` or ``"gradient"`` keeps 3D marks at cell centres.
   * - ``fraction``
     - ``0.01``
     - Fraction of eligible pilot cells to select, in (0, 1]. A uniform derivative score produces no marks.
   * - ``target_size``
     - ``None``
     - Positive local size in metres. In 2D the first automatic target is :math:`0.7\sqrt{2A}` for the nearest original triangle of area :math:`A`. In 3D it is 40% of the wall target in a standalone domain and 60% in a subgrid. Subsequent automatic targets shrink by 20% per pass. The ``min_size`` floor still applies.
   * - ``max_work_ratio``
     - ``2.0``
     - Factor of at least one. Limits the candidate's element count, inverse fine step and estimated DG element updates per simulated second relative to the original mesh. Each limit applies separately. The estimate accounts for local strides. Meshing, pilot cost and actual elapsed time are outside this estimate.
   * - ``hp_refinement``
     - ``False``
     - ``True`` or a :ref:`DGTDHPRefinement <dgtd-args-hp>` policy enables a joint remesh and order trial at the accepted synchronization interval.

.. _dgtd-args-hp:

DGTDHPRefinement
^^^^^^^^^^^^^^^^

Set ``DGTDMeshRefinement(hp_refinement=True)`` for the default P4
ceiling or pass a ``DGTDHPRefinement`` instance in place of ``True``.
Passing that instance directly to ``Scene.add`` raises ``TypeError``.
The bounds must include the solver's nominal ``field_order``. A trial
needs a higher ceiling to promote cells. Standalone domains support up
to P6 and subgrids up to P4. See :ref:`all arguments and defaults
<dgtd-hp-settings>` and :ref:`how to read the result <dgtd-hp-report>`.

.. _dgtd-args-gmsh:

GmshGeometry
^^^^^^^^^^^^

Import the complete field volume from CAD or a saved mesh. Use ``global_point = origin + length_scale * cad_point`` for each node. The MSH preview retains the file’s local coordinates and CAD units. Reimport it with the same scale and origin to reproduce its placement. VTKHDF previews and HDF5 results use global metres.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``path``
     - Required
     - Path to a ``.geo`` model with physical groups or a ``.msh`` file containing labelled tetrahedra and triangles in 3D or triangles and lines in 2D. Use uniform linear, quadratic or cubic order.
   * - ``materials``
     - ``{}``
     - Map a physical volume name in 3D or a surface name in 2D to one material ID or a sequence of three IDs along x, y and z. An unmapped name is its own material ID.
   * - ``boundaries``
     - ``{}``
     - Mapping from physical surface names in 3D or curve names in 2D to wall or interface IDs, such as ``pec``, ``pmc``, ``yee``, ``interface`` or a declared surface-impedance ID.
   * - ``length_scale``
     - ``1.0``
     - Positive metres per CAD unit. Use ``1e-3`` for a drawing in millimetres.
   * - ``origin``
     - ``(0, 0, 0)``
     - Three finite global coordinates in metres. They locate the file’s local zero, which may lie anywhere relative to the mesh.

.. _dgtd-args-cad:

CADGeometry
^^^^^^^^^^^

Create a body with :doc:`CAD_modelling` and pass it to ``region.add(body)``
in a bounded 3D domain or subgrid. A volume needs one ``material_id`` or
three Cartesian ``material_ids``. A sheet needs a PEC, PMC or opaque
impedance boundary. See :doc:`CAD_API_reference` for the constructors.

.. _dgtd-args-step:

Assemblies and sections
^^^^^^^^^^^^^^^^^^^^^^^

Use ``region.add(assembly, section=None, cache_dir=None)`` for a
``cad.Assembly`` built in Python or read by ``cad.read_step``.
The assembly already contains the placement and material assignments.
Set ``section`` to a global coordinate in metres on the invariant axis
for 2D DGTD. In 3D, omit ``section``. An optional ``cache_dir`` stores
reusable meshes. See :ref:`dgtd-step` for a worked example.

Absorbing and symmetry boundaries
---------------------------------

Set the exterior absorber on the standalone domain's scene or on
the Yee host. A DGTD subgrid exchanges fields with the host at its boundary.
It can define a named PML profile for a matched port. DGTD uses
Cartesian UPML with one term per profile, zero alpha and unit kappa.
A standalone 3D domain can have one PEC or PMC symmetry face per axis.
The PML thickness on a symmetry face is zero.

.. csv-table::
   :class: api-parameters
   :header: Python name, 3D DG, 2D DG, Yee host, 3D subgrid, 2D subgrid
   :widths: 35 13 13 13 13 13

   :py:obj:`.PMLThickness`, Yes, Yes, Yes, No, No
   :py:obj:`.PMLFormulation`, Check, Check, Check, Check, Check
   :py:obj:`.PMLCFS`, Check, Check, Check, Check, Check
   :py:obj:`.PMLProps`, Check, Check, Check, No, No
   :py:obj:`.PMLSlab`, Check, Check, Check, No, No
   :py:obj:`.SymmetryBoundary`, Check, No, Check, No, No

PMLThickness
^^^^^^^^^^^^

For a standalone DGTD domain this declares Cartesian UPML inside the
meshed box. In 2D the PML covers only the active directions.
For a DGTD subgrid, declare the exterior PML on the Yee host and leave
at least one clear Yee cell between the PML and the subgrid.

.. list-table::
   :class: api-parameters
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
     - Nonnegative integer or six integers in the same order. With ``Discretisation`` each count uses the spacing along the face normal. Without that reference, each count uses the median DG mesh edge length.

PMLProps
^^^^^^^^

Existing scripts can specify the standalone absorber with this count-based command. Use ``PMLThickness(thickness_m=...)`` to keep physical thickness fixed during mesh refinement.

.. list-table::
   :class: api-parameters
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

Materials and impedance surfaces
--------------------------------

Assign the material before adding a shape that uses its ID. In a
coupled model keep the background consistent across the interface.
See :ref:`dgtd-subgrid-media` for dispersive materials and layers.
The mixing models below provide the material bins for ``FractalBox``.

.. csv-table::
   :class: api-parameters
   :header: Python name, 3D DG, 2D DG, Yee host, 3D subgrid, 2D subgrid
   :widths: 35 13 13 13 13 13

   :py:obj:`.Material`, Yes, Yes, Yes, Yes, Yes
   :py:obj:`.MaterialFromDatabase`, Yes, Yes, Yes, Yes, Yes
   :py:obj:`.MaterialDensity`, Yes, Yes, Yes, Yes, Yes
   :py:obj:`.AddDebyeDispersion`, Yes, Yes, Yes, Yes, Yes
   :py:obj:`.AddLorentzDispersion`, Yes, Yes, Yes, Yes, Yes
   :py:obj:`.AddDrudeDispersion`, Yes, Yes, Yes, Yes, Yes
   :py:obj:`.SurfaceImpedance`, Check, Check, Check, Check, Check
   :py:obj:`.MaterialList`, Yes, Yes, Yes, Yes, Yes
   :py:obj:`.MaterialRange`, Yes, Yes, Yes, Yes, Yes
   :py:obj:`.MaterialCrim`, Yes, Yes, Yes, Yes, Yes
   :py:obj:`.SoilPeplinski`, Yes, Yes, Yes, Yes, Yes

.. _dgtd-args-material:

Material
^^^^^^^^

A material ID defines one scalar constitutive law. Assign one ID to an isotropic region or choose an ID for each Cartesian axis of a diagonal medium.

.. list-table::
   :class: api-parameters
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
     - Finite relative permittivity and permeability, each at least one.
   * - ``se``, ``sm``
     - Required
     - Finite nonnegative electric conductivity (S/m) and magnetic conductivity (Ω/m).

Electric dispersion
^^^^^^^^^^^^^^^^^^^

Add poles to a previously declared material ID. In every command, ``material_ids`` lists the material names to update, ``poles`` gives the number of poles and each parameter list contains one value per pole. These inputs are shared with FDTD.

.. list-table::
   :class: api-parameters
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
^^^^^^^^^^^^^^^^^^^^

Use a database entry whose resolved bulk properties satisfy the DG material law above.

.. list-table::
   :class: api-parameters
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
^^^^^^^^^^^^^^^^

Assign the law to an opaque conductor or sheet by its ID. Imported meshes apply the same law through the physical surface mapping. See :doc:`impedance_surfaces` for the fitting options.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 30 21 49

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

Shapes and terrain
------------------

For a disk in 2D use a cylinder along the invariant axis. A sphere
represents a 3D object. In 3D the DGTD mesh resolves the physical radius
of a ``ThinWire``. A single Yee edge has no equivalent surface on the
unstructured mesh.

For roughness, water or grass, modify one complete face of a
``FractalBox``. See :ref:`dgtd-terrain` for the seed, surface heights
and mesh resolution.

.. csv-table::
   :class: api-parameters
   :header: Python name, 3D DG, 2D DG, Yee host, 3D subgrid, 2D subgrid
   :widths: 35 13 13 13 13 13

   :py:obj:`.Box`, Yes, Yes, Yes, Yes, Yes
   :py:obj:`.Cylinder`, Yes, Check, Yes, Yes, Check
   :py:obj:`.CylindricalSector`, Yes, Check, Yes, Yes, Check
   :py:obj:`.Ellipsoid`, Yes, Check, Yes, Yes, Check
   :py:obj:`.Sphere`, Yes, No, Yes, Yes, No
   :py:obj:`.Cone`, Yes, No, Yes, Yes, No
   :py:obj:`.Helix`, Yes, No, Yes, Yes, No
   :py:obj:`.ThinWire`, Check, No, Check, Check, No
   :py:obj:`.Plate`, Check, Check, Check, Check, Check
   :py:obj:`.Triangle`, Yes, Check, Yes, Yes, Check
   :py:obj:`.Edge`, No, No, Yes, No, No
   :py:obj:`.MagneticEdge`, No, No, Yes, No, No
   :py:obj:`.FractalBox`, Check, Check, Yes, Check, Check
   :py:obj:`.AddSurfaceRoughness`, Check, Check, Yes, Check, Check
   :py:obj:`.AddSurfaceWater`, Check, Check, Yes, Check, Check
   :py:obj:`.AddGrass`, Check, Check, Yes, Check, Check

Native geometry objects
^^^^^^^^^^^^^^^^^^^^^^^

These constructors use the same physical dimensions as their FDTD counterparts. DGTD builds their boundaries in Gmsh. For bulk solids, supply ``material_id`` or pass three scalar material IDs in x, y and z order with ``material_ids``. Opaque sheets take one wall ID. All coordinates and radii below are in metres. For overlapping solids, later additions take precedence.

.. list-table::
   :class: api-parameters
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
     - ``p1``, ``p2``, ``material_id`` or ``tag``
     - Opposite corners of an axis-aligned sheet. Use a material ID for a wall or a tag for a 3D terminal gap.
   * - ``Triangle``
     - ``p1``, ``p2``, ``p3``, ``thickness``, ``material_id``
     - Three corners and extrusion thickness. Zero thickness gives a sheet.

.. _dgtd-args-sheet:

Using a Plate as a terminal gap
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In a 3D ``DGTDDomain`` or ``SubGridDGTD``, give the plate a unique ``tag``
and pass that name as ``gap`` to ``VoltageSource``, ``TransmissionLine`` or
``NetworkTerminal``. Omit the plate material. The sheet inherits the
surrounding medium, which must be lossless, isotropic and the same on
both sides. Native CAD fits the rectangle once. An imported mesh must
already contain matching triangles with a tetrahedron on each side.

.. code-block:: python

   region.add(g.Plate(p1=(0.005, 0.006, 0.004), p2=(0.007, 0.006, 0.008), tag="feed"))
   region.add(g.TransmissionLine(gap="feed", polarisation="z", resistance=50, waveform_id="pulse"))

The in-plane polarisation selects the 4 mm current path. The other
dimension gives a 2 mm width. Reversing the corners leaves the sheet
unchanged. Use the drive amplitude to reverse the current.
On standalone DGTD, a sheet voltage drive with ``start`` and ``stop``
requires positive series resistance. See :ref:`dgtd-terminal-geometry`.

.. _dgtd-args-sources:

Waveforms and impressed sources
-------------------------------

Choose a waveform and reference it by ID. For a measured pulse,
supply sample times in seconds. See :ref:`dgtd-point-dipoles` for
electric and magnetic dipole units. A dipole inside a subgrid uses the
native DGTD moment even when the host has a reference spacing.

.. csv-table::
   :class: api-parameters
   :header: Python name, 3D DG, 2D DG, Yee host, 3D subgrid, 2D subgrid
   :widths: 35 13 13 13 13 13

   :py:obj:`.Waveform`, Yes, Yes, Yes, Yes, Yes
   :py:obj:`.ExcitationFile`, Yes, Yes, Yes, Yes, Yes
   :py:obj:`.HertzianDipole`, Yes, Yes, Yes, Yes, Yes
   :py:obj:`.MagneticDipole`, Yes, Yes, Yes, Yes, Yes

.. _dgtd-args-eigenmode:

Eigenmode excitation
--------------------

Keep the band, ports and excitations on the grid containing the
aperture. Use ``EigenmodePort(matched=True, ...)`` or pass a settings
dictionary for a matched guide. The legacy ``VirtualWaveguide``
declaration belongs to Yee models. Put ``EigenmodeTrackingConfig``
in the port's ``tracking_config`` argument. Check the preview for
ignored tracking options. See :ref:`dgtd-eigenmode-port` for a feed
and :ref:`dgtd-open-verification` for an open aperture.

.. csv-table::
   :class: api-parameters
   :header: Python name, 3D DG, 2D DG, Yee host, 3D subgrid, 2D subgrid
   :widths: 35 13 13 13 13 13

   :py:obj:`.EigenmodeBand`, Yes, Yes, Yes, Yes, Yes
   :py:obj:`.EigenmodePort`, Check, Check, Check, Check, Check
   :py:obj:`.VirtualWaveguide`, No, No, Check, No, No
   :py:obj:`.EigenmodeExcitation`, Yes, Yes, Yes, Yes, Yes
   :py:obj:`.EigenmodeFieldOutput`, Check, Check, Check, Check, Check
   :ref:`EigenmodeTrackingConfig <eigenmode-tracking-controls>`, Option, Option, Option, Option, Option

EigenmodePort
^^^^^^^^^^^^^

Place the port on a conformal cut and point it into the device. With
``matched=True`` the cut can coincide with a material change. DGTD builds
the terminated guide from the device side. Use ``matched=False`` for an
internal measurement plane in a continuing physical feed.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 28 21 51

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
     - Choose ``"cuda"`` or ``"metal"`` for :ref:`GPU aperture solves <dgtd-cuda-modes>` on 2D line and 3D vector ports. This setting is independent of the time stepper.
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
     - One frequency in Hz fixes the launch profile. For multiple anchors, the combined anchors and measurement bins must cover the significant drive spectrum. The solver retains every measurement bin in either case.
   * - ``tracking_config``
     - ``None``
     - A mapping or ``EigenmodeTrackingConfig``. Both 2D and 3D use ``residual_tolerance``, ``extra_candidates``, ``tracking_overlap``, ``assignment_margin``, ``unmatched_cost``, ``midpoint_refinement``, ``midpoint_tolerance``, ``max_depth``, ``min_relative_step`` and ``max_solves``. For vector ports, ``cluster_gap`` limits the normalised spread of squared effective indices. ``subspace_margin`` controls the separation required to match a group by field overlap. For :ref:`full verification <dgtd-open-verification>`, set ``verification_overlap``, ``beta_drift_tolerance`` and ``edge_fraction_max``.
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
     - ``None``
     - Set ``True`` to plot the transverse electric and magnetic fields of each mode at the central solved frequency. The default enables plots only for geometry-only Yee runs. DGTD subgrids include the region ID in filenames such as ``run_feed_Port1_Mode1.png``.

EigenmodeFieldOutput
^^^^^^^^^^^^^^^^^^^^

Export the positive-normal Cartesian field basis of each selected numerical port on its triangular or line mesh.

.. list-table::
   :class: api-parameters
   :header-rows: 1

   * - Argument
     - Default
     - Expected input
   * - ``filename``
     - ``"port_modes"``
     - Basename for ``<filename>.modes.h5`` in the output directory. Use a unique basename across the Yee host and all DGTD subgrids in a scene.
   * - ``ports``
     - All prepared ports
     - Sequence of distinct positive port numbers.

Matched guide options
^^^^^^^^^^^^^^^^^^^^^

Set ``matched=True`` on ``EigenmodePort`` or pass a dictionary of the
settings below. Omitted keys use their defaults. The port number and
direction belong to the enclosing port. DGTD rejects the separate
``VirtualWaveguide`` declaration used by legacy FDTD scenes.

In 3D the matched guide continues the meshed cross section behind the
aperture. The ``modes`` argument selects the modal coefficients to compute.
An excitation selects which of those modes to launch. The time-domain
fields in the guide can still contain other modes. Propagating fields
travel towards the remote PML and evanescent fields decay along the guide.
Check the physical length of the extension after a mesh change because
the layer spacing follows the aperture mesh.

When comparing with a frequency-domain port, keep the reference plane
fixed and check how many modes its boundary condition retains. The
:ref:`SIW slot antenna <dgtd-siw-slot>` illustrates why this matters
when a discontinuity is close to the port.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 34 17 49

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
^^^^^^^^^^^^^

Declare one band for the native eigenmode ports on a region.

.. list-table::
   :class: api-parameters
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
^^^^^^^^^^^^^^^^^^^

Each port can have several simultaneous modal drives. All driven channels share a common base waveform. See :ref:`dgtd-coherent-drives`.

.. list-table::
   :class: api-parameters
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

.. _dgtd-args-lumped:

Lumped excitation
-----------------

Define the :ref:`gap <dgtd-terminal-geometry>` once and select the
circuit. A magnetic frill uses a separate aperture on a PEC wall.
See :ref:`dgtd-terminal-output` for voltage, current and spectra.

.. csv-table::
   :class: api-parameters
   :header: Python name, 3D DG, 2D DG, Yee host, 3D subgrid, 2D subgrid
   :widths: 35 13 13 13 13 13

   :py:obj:`.VoltageSource`, Check, Check, Check, Check, Check
   :py:obj:`.TransmissionLine`, Check, No, Check, Check, No
   :py:obj:`.MagneticFrillSource`, Check, No, Check, No, No
   :py:obj:`.RationalNetwork`, Check, No, Check, Check, No
   :py:obj:`.NetworkTerminal`, Check, No, Check, Check, No
   :py:obj:`.NetworkExcitation`, Check, No, Check, Check, No
   :py:obj:`.NetworkPort`, Check, No, Check, Check, No

VoltageSource
^^^^^^^^^^^^^

Choose a named region, two endpoints or a single point as described in
:ref:`dgtd-terminal-geometry`. The same rules apply to ``TransmissionLine``
and ``NetworkTerminal`` in 3D. Point and endpoint placements use a
:ref:`finite-radius line <dgtd-line-theory>`.
A single point centres a line of length 1/10 of the design free-space
wavelength. Two endpoints set the length explicitly. In 2D, only
``VoltageSource`` is available.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``p1``
     - Unless ``gap`` is set
     - Global metres. With no ``p2``, the centre of a 3D line or a point selecting a 2D triangle.
   * - ``p2``
     - ``None``
     - Keyword-only second endpoint in metres. The segment must follow one axis. Omit in TM.
   * - ``radius``
     - ``"auto"``
     - Keyword-only. Positive line radius in metres or automatic sizing. Omit for a named gap or a 2D source.
   * - ``polarisation``
     - Inferred for a segment
     - Electric field direction (``x``, ``y`` or ``z``). Required for a point or named region.
   * - ``waveform_id``
     - Required
     - ID of a waveform declared for the region.
   * - ``gap``
     - ``None``
     - Name of a physical group or a tagged 3D ``Plate``. DGTD warns if the name overrides either endpoint.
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
     - Warning threshold in polynomial intervals per shortest wavelength. Use ``"nyquist"`` to silence the warning.

TransmissionLine
^^^^^^^^^^^^^^^^

The DG line loads the gap with a matched semi-infinite line and records its incident and total voltage and current.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``p1``
     - Unless ``gap`` is set
     - Global metres. With no ``p2``, the centre of a 3D line.
   * - ``p2``
     - ``None``
     - Keyword-only second endpoint in metres. The segment must follow one axis.
   * - ``radius``
     - ``"auto"``
     - Keyword-only. Positive line radius in metres or automatic sizing. Omit for a named gap.
   * - ``polarisation``
     - Inferred for a segment
     - Electric field direction (``x``, ``y`` or ``z``). Required for a point or named region.
   * - ``waveform_id``
     - Required
     - ID of a waveform declared for the region.
   * - ``gap``
     - ``None``
     - Name of a physical group or a tagged 3D ``Plate``. DGTD warns if the name overrides either endpoint.
   * - ``start``, ``stop``
     - Both ``None``
     - Optional drive interval in seconds. Supply both, with ``0 <= start < stop``.
   * - ``resistance``
     - Required
     - Positive characteristic resistance in ohms.
   * - ``spectrum_limit``
     - ``10.0``
     - Warning threshold in polynomial intervals per shortest wavelength. Use ``"nyquist"`` to silence the warning.

MagneticFrillSource
^^^^^^^^^^^^^^^^^^^

Use a :ref:`magnetic frill <dgtd-frill>` on the fitted PEC wall of a
standalone 3D domain. RK4, AB3 and LTS-AB3 support the annular aperture.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 26 23 51

   * - Argument
     - Default
     - Expected input
   * - ``p1``
     - Required
     - Aperture centre in global metres, at the base of a ``ThinWire`` or PEC ``Cylinder``.
   * - ``polarisation``
     - Required
     - Axis ``x``, ``y`` or ``z``. The conductor must extend in the positive direction.
   * - ``zcoax``
     - Required
     - Positive finite coaxial impedance in ohms. The annulus must fit on the wall.
   * - ``waveform_id``
     - Required
     - Incident voltage waveform identifier.
   * - ``start``, ``stop``
     - ``None``
     - Set both times in seconds to gate the drive. The matched load remains connected.
   * - ``spectrum_limit``
     - ``10``
     - Warning threshold in polynomial intervals per shortest wavelength. Use ``"nyquist"`` to silence the warning.

Rational network loads
^^^^^^^^^^^^^^^^^^^^^^

See :ref:`dgtd-network-feed` for a driven parallel RC circuit.
A named gap uses the volume-averaged electric field or the
:ref:`sheet flux trace <dgtd-sheet-theory>` on a tagged ``Plate``. A line reports
the physical terminal voltage including any series compensation.
The network pole currents advance with the electromagnetic fields.
Standalone AB3 uses the same interval prediction for the circuit and
the fields. A subgrid solves the load and the material response at the
electric midpoint. A hard constraint or a network must have a voltage
independent of the other loads. Keep these gaps separate for the same
polarisation. Finite resistive branches can share a named volume. Line supports
may touch at an end face. Their interiors must be separate.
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
permeability, conductivity and dispersion at each frequency. DGTD keeps
the full FFT and reports coarse sampling in ``mesh_valid``. This diagnostic
does not exclude frequencies from port results or gain calculations.

.. list-table::
   :class: api-parameters
   :header-rows: 1

   * - Command
     - Required arguments
     - Optional arguments and defaults
   * - ``RationalNetwork``
     - ``id``
     - ``conductance=0`` in S, ``capacitance=0`` in F, ``poles=()`` in 1/s, ``residues=()`` in S/s, ``allow_active=False``. Supply explicit conjugate pairs for complex terms.
   * - ``NetworkTerminal``
     - ``network_id``, ``id``, :ref:`placement <dgtd-terminal-geometry>`
     - Use ``gap`` with ``polarisation``, ``p1`` with ``p2``, or ``p1`` with ``polarisation``. For a line, ``radius="auto"`` or a positive radius in metres. A named group overrides both points and defines its own cross section.
   * - ``NetworkExcitation``
     - ``terminal_id``, ``waveform_id``
     - ``start=None``, ``stop=None`` use the full run. Supply times in seconds for a gated drive.
   * - ``NetworkPort``
     - ``terminal_id``
     - ``reference_impedance=50`` Ω, ``spectrum_limit=10`` polynomial intervals per wavelength. Use ``"nyquist"`` to silence the mesh warning.

.. _dgtd-args-plane-wave:

Plane-wave excitation
---------------------

See :doc:`DGTD_plane_wave` for TF/SF placement and :ref:`dgtd-rcs`
for scattering measurements.

.. csv-table::
   :class: api-parameters
   :header: Python name, 3D DG, 2D DG, Yee host, 3D subgrid, 2D subgrid
   :widths: 35 13 13 13 13 13

   :py:obj:`.PlaneWave`, Check, Check, Check, Check, Check
   :py:obj:`.DiscretePlaneWaveAngles`, Check, Check, Check, Check, Check
   :py:obj:`.DiscretePlaneWaveAxial`, Check, Check, Check, Check, Check
   :py:obj:`.DiscretePlaneWaveVector`, Check, Check, Check, Check, Check

PlaneWave
^^^^^^^^^

Specify one direction with ``theta`` and ``phi``, ``m_vec`` or ``axis``.
The :ref:`equivalent FDTD commands <dgtd-scattering>` use the same DGTD
implementation when the source belongs to a DGTD domain or subgrid.

.. list-table::
   :class: api-parameters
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
     - Three signed integers specifying a nonzero wave normal. With scene ``Discretisation``, standalone DGTD and Yee both normalise ``(mx/dx, my/dy, mz/dz)``. A native DG mesh without reference spacing and a DGTD subgrid normalise ``(mx, my, mz)`` directly.
   * - ``axis``
     - Axial source
     - ``"x"``, ``"y"`` or ``"z"`` for propagation in the positive axis direction.
   * - ``psi``
     - Required
     - Polarisation angle in degrees with the Yee convention. For propagation along +x, 0 gives electric polarisation along −y and 90 gives +z.
   * - ``waveform_id``
     - Required
     - ID of the incident electric waveform in V/m.
   * - ``material_id``
     - ``"free_space"``
     - Background on the two sides of each injection face for the angles and vector sources. The axial source reads the background from the mesh.
   * - ``start``, ``stop``
     - Full record
     - Optional start and stop times in seconds at the upstream corner. Supply both together.

DGTD precomputes the incident waveform. It uses continuous angles and
ignores ``max_angle_diff`` with a warning. Omit the Yee line settings
``termination``, ``pml_cells``, ``pml_order`` and ``pml_r0_db``.
DGTD rejects these options because it has no auxiliary Yee line.

For example, ``m_vec=(1, 1, 0)`` and reference spacings of 1, 2 and
3 mm give an azimuth of 26.565 degrees in both solvers. The same vector
on a native DG mesh without reference spacing gives 45 degrees.
Use ``theta`` and ``phi`` to specify incidence independently of the
grid spacing. A DG ``PlaneWaveStudy`` records the resolved polar angle
and azimuth in degrees under ``actual_angles`` for each case.

Receivers, snapshots and absorption
-----------------------------------

Use a point to sample the local polynomial field, a line or array for
a profile, or a snapshot for a Cartesian view. Keep the source and
receiver steps on the scene. See :ref:`dgtd-scan` for a moving survey
and :ref:`dgtd-coupled-scan` to read signals from both grids.

.. csv-table::
   :class: api-parameters
   :header: Python name, 3D DG, 2D DG, Yee host, 3D subgrid, 2D subgrid
   :widths: 35 13 13 13 13 13

   :py:obj:`.SrcSteps`, Yes, Yes, Yes, No, No
   :py:obj:`.RxSteps`, Yes, Yes, Yes, No, No
   :py:obj:`.Rx`, Yes, Yes, Yes, Yes, Yes
   :py:obj:`.RxArray`, Yes, Yes, Yes, Yes, Yes
   :py:obj:`.Snapshot`, Yes, Yes, Yes, Yes, Yes
   :ref:`DGTDVolumeDFT <dgtd-volume-dft>`, Yes, No, No, Yes, No
   :py:obj:`.SAR`, Check, Check, Check, Check, Check
   :py:obj:`.Radiometry`, Check, Check, Check, Check, Check

Field sampling arguments
^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 23 29 48

   * - Object
     - Arguments
     - DGTD interpretation
   * - ``HertzianDipole``, ``MagneticDipole``
     - ``p1``, ``polarisation``, ``waveform_id``, optional ``start`` and ``stop``
     - Position in metres, x, y or z polarisation and gate times in seconds. Supply both times or omit both. For a 3D DGTD source without a reference spacing, specify a :ref:`current moment <dgtd-point-dipoles>` in A m or V m.
   * - ``SrcSteps``, ``RxSteps``
     - ``p1``
     - Displacement in metres per shot for dipoles or receivers, including arrays. Declare the steps on the scene.
   * - ``Rx``
     - ``p1``, optional ``id``, ``outputs`` and ``current_loop``
     - Point in global metres. Select any of Ex, Ey, Ez, Hx, Hy and Hz. The default stores all six. Ix, Iy and Iz each require a physical current loop.
   * - ``RxArray``
     - ``p1``, ``p2``, ``dl``
     - Lower and upper coordinates and spacing along each axis, in metres. Equal endpoints select one point on that axis. In standalone DGTD with ``Discretisation``, zero spacing along a varying axis selects one reference cell.
   * - ``Snapshot``
     - ``p1``, ``p2``, ``dl``, ``filename``, ``iterations`` or ``time``, optional ``outputs`` and ``fileext``
     - Cartesian sampling volume in metres. Select a zero-based iteration or time in seconds. The default file format is ``.vtkhdf``.
   * - ``DGTDVolumeDFT``
     - ``p1``, ``p2``, ``shape``, ``frequencies``, optional ``save_tetrahedra=False``
     - Inclusive Cartesian corners in metres, point counts along x, y and z, and frequencies in Hz. Save all six :ref:`complex field spectra <dgtd-volume-dft>`. Optionally retain both sides of shared faces as element-local data.

Oriented current receivers
""""""""""""""""""""""""""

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
includes displacement current. The solver applies ``receiver_trace`` where
a leg follows a shared element boundary. Keep the entire path within
the mesh and outside PML. On affine elements the solver splits each leg at element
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
spacing or inside a DGTD subgrid.

The output group stores ``CurrentLoopWidths_m`` and each current dataset
stores ``CurrentLoopCenter_m``. Field-only receivers, arrays and snapshots
retain their ordinary point-sampling behaviour.

Electric absorption and radiometry
"""""""""""""""""""""""""""""""""""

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

For ``normalisation="waveform"``, give ``target_amplitude`` in the
:ref:`input units of the dipole <solver-units>`. For example, a 3D
Hertzian dipole with a 5 mm reference spacing along the source axis
and a target of 1 A gives the same SAR as ``normalisation="current_moment"``
with ``target_amplitude=0.005`` A m. A dipole inside a DGTD subgrid
already uses A m in 3D. Check ``TargetAmplitudeUnits`` before comparing
results from different grids.

With standalone Adams–Bashforth stepping or a DGTD subgrid using Verlet,
the native DG dipole reference uses the current applied over each
fine integration interval, including partial intervals at the start
and end of a pulse. The transform uses the interval midpoints. A
magnetic Verlet kick lasts half a fine step, while an impulse lasts
one fine step for either field. Yee sources keep their host sampling.
The field transform and receivers use the output clock.
Resolve the signal on both clocks and check the result after reducing
the output interval. If no current is applied during the run, extend
the time window or check the source gate before normalising.

The HDF5 groups ``sar/local`` and ``radiometry/weight`` are relative to
the file root for standalone runs, to ``/dgtd`` for a single subgrid and
to ``/dgtd/<id>`` for :ref:`several subgrids <dgtd-multiple-subgrids>`.
``element_indices`` and ``cell_indices`` refer to the same zero-based
one-dimensional element list. ``element_center`` is the mapped reference
barycentre. The fields ``absorbed_power_density`` (W/m³), ``sar`` (W/kg)
and ``normalised_absorption_density`` have frequency as the first axis.
The last quantity divides absorption by the target power, target flux or
squared target amplitude. ``tags/target`` stores integrated power and
mass-average SAR or integrated normalised absorption. A 2D run integrates
over triangle area and reports power and mass per metre of invariant
length.

For 3D models, set ``averaging_masses=(0.001, 0.01)`` to request 1 g and
10 g SAR. Standalone DGTD and DGTD subgrids integrate absorbed power and
mass directly over the parts of the selected tetrahedra inside each cube.
The average is the integrated power in watts divided by the enclosed
tissue mass in kilograms. A material interface can cut through the cube.
Each material contributes its own density and electric loss.

For straight-sided elements the integration is exact for the DG field
polynomial up to round-off. For curved elements, gprMax subdivides the
parts crossed by cube faces to approximate the cut. It evaluates the
field and volume Jacobian on the original curved map. Subdivision stops
when the chord error bound falls below 0.05% of the element span or
after four levels. This is a geometric tolerance. Assess the peak SAR
separately by refining the DG mesh.

The search uses centred cubes first, then face-centred cubes at uncovered
positions. A subgrid cube may extend into the host domain. Only tagged
DG elements contribute to its mass and power. If there is insufficient
tissue or no eligible cube, the peak is NaN. See :ref:`sar-cube-output`
for the search positions and output layout. The :ref:`12 ns phantom
example <sar-phantom>` compares peak and centred 1 g and 10 g averages
for standalone DGTD, a DGTD subgrid and FDTD.

.. _dgtd-args-ntff:

Near-field to far-field transform
---------------------------------

The near-field to far-field (NTFF) transform uses a closed surface in 3D.
In 2D it uses a contour and gives a scattering width in metres.
For a host-side antenna measurement, enclose the driven DGTD subgrid
and keep the integration surface clear of its boundary. See :ref:`dgtd-scattering`
for the incident field and :ref:`dgtd-ntff-surface` for the measurement
geometry.

Kirchhoff surface integral (KSIR) measurements require 3D. Place finite
receivers outside the integration surface. For layered media, use an
isotropic stack with lossless observation half-spaces. Time-domain
layered transforms also require lossless, nondispersive layers.

.. csv-table::
   :class: api-parameters
   :header: Python name, 3D DG, 2D DG, Yee host, 3D subgrid, 2D subgrid
   :widths: 35 13 13 13 13 13

   :py:obj:`.NTFFSurface`, Yes, Check, Check, Yes, Check
   :py:obj:`.NTFFFrequencyTransform`, Yes, Check, Check, Yes, Check
   :py:obj:`.NTFFFarField`, Yes, Check, Check, Yes, Check
   :py:obj:`.NTFFFarFieldArray`, Yes, Check, Check, Yes, Check
   :py:obj:`.NTFFAntennaPorts`, Check, No, Check, Check, No
   :py:obj:`.KSIRAntennaPorts`, Check, No, Check, Check, No
   :py:obj:`.NTFFTimeFarField`, Yes, No, Check, Yes, No
   :py:obj:`.NTFFTimeFarFieldArray`, Yes, No, Check, Yes, No
   :py:obj:`.NTFFLayeredBackground`, Check, No, Check, Check, No
   :py:obj:`.NTFFLayeredFrequencyTransform`, Check, No, Check, Check, No
   :py:obj:`.NTFFLayeredTimeTransform`, Check, No, Check, Check, No
   :py:obj:`.NTFFLayeredTimeFarField`, Check, No, Check, Check, No
   :py:obj:`.NTFFLayeredTimeFarFieldArray`, Check, No, Check, Check, No
   :py:obj:`.KSIRFrequencyTransform`, Yes, No, Check, Yes, No
   :py:obj:`.KSIRFrequencyRx`, Yes, No, Check, Yes, No
   :py:obj:`.KSIRFrequencyRxArray`, Yes, No, Check, Yes, No
   :py:obj:`.KSIRFrequencyRxSpherical`, Yes, No, Check, Yes, No
   :py:obj:`.KSIRFarField`, Yes, No, Check, Yes, No
   :py:obj:`.KSIRFarFieldArray`, Yes, No, Check, Yes, No
   :py:obj:`.KSIRTimeRx`, Yes, No, Check, Yes, No
   :py:obj:`.KSIRTimeRxArray`, Yes, No, Check, Yes, No
   :py:obj:`.KSIRTimeRxSpherical`, Yes, No, Check, Yes, No

NTFFSurface
^^^^^^^^^^^

Collect traces on an axis-aligned box cutting through tetrahedra
or a rectangular contour cutting through triangles. See
:ref:`dgtd-ntff-surface` for closed and layered backgrounds.

.. list-table::
   :class: api-parameters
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
^^^^^^^^^^^^^^^^^^^^^^

Accumulate the DG traces at the requested frequencies.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 32 20 48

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
     - Time window for the transform. Port-normalised gain and efficiency require a rectangular window.
   * - ``save_surface_dft``
     - ``True``
     - Store quadrature points, normals, weights and transformed electric and magnetic surface currents.
   * - ``plane_wave_index``
     - ``None``
     - Select an enclosed TF/SF plane wave by its zero-based declaration index. RCS requires a single excitation in the model. See :ref:`dgtd-rcs-validity`.
   * - ``rcs_incident_floor_db``
     - ``None``
     - Optional finite, nonpositive incident power threshold in dB relative to the full-band peak. Overrides the solver threshold for this transform.

NTFFFarField
^^^^^^^^^^^^

Sample the complex far field at paired observation angles.

.. list-table::
   :class: api-parameters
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
^^^^^^^^^^^^^^^^^

Sample a product grid of polar angles and azimuths. This is an array of observation directions.

.. list-table::
   :class: api-parameters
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
^^^^^^^^^^^^^^^^

Use incident and accepted power from the region’s ports to normalise antenna gain and efficiency.

.. list-table::
   :class: api-parameters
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

Studies and post-processing
---------------------------

Pass a study to ``run(study=..., scenes=[scene], ...)``. The columns
here describe which grid the study can vary. A coupled scan normally
varies objects on the Yee host. An ``EigenmodeStudy`` can also vary a
native drive on a subgrid. See :ref:`study-dgtd` for case definitions,
allowed changes and output paths.

.. csv-table::
   :class: api-parameters
   :header: Python name, 3D DG, 2D DG, Yee host, 3D subgrid, 2D subgrid
   :widths: 35 13 13 13 13 13

   :py:obj:`.Study`, Check, Check, Check, —, —
   :py:obj:`.GPRStudy`, Yes, Yes, Check, —, —
   :py:obj:`.PlaneWaveStudy`, Yes, Yes, Check, —, —
   :py:obj:`.PortStudy`, Check, Check, Check, —, —
   :py:obj:`.SourceStudy`, Check, No, Check, —, —
   :py:obj:`.EigenmodeStudy`, Check, Check, Check, Check, Check

The following objects describe cases, read results or process saved
data. They are used outside ``scene.add(...)``.

* Build a case with :py:obj:`.StudyCase` and :py:obj:`.ObjectState`.
  Reload terminal and modal sweeps with :py:obj:`.PortStudyResult` and
  :py:obj:`.EigenmodeStudyResult`.
* Define channel weights with :py:obj:`.ModalWeight`, :py:obj:`.ArrayState`
  and :py:obj:`.ArrayCodebook`. Use :py:obj:`.modal_array_weights` and
  :py:obj:`.combine_embedded_modal_responses` to obtain an
  :py:obj:`.ArrayStateResult`.
* In 3D, select and store embedded patterns with
  :py:obj:`.EmbeddedFarFieldSpec` and :py:obj:`.EmbeddedFarFieldBank`.
  Inspect the synthesised pattern in :py:obj:`.ArrayFarFieldResult`.
* Re-evaluate a saved surface transform with
  :py:obj:`.evaluate_saved_surface_dft`. To generate observation
  coordinates use :py:obj:`.spherical_observation_points`.
* :py:obj:`.ExperimentalMask` and :py:obj:`.SymmetryCompletion` are
  low-level helpers for Yee surface closure. On a DGTD domain,
  specify symmetry with ``SymmetryBoundary``.

Commands shared with FDTD
=========================

.. _solver-commands:

Where does each command go?
---------------------------

Choose the column for the object receiving the command. For standalone
FDTD or DGTD, start with ``scene.add(...)``. A coupled model uses **both**
of the last two columns. The **Yee host** column describes ``scene.add(...)``
and **Inside subgrid** describes ``subgrid.add(...)`` on a ``SubGridDGTD``.
Coordinates alone do not transfer a command from the host to the subgrid.

* **Yes** means the solver uses the command. Some entries name its
  effect or the required owner instead.
* **Check** means the solver accepts only some configurations. The
  :download:`command map <_includes/solver_api.csv>` lists the conditions.
* **Ignored** means the setting appears in ``scene.validate().ignored``
  and a normal run warns. Pass ``strict=True`` to ``validate`` or ``run``
  to turn this into an error.
* **No** means the placement or feature is unsupported. A check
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
     - No
     - Required
     - No
   * - ``DGTDDomain``
     - No
     - Required
     - No
     - No
   * - ``SubGridDGTD``
     - Makes a coupled model
     - No
     - One per subgrid
     - No
   * - ``Discretisation``
     - Cell sizes
     - Reference spacing and automatic mesh sizing
     - Cell sizes
     - No
   * - ``DGTDMesh``, ``DGTDSolver``
     - Ignored
     - Scene or domain
     - Ignored
     - Yes
   * - ``DGTDMeshRefinement``
     - Ignored
     - Scene or solver
     - Ignored
     - In the subgrid solver only
   * - ``DGTDHPRefinement``
     - No
     - Inside ``DGTDMeshRefinement``
     - No
     - Inside the subgrid solver's ``DGTDMeshRefinement``
   * - ``TimeWindow``
     - Yes
     - Yes
     - Host and all subgrids
     - No
   * - ``TimeStepStabilityFactor``
     - Yee step
     - Scales default Courant factor
     - Yee step
     - No
   * - ``Convergence``
     - Check
     - Scene or solver
     - No
     - No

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
   * - ``cad.Assembly``
     - Volumes and voxelised sheets
     - Yes
     - Volumes and voxelised sheets
     - Yes
   * - ``GmshGeometry``
     - No
     - Domain only
     - No
     - Yes
   * - ``Box``, ``Material``
     - Yes
     - Yes
     - Yes
     - Yes
   * - ``Edge``, ``MagneticEdge``, ``GeometryObjectsRead``, ``GeometryView``
     - Yes
     - No
     - Yes
     - No
   * - ``MagneticAveraging``, ``DispersiveAveraging``
     - Yes
     - Ignored
     - Yes
     - No
   * - ``PMLThickness``
     - Outer grid
     - Outer domain
     - Outer grid
     - No
   * - ``Waveform``, ``ExcitationFile``
     - Yes
     - Yes
     - Yes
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
     - Check
     - Check
     - Check
     - Check
   * - ``VirtualWaveguide``
     - Check
     - No
     - Check
     - No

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

Browse the :ref:`dgtd-api-reference` by task or use the downloadable table.

:download:`Download the complete command map (CSV) <_includes/solver_api.csv>`
and filter **Public name**. The map separates 2D and 3D for standalone
DGTD and for subgrids. **Restricted** in the CSV corresponds to **Check** in
the tables. See **Notes** for the supported configurations,
the required owner and differences in units. **Nested** means to pass the
object as an argument to another command. **N/A** covers cases outside that
column, including result types and post-processing helpers.

The last columns give the call signature, accepted keyword names and
source locations. A valid keyword can still have solver-specific limits.

***************************************
Adaptive mesh and polynomial refinement
***************************************

Start with :ref:`dgtd-first-mesh`. Use a pilot run to identify elements
that need smaller edges or adjust the polynomial degree within existing
elements. Compare the same physical observable on successive meshes.

.. _dgtd-mesh-refinement:

Automatic mesh refinement
=========================

To refine a standalone domain or a DGTD subgrid, set
``mesh_refinement=True`` on its ``DGTDSolver``. You can keep the mesh
preset and size limits you already chose. For example, the
:ref:`inset-fed patch <dgtd-inset-refinement>` uses

.. code-block:: python

   # The preset sets the starting sizes across the model.
   region.add(g.DGTDMesh(preset="fine", max_frequency=10e9))
   # True adds one pilot to choose where to request smaller elements.
   region.add(g.DGTDSolver(mesh_refinement=True))

During ``g.run``, the solver builds the requested mesh and runs a short
P1 pilot on the ``extremely_coarse`` preset. The pilot keeps the production
geometry order, CAD and meshing frequency. By default it selects the
strongest 1% of eligible elements, excluding auxiliary guides and the main
DG absorbing layers. A standalone pilot uses RK4. A DGTD subgrid uses
LTS-Verlet on a separate copy of its Yee host, with the same host
excitation and time step.

* In 2D, the pilot tracks the peak gradient of the energy-scaled fields
  across all pilot samples, weighted by the square root of triangle area.
  On curved cells it integrates the squared physical gradient with the
  mapped area weights. A spatially uniform score shows no preferred
  location. A marked triangle at a wall places its target on the wall edge.
* In 3D, the pilot takes the RMS of the indicator over up to 33 field
  samples. The default indicator is magnetic divergence for a standalone
  domain and field gradient for a subgrid. Curved cells use physical
  volume weights for the mapped derivatives. Marks for a curved PEC
  edge or surface use the geometry nodes to follow the wall.
  The pass attribute ``unprojected_marks`` counts marked cells too far
  from the PEC target to contribute a size constraint. When the model
  also has remote dielectric features, choose
  ``indicator="gradient"`` to keep 3D targets at the marked cell centres.

Automatic pilot duration accounts for finite drive gates, sampled
waveform tables and an estimated diagonal transit through the slowest
material. Specify ``pilot_duration`` in seconds for delayed arrivals or
long ringdown. A 3D pilot or an hp pilot first checks the phase coverage
of its evenly spaced samples at known carrier and modal centre frequencies.
It staggers sample times when any phase would capture less than half
the carrier's mean square, when the carrier is unknown, or when drive
gates require additional samples. The HDF5 dataset
``mesh_refinement/pass_1/sample_steps`` records the selected zero-based
step numbers. Each later pass has its own group.

Gmsh regenerates the original CAD with local targets in addition to the
requested production sizes. The solver checks the resulting element count,
stable step and estimated work against the original mesh. It keeps the
last accepted mesh if the pilot has no localized signal, the proposed
mesh is unchanged or a budget is exceeded. The final simulation starts
from zero with the requested field order, time integrator, loads and
monitors. With fixed geometry, subsequent shots reuse that mesh.

The local scores identify field variation. Check convergence of the
quantity you need, such as a complex port response or a radiation pattern.
A short pilot can miss a delayed pulse or an unresolved feature. Increase
the pilot duration or resolution when needed. Use a named terminal gap
and a PML thickness in metres to hold these physical dimensions fixed.
Use a time window in seconds for equal-duration comparisons.

To change the defaults, replace the solver line above with this block.
The :ref:`monopole example <dgtd-monopole-refinement>` shows another
option for standalone models, adding ``DGTDMeshRefinement`` to the scene.
Choose one place to specify refinement.

.. code-block:: python

   # Run up to two 1 ns pilots. Each requests 0.7 mm elements
   # in the highest-ranked 1.5% of eligible cells.
   refinement = g.DGTDMeshRefinement(
       pilot_preset="coarse", pilot_duration=1e-9, max_passes=2,
       fraction=0.015, target_size=0.7e-3, max_work_ratio=2.0,
   )
   region.add(g.DGTDSolver(mesh_refinement=refinement))

Local refinement requires a mesh preset and geometry that Gmsh can
regenerate from native solids, a ``.geo`` file or a STEP model.
A fixed ``.msh`` file and CAD-only sizing cannot be refined. Geometry-only
previews show the requested mesh before the pilot.

In HDF5, ``/dgtd/mesh_refinement`` records the original mesh hash,
element count, smallest integration step, work limit and total
refinement time. Each ``pass_1``, ``pass_2``, … subgroup gives the
acceptance decision and reason. A completed pilot records its elapsed
wall time in ``pilot_seconds`` and stores the marked
cell centres in ``marked_centers`` and their ``scores``. Each row of
``targets`` gives the coordinates followed by the local size, all in
metres. An xy model stores (x, y, size) and a 3D model stores
(x, y, z, size). The mesh arrays directly under ``/dgtd`` belong to
the production solve.

.. _dgtd-hp:

.. _dgtd-subgrid-pilot:

Refining one or more subgrids
-----------------------------

The pilot keeps the host spacing, host step, geometry order and
``match_yee`` setting fixed. The accepted mesh has its own substep
count. The production run starts with fresh fields and material, port
and PML histories. Allow memory and setup time for the extra host,
even if the subgrid is small. In the :ref:`two-target model <dgtd-targets>`,
set ``mesh_refinement=False`` to compare the initial mesh with the
accepted one.

For :ref:`dgtd-hp`, also set ``hp_refinement=True`` on the solver. One
P2 pilot then guides the mesh and the local polynomial degrees. The
Yee interface stays at the maximum field order. Choose refinement
independently on each subgrid.

When any subgrid requests mesh or hp refinement, each pass runs on one
fresh copy of the host with all subgrids present. This lets a source on
one subgrid illuminate the others. The pilot runs through the longest
requested duration. Each subgrid samples its own interval and applies
its own work budget. A subgrid that has finished refining still exchanges
fields during subsequent passes. A pilot shared by several subgrids
bypasses the hp cache used for a single subgrid. Inspect the decisions
for each subgrid in ``/dgtd/<id>/mesh_refinement``.

Local field order and hp refinement
===================================

Use smaller elements (h) to fit a short geometric feature or resolve a
rapid field variation. Use a higher polynomial degree (p) on larger
elements that still have a smooth but under-resolved field. Keep the
geometry order (q) fixed when comparing field orders on a curved boundary.

For a model whose ``DGTDDomain`` or ``SubGridDGTD`` is named ``region``,
replace its mesh and solver declarations with these settings to
compare against a uniform P3 reference.

.. code-block:: python

   import gprMax as g

   region.add(g.DGTDMesh(preset="normal", max_frequency=3e9, geometry_order=2))
   region.add(g.DGTDSolver(
       field_order=3,
       hp_refinement=g.DGTDHPRefinement(min_order=2, refine_fraction=0.35),
   ))

This chooses P2 or P3 on the original mesh. Add
``mesh_refinement=True`` to the same solver to allow local remeshing.
The two decisions share one short P2 pilot per pass. Use only
``mesh_refinement=True`` for the original P1 pilot and uniform production
degree. Neither pilot advances the production clock. The final mesh and
degrees stay fixed throughout the transient.

A pilot samples up to 33 field states. It measures the energy lost by
projecting P2 fields onto P1 in each physical cell, and the jumps of
tangential electric and magnetic fields on shared faces. The jump
integral uses physical edge lengths in 2D and face areas in 3D, with
mapped tangents and normals on curved elements. gprMax divides each
cell's sum by its perimeter or surface area. Normal field jumps at
dielectric interfaces do not enter this jump term. A large
unresolved fraction flags a cell for possible h refinement. Among
smoother cells, the selection favors a large inradius relative to the
local wavelength and a strong residual. Results transfer to the
nearest pilot element of the same material. Quiet or unsampled regions
use the optical size estimate. The scores are heuristics. Check the
quantity of interest against a finer reference over the same physical
time and frequency band.

The :ref:`buried-pipe comparison <dgtd-hp-examples>` measures how
the minimum field order affects the received echo.

.. _dgtd-hp-settings:

DGTDHPRefinement
----------------

``hp_refinement=True`` is shorthand for ``g.DGTDHPRefinement()``.
``field_order`` sets the maximum polynomial degree. Standalone CPU,
CUDA and Metal runs accept P1 through P6. Yee subgrids support P1 through P4.
Use the following controls to adjust the policy.

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 25 16 59

   * - Argument
     - Default
     - Meaning
   * - ``min_order``
     - ``None``
     - Automatic selection uses P2 for a P3 through P6 ceiling and P1 otherwise. Explicit maps allow P1 by default.
   * - ``refine_fraction``
     - ``0.2``
     - Fraction of unprotected cells eligible for promotion to the maximum degree, rounded up. A frequency constraint can raise more cells.
   * - ``smoothness_threshold``
     - ``0.1``
     - Maximum unresolved energy or jump fraction for promotion. Higher values allow less smooth cells to receive a higher order.
   * - ``max_dof_ratio``
     - ``1.0``
     - Upper bound on active field unknowns divided by those of the uniform maximum order on the same mesh. The budget includes protected cells. It excludes auxiliary histories and workspace.
   * - ``resolve_frequency``
     - ``None``
     - Optional positive frequency in Hz for automatic selection. Require ten polynomial intervals per wavelength using local edge lengths and material properties at this frequency. Check other frequencies separately in dispersive media.
   * - ``pilot``
     - ``True``
     - Set to ``False`` for geometry and wave-speed ranking alone. A separately requested mesh refinement still uses its P1 pilot.
   * - ``orders``
     - ``None``
     - Integer vector in physical mesh order, or a callable returning that vector. Supplying it disables automatic degree selection. Use a callable if the mesh may change.
   * - ``protect``
     - ``None``
     - Optional callable returning one boolean per physical element. True forces the maximum degree, including for explicit maps.
   * - ``selector``
     - ``"legacy"``
     - Keep the original optical-size and residual ranking or choose ``"cost"`` for estimated squared error reduction per unit of work. The latter requires automatic orders.
   * - ``max_work_ratio``
     - ``None``
     - For ``selector="cost"``, a positive fraction up to one of the estimated uniform maximum-degree work on this mesh. Omit it to match the legacy work estimate.
   * - ``cost_profile``
     - ``None``
     - Measured compact CUDA or Metal profile for affine, native-precision 3D runs. Match the file to RK4 or LTS-AB3. Requires ``selector="cost"``.
   * - ``auto_lts_levels``
     - ``False``
     - For a calibrated LTS-AB3 run, pick the cheapest predicted time-tier limit up to ``lts_levels`` after allocating degrees.
   * - ``neighbor_weight``
     - ``None``
     - Nonnegative multiplier on mixed-order face transfers. The default is one with a profile and zero otherwise. Set one without a profile to count trace arithmetic.
   * - ``work_reference``
     - ``"legacy"``
     - Set ``"arithmetic"`` to match the original cost selector under the new prices and include its map among the candidates. Use this instead of an explicit work ratio.
   * - ``pilot_cache``
     - ``None``
     - Directory for reusable forward pilot energies across independent solves. Requires automatic orders and an enabled pilot.
   * - ``pilot_group``
     - ``None``
     - Explicit name for a representative pilot shared across different excitations. Requires a cache directory. Omit for exact reuse.
   * - ``goal``
     - ``None``
     - With ``selector="cost"``, weight the estimate for ``"receivers"``, ``"ports"``, ``"s_parameters"`` or ``"all"`` (receivers and ports).
   * - ``goal_radius``
     - ``None``
     - Positive length in metres controlling the spread of observation sensitivity. The default is twice the median longest physical element edge.
   * - ``goal_strength``
     - ``8.0``
     - Positive multiplier for the normalized observation sensitivity. The largest multiplier on the squared error estimate is one plus this value.

Both callbacks receive an array of shape ``(K, 3)`` containing mapped
element centres in metres. In a 2D model the invariant coordinate is
zero. For example, to choose the degree explicitly and protect a feed
neighbourhood in the xy plane, use

.. code-block:: python

   import numpy as np

   def order_map(xyz):
       return np.where(xyz[:, 0] < 0.04, 2, 3)

   def near_feed(xyz):
       return np.linalg.norm(xyz[:, :2] - [0.03, 0.05], axis=1) < 0.01

   policy = g.DGTDHPRefinement(orders=order_map, protect=near_feed)
   region.add(g.DGTDSolver(field_order=3, hp_refinement=policy))

The solver reserves the maximum degree on Yee contacts, virtual
guides, absorbing layers and selected boundary or port cells. The
standalone planar solver projects voltage terminal rows and their
current lifts together. An infeasible degree budget or frequency floor
raises an error. When reducing an automatic map to meet a budget, the
solver demotes lower priority cells first. The separate
``DGTDMeshRefinement.max_work_ratio`` limits estimated work per physical
second, accounting for local step levels. If this rejects a candidate
mesh, the pilot still chooses p on the last accepted mesh.
Use ``indicator="auto"`` for a joint field pilot.

On a fixed imported ``.msh`` use the p policy alone. For CAD models,
including STEP solids, a joint pilot can request a new conforming mesh.
For a scan with ``geometry_fixed=True``, the first shot determines the
mesh and order map. Protect the whole scan path or select a map from a
representative run if the first shot illuminates only part of the scene.
Keep terrain seeds fixed. A remesh can reassign heterogeneous material
bins because the cell centres move.

Choosing orders by estimated error reduction
--------------------------------------------

For a standalone model, start with a matched comparison on the same
mesh. Keep the pilot, order limits and promotion fraction identical.

.. code-block:: python

   policy = g.DGTDHPRefinement(
       selector="cost", min_order=2, refine_fraction=1 / 3,
   )
   region.add(g.DGTDSolver(field_order=6, hp_refinement=policy))

This policy first computes the legacy map including protected elements,
the wavelength floor and the DOF limit. Its predicted work sets the budget.
To set a different budget, add ``max_work_ratio=0.30`` to the hp policy.
This example then allows 30% of estimated uniform P6 work, including
mandatory cells. A very tight budget can be infeasible. The separate
mesh policy limits the growth in work, cell count and step count from
the starting mesh. A proposed remesh that cannot meet the hp work limit
is rejected. An infeasible starting mesh raises an error.

The error estimate uses the first omitted Taylor term for a smooth wave.
The phase across half the longest edge comes from ``resolve_frequency``
when supplied. Otherwise, the longest optical transit time sets a scale
of one radian. The squared term is weighted by element volume or area.
Pilot data additionally weight it by the local residual energy density
and the fraction attributed to smooth fields. A background weight of
1% of mean residual density retains some coverage outside a pulse.
A completely quiet pilot uses geometry alone. With joint remeshing,
rough cells are ranked by estimated benefit of halving h, discounted
where a degree increase offers a cheaper improvement.

The selector tries several global step limits. At each one it ranks
successive degree increases by the estimated reduction in squared error
per extra unit of work. Work counts volume derivatives, face lifts and
updates per simulated second, using local time tiers where applicable.
It recomputes the actual limiting clock of each trial map before checking
the budgets. The feasible map with the lowest estimated error wins.
The legacy map is also a candidate if it fits.

The search is greedy. Both error and work are estimates. Check a receiver
trace or the field against a reference, especially near a sharp front.
The work model omits pilot and setup time, backend padding, auxiliary
histories, host time-step rounding and device overhead. A lower estimate
can still give a slower run, particularly with expanded field storage.

GPU calibration and mixed faces
-------------------------------

To measure native RK4 kernels on the GPU you intend to use, run
the calibration driver from the repository root. Choose a quiet device
and repeat after changing hardware or the compact Maxwell kernels.

.. code-block:: console

   python -m testing.dgtd.hp_refinement.optimization.calibrate --gpu 0 --output runs/hp/device.json

The JSON profile contains timings for P1 through P6, an overhead for
each active degree, and the incremental cost of each directed trace
transfer. Inspect the accompanying validation CSV before relying on
the predicted times. Tiny batches are particularly sensitive to launch
overhead. The command above times FP64 kernels using CUDA graphs.
On Apple GPUs replace ``--gpu 0`` with ``--metal`` to measure FP32 kernels
using GPU timestamps on completed command buffers. Each profile identifies
its backend and device. Reading a profile on a CPU allows a numerical
cross-check of the selected space.

.. code-block:: python

   region.add(g.DGTDSolver(
       field_order=6, time_integrator="rk4",
       hp_refinement=g.DGTDHPRefinement(
           selector="cost", cost_profile="runs/hp/device.json",
           work_reference="arithmetic", refine_fraction=1 / 3,
           pilot_cache="runs/hp/pilots",
       ),
   ))

This setting computes the previous arithmetic-based map from the same
pilot, prices it using the measured profile and retains it as a fallback.
The selected map meets its predicted work budget without increasing the
estimated error. Check the actual timing and accuracy separately.
Use a profile only with compact-compatible physics. Leave it unset for
planar, curved, mixed-precision and coupled problems. LTS-AB3 uses a
separate profile as described below.

For a hardware-independent alternative, set ``neighbor_weight=1``
and omit the profile. The selector prices a change on both sides of
each shared face at the receiving cell's update frequency, including
different local time tiers. It can move work towards cells that match
their neighbours. The time integrator and numerical flux are unchanged.
HDF5 records ``mixed_faces``, ``legacy_mixed_faces``, ``face_work`` and
``face_work_total`` when this term is active. With a profile, work has
units of microseconds per simulated second. ``launch_work`` includes
one fixed cost per active degree at each RK stage for RK4.

Calibrated LTS-AB3
------------------

Generate the profile on the target GPU. The driver measures Maxwell
kernels, history updates and trace exchange in isolation and then
validates them on complete AB3 schedules. For Metal, replace ``--gpu 0``
with ``--metal`` in this command.

.. code-block:: console

   python -m testing.dgtd.hp_refinement.lts.calibrate_lts --gpu 0 --output runs/hp/lts.json

.. code-block:: python

   region.add(g.DGTDSolver(
       field_order=6, time_integrator="lts-ab3", lts_levels=4,
       hp_refinement=g.DGTDHPRefinement(
           selector="cost", min_order=2, refine_fraction=1 / 3,
           cost_profile="runs/hp/lts.json", work_reference="arithmetic",
           auto_lts_levels=True,
       ),
   ))

The model charges one Maxwell launch for each active degree on each
tier. History prediction and advancement run at the tier's rate.
Slow donors predict at the fast rate. Fast donors accumulate at that
rate and publish at the slow rate. The model counts a donor node only
once per receiving tier, even when several faces share that node.
Setting ``neighbor_weight=0`` disables the degree transfer increment.
Exchanges across time tiers still count.

The degree selector prices the nominal CFL schedule. It includes
new or retired launches and tier changes when repricing a candidate.
The production solver then rounds the time step to fit the requested
window and pins sources to the fine clock. With ``auto_lts_levels=True``
it compares every cap from one through ``lts_levels`` on that schedule.
It may shorten local steps when avoiding extra launches is cheaper.
The fine step, output times and degrees stay fixed. A cap of one
updates every cell on the fine clock. Equal estimates keep the larger cap.
The estimate covers steady stepping. RK startup, auxiliary physics,
the pilot, compilation and output can affect the measured runtime.

The ``hp`` HDF5 group stores ``predicted_stride``, ``history_work``,
``exchange_work`` and ``element_launch_work`` for the nominal allocation.
The array ``level_work`` gives the estimated microseconds per simulated
second for caps 1 through the configured maximum at the rounded clock.
The attributes ``selected_lts_levels`` and ``scheduled_work`` describe the
chosen cap. Inspect ``dgtd/element_time_stride`` for the actual strides.
Compare both field and probe error, especially near a point source.

Pilot reuse and observation goals
---------------------------------

Set ``pilot_cache`` to reuse a compatible forward pilot across independent
runs. The solver rebuilds the pilot mesh and operator to check compatibility,
then skips the pilot time integration on a hit. It stores energy summaries,
recomputes h marks and orders for the current objective, and starts the
production solve from zero. The pass metadata include ``pilot_cache_hit``,
``pilot_cache_same_excitation``, ``pilot_advance_seconds`` and
``pilot_saved_seconds``. A callable without a stable sample table or
an independently evolving additional Yee subgrid can bypass reuse.
Use a fresh directory after changing the pilot implementation.

Exact reuse includes the excitation. To use one representative shot
across several source positions or drives, give them the same explicit
``pilot_group`` name. Run the intended representative first. Mesh,
material, load and timing checks still apply. Validate the most distant
shots against fresh pilots because the representative may miss a feature.
With ``geometry_fixed=True`` the existing first-shot degree map remains
fixed for the scan.

To concentrate work around a measurement, enable the appropriate goal
on the DGTD region containing that measurement.

.. code-block:: python

   policy = g.DGTDHPRefinement(
       selector="cost", goal="receivers", goal_radius=0.025,
       neighbor_weight=1, pilot_cache="runs/hp/pilots",
   )

The selector forms a source from the observation rows or modal cuts
and solves the adjoint of a scalar screened diffusion model on the
cell graph. Material transmission and loss affect how sensitivity
spreads through the mesh. The resulting weight acts on both p gains
and h marks. Inspect ``goal_seed`` and ``goal_weight`` under ``hp`` and
``hp_goal_weight`` in the pilot report. The S-parameter goal uses
reference-plane support and impedance-weighted voltage sensitivities.
This approximation omits Maxwell phase, modal conversion and frequency
cancellation. Check the actual waveform or complex S-parameter against
a reference, especially near a resonance.

Higher orders in smooth regions
-------------------------------

For a wave crossing a large homogeneous region on a graded mesh, try
P5 with P6 on the largest smooth elements. To reproduce a geometry-only
selection on a mesh already known to carry a smooth field, use

.. code-block:: python

   region.add(g.DGTDSolver(
       field_order=6,
       hp_refinement=g.DGTDHPRefinement(
           min_order=5, refine_fraction=1 / 3, pilot=False,
       ),
   ))

Leave the pilot enabled if smoothness is unknown. Compare the result
with uniform P4 and P5 runs over the same physical time. Each P6
tetrahedron carries 84 nodes, compared with 56 for P5 and 35 for P4.
The local step limit also falls as the degree rises. A region full of
tiny protected elements, including PML or feed cells, can set the
cost of the entire run. Geometry still uses at most cubic maps. The
port eigenproblem supports orders up to four. Select ``element_order="auto"``
or an explicit order up to four on a P5 or P6 model.

See the :ref:`graded cavity <dgtd-hp-examples>` for the effect of
placing P6 on the largest tetrahedra.

When updating an existing source checkout, rebuild the Cython extensions
with ``python setup.py build_ext --inplace --force`` before using P5 or P6.

Storage, performance and diagnostics
------------------------------------

The solver determines local stability limits after choosing polynomial
degrees and before assigning time tiers. See :ref:`dgtd-mixed-theory` for
the transfer between orders.

* Standalone 2D time stepping uses a compact sparse operator and compact
  field storage. Assembly still constructs the maximum-order operator.
* Standalone native-precision CUDA and Metal runs on affine tetrahedra store the
  active fields, rates, RK residual and any AB predictors and histories
  at their local degree. Each degree uses its own reference tables. Across
  a degree change, the neighbour trace is oriented and transferred onto
  the receiving face by interpolation or mass projection. The linear
  affine flux and this projection commute. PML and incident sheets
  retain the maximum degree. Dipoles, probes and terminal rows use the
  same local space as the associated fields.
* Mapped cells, eigenmode ports, far-field surfaces, snapshots, SAR,
  radiometry and convergence monitoring use expanded tetrahedral fields.
  Native CUDA and Metal pack RK residuals and AB histories in these cases
  when there are no dynamic walls. CPU tetrahedra, coupled regions,
  mixed precision and dynamic wall histories use expanded fields.
* CPU, CUDA and Metal support the policy in single-process runs.
  :ref:`Several coupled regions <dgtd-multiple-subgrids>` share one pilot
  per pass. Distributed domain decomposition requires uniform degree.
  Allow for pilot, assembly and transfer costs when
  measuring runtime. Fewer active unknowns need not reduce elapsed time.

Geometry-only output shows provisional ``FieldOrder`` and
``OrderProtected`` cell arrays in VTKHDF. Boundary facets have order zero.
This preview skips the field pilot and any remeshing. In the solution
file inspect ``hp`` under the DGTD output group. For a standalone run use

.. code-block:: python

   import h5py

   with h5py.File("model.h5") as f:
       hp = f["dgtd/hp"]
       print(np.unique(hp["orders"][:], return_counts=True))
       print(hp.attrs["storage"], hp.attrs["dof_ratio"])

``node_offsets`` counts active nodes before each element and includes
the final total. ``priority``, ``smoothness`` and ``protected`` describe
the selection. Higher ``smoothness`` values indicate a less resolved
field. Explicit policies leave both score arrays at zero.
``final_fields`` always uses the maximum-order interpolation nodes.
``order_floor`` and ``order_ceiling`` record the allowed range.
``min_order`` and ``max_order`` are the actual extremes.

For ``selector="cost"``, compare ``predicted_work``, ``legacy_work`` and
``uniform_work`` with ``work_budget``. The ratio ``work_ratio`` uses uniform
work as its denominator. The corresponding ``predicted_error``,
``legacy_error`` and ``uniform_error`` are dimensionless ranking estimates
on this mesh. Compare them only for a common pilot and normalization.
The arrays ``legacy_orders``, ``element_work``, ``squared_error`` and
``gain_per_work`` give cell-level diagnostics. The last array estimates
the benefit of one further degree before eligibility and budget checks.
``priority`` normalizes it by the largest value. VTKHDF preview adds
``LegacyOrder`` and ``EstimatedWork``. Reused scans preserve the original
selection and record ``current_element_work``, ``current_work``,
``current_uniform_work``, ``current_work_ratio`` and ``current_over_budget``
for the new shot. A moving dipole can change the time tiers.

``active_dofs`` and ``full_dofs`` count field components. The planar
output also records sparse operator bytes and auxiliary DOFs. Where
packed CUDA histories are available, ``volume_bytes`` and
``full_volume_bytes`` compare the volume vectors with a uniform
maximum-degree allocation. These include ``history_bytes`` and
``full_history_bytes``. In compact mode ``maxwell_table_bytes`` counts
geometry, index and operator tables, including the face transfer data
reported as ``transfer_bytes``. In expanded mode ``transfer_bytes``
counts the history transfer tables. Compact AB runs also report
``tier_bytes`` for step indices and ``register_bytes`` for fine-to-coarse
integrals. These counters exclude material, absorber, monitor and
driver allocations.
A field pilot adds residuals, jump fractions and sample locations to
``mesh_refinement/pass_1`` and any subsequent passes.

.. _dgtd-hp-examples:

Compare local field orders in a pipe survey and a cavity
--------------------------------------------------------

Use :ref:`hp refinement <dgtd-hp>` to vary the polynomial degree
across a mesh. The first comparison checks the echo from a buried pipe.
The second checks field accuracy and cost in a smooth cavity mode.

.. figure:: ../../testing/dgtd/hp_refinement/ground/results/ground.png
   :alt: P2 and P3 triangles around a pipe and the background-subtracted receiver signal

   A 1.5 GHz buried-pipe experiment with a 1.60 to 2.50 ns receiver gate.
   Keeping at least P2 reduced the relative echo error from 13.93% to
   0.90% against the same P4 reference. The P2–P3 run used 11,892 active
   field unknowns. Uniform P3 used 13,680 and gave a smaller error of
   0.19%. The P3 cells around the outside cover the absorbing layer.

Reproducible cavity, scattering, antenna and ground experiments are in
``testing/dgtd/hp_refinement``. The buried-pipe figure can be regenerated
from the repository root with

.. code-block:: console

   python -m testing.dgtd.hp_refinement.ground.run --output runs/pipe --cases hp_floor
   python -m testing.dgtd.hp_refinement.ground.plot_ground runs/pipe/hp_floor_present.h5

.. figure:: ../../testing/dgtd/hp_refinement/high_order/results/high-order.png
   :alt: Field error and CUDA time for uniform and locally promoted orders on a graded cube

   In a smooth cavity mode on 1,296 tetrahedra, both mixed maps had
   508,032 field unknowns. Putting P6 on the largest third reduced the
   relative field error from 5.72 × 10⁻⁷ to 7.48 × 10⁻⁸ and took 377 RK
   steps instead of 513. Uniform P6 had lower error and used 653,184
   unknowns. The timings exclude setup and file output.

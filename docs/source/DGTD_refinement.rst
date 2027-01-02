***************************************
Adaptive mesh and polynomial refinement
***************************************

The element size *h* controls which geometric features the mesh resolves.
The field degree *p* controls how much variation each element can represent.
Start with :ref:`dgtd-first-mesh` and choose a setting for
``DGTDSolver(mesh_refinement=...)``.

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - Setting
     - What happens before the production solve
   * - ``False`` (default)
     - Use the requested mesh and a uniform ``field_order``.
   * - ``True``
     - Run a P1 pilot and request smaller elements where the fields vary most. Keep the field degree uniform.
   * - ``DGTDMeshRefinement(hp_refinement=True)``
     - Run the same mesh refinement, then try larger elements with higher field degrees in smooth regions at the accepted time step.

Both refinement options need a sizing preset and geometry that Gmsh can
regenerate from native solids, a ``.geo`` file or a STEP model. A fixed
``.msh`` file and CAD-only sizing cannot be refined. A geometry preview
shows the mesh before the pilot. Once the production solve starts, its
mesh and degrees stay fixed.

.. contents:: On this page
   :local:
   :depth: 2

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
step numbers in 3D. In 2D the usual mesh indicator still uses every step.
The optional patch samples appear in ``hp_sample_steps``. Each later pass
has its own group.

Gmsh regenerates the original CAD with local targets in addition to the
requested production sizes. The solver checks the resulting element count,
stable step and estimated work against the original mesh. It keeps the
last accepted mesh if the pilot has no localised signal, the proposed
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

For curved CAD with tight size limits, set ``pilot_preset="production"``
to keep the requested mesh preset, curvature sampling and local size
limits. The pilot still uses P1 fields. This can avoid poorly shaped
elements and very short stable time steps around small curved surfaces.
Check the pilot step and element count in the refinement report.

What changes on the second pass
-------------------------------

In 3D, the second pilot starts from zero on the pilot preset with the
first pass's accepted size constraints. It ranks the new pilot cells
and adds targets to the existing ones. Gmsh then rebuilds the production
mesh from the CAD, using the original mesh settings and both sets of
targets. The work, time-step and element-count limits still refer to
the original production mesh.

In the example above, both passes request 0.7 mm at their targets.
The second pass can extend the refined area or revisit the same edges.
If you omit ``target_size``, the automatic 3D target includes a factor
of 0.8 for each additional pass, subject to the minimum size. The
marked fraction applies to eligible pilot cells. It does not prescribe
the increase in the number of tetrahedra. Remeshing can also redistribute
cells while leaving the total nearly unchanged.

Only the last accepted mesh gets a full field solve. To compare the
solutions after each pass, run the same scene with refinement disabled,
then with ``max_passes=1`` and ``max_passes=2``. Check the mesh hashes
and the acceptance flags before comparing the results.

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

.. _dgtd-loop-mesh:

Refinement at a loop antenna feed
---------------------------------

The :ref:`loop antenna <dgtd-bent-loop>` uses a 0.45 mm target size
on both passes. Each pass concentrates cells near the two contacts.
The first pass increases the number of triangles on each contact from
55 to 75. The second keeps 75 triangles on each face and changes the
tetrahedra in the gap.

.. figure:: ../../examples/dgtd/loop_antenna/figures/mesh.png
   :align: center
   :alt: Loop feed surface and a section through the air mesh before refinement and after each pass.

   The orange box marks the feed. In the same 4 × 6 × 4 mm region,
   the number of tetrahedra rises from 1,101 to 1,477 and then 1,493.
   The total element count changes by less than 1% as Gmsh redistributes
   cells across the domain.

We reconstructed the intermediate meshes from the CAD and the saved
targets, accumulating the targets across passes. Each mesh matched the
hash in the refinement report.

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

Choose :ref:`dgtd-hp` separately on each subgrid. Its Yee interface
stays at the maximum field order. The trial must preserve the accepted
number of DG substeps per Yee half-step.

When any subgrid requests mesh refinement, each pass runs on one
fresh copy of the host with all subgrids present. This lets a source on
one subgrid illuminate the others. The pilot runs through the longest
requested duration. Each subgrid samples its own interval and applies
its own work budget. A subgrid that has finished refining still exchanges
fields during subsequent passes. Inspect the decisions
under ``/dgtd/mesh_refinement`` for a single subgrid or
``/dgtd/<id>/mesh_refinement`` for each of several subgrids.

.. _dgtd-hp:

Joint mesh and field order refinement
=====================================

Use this option to replace many small cells in smooth regions with
larger cells at higher polynomial degree. The ordinary mesh refinement
runs with the nominal ``field_order``. Its last accepted production mesh
and clock are the reference. If every mesh pass is rejected, the original
production plan is the reference. Only the chosen plan runs the full transient.
Joint hp runs in a single process on OpenMP, CUDA or Metal. A standalone
domain split across MPI ranks requires uniform field order.

.. code-block:: python

   region.add(g.DGTDMesh(preset="fine", max_frequency=3e9))
   region.add(g.DGTDSolver(
       field_order=2, time_integrator="lts-ab3", lts_levels=4,
       mesh_refinement=g.DGTDMeshRefinement(hp_refinement=True),
   ))

This example starts at P2. The planner can try P3 and P4 in turn.
A P4 ceiling permits a mixture of degrees. The selected mesh can still
be uniform P2 if no trial qualifies. To check the result, repeat the
run with ``hp_refinement=False``, keep the other settings fixed and
compare the :ref:`refinement report <dgtd-hp-report>` and receiver traces.

``True`` selects ``DGTDHPRefinement()``. To customise the search, put
the policy inside the mesh refinement object. This version keeps
production mesh sizes for the P1 pilot and limits the requested increase
in bulk edge length to a factor of three.

.. code-block:: python

   refinement = g.DGTDMeshRefinement(
       pilot_preset="production",
       hp_refinement=g.DGTDHPRefinement(
           min_order=2, max_order=4, max_coarsening_factor=3.0,
       ),
   )
   region.add(g.DGTDSolver(field_order=2, mesh_refinement=refinement))

.. _dgtd-hp-settings:

DGTDHPRefinement
----------------

.. list-table::
   :class: api-parameters
   :header-rows: 1
   :widths: 30 15 55

   * - Argument
     - Default
     - Meaning
   * - ``min_order``
     - ``None``
     - Lower degree bound. Defaults to one below nominal with a P2 floor, or P1 for nominal P1.
   * - ``max_order``
     - ``4``
     - Upper degree bound for 2D TE, 2D TM and 3D. Standalone domains can explicitly request P5 or P6. The range must include the nominal degree.
   * - ``max_coarsening_factor``
     - ``5.0``
     - Largest multiplier on the bulk size request. One disables coarsening.
   * - ``max_refinement_factor``
     - ``1.0``
     - Maximum additional subdivision factor on rough patches within the joint trial. One disables it. A smaller size paired with lower degree requires at least the nominal to lower degree ratio.
   * - ``smoothness_threshold``
     - ``0.1``
     - Largest relative patch disagreement eligible for coarsening, between zero and one.
   * - ``calibration``
     - ``"auto"``
     - Time each distinct feasible plan on the selected backend for sufficiently long runs. Use ``"refresh"`` to repeat measurements or ``"off"`` for work estimates alone.
   * - ``retry_wavelength``
     - ``False``
     - Allow one extra remesh per candidate that exceeds the local wavelength budget.
   * - ``save_trial_meshes``
     - ``False``
     - Save element corners and field degrees for each assembled candidate. This increases memory and HDF5 use.

Choose ``max_order`` above the nominal degree to allow a promotion.
For example, a standalone P4 reference needs a P5 or P6 ceiling.
Lowering ``min_order`` alone leaves the default coarsening search unchanged.
To allow P3 to fall to P2 in rough regions, set ``max_refinement_factor``
to at least 1.5. The realised edge must also shrink to at most two thirds
of the local reference length. This option applies within a coarsening
trial.

How the pilot identifies smooth regions
---------------------------------------

The same P1 pilot samples provide a second measurement. Each cell predicts
the fields at its same-material neighbours using a linear fit through its
corners. The score divides the accumulated squared prediction residual by
the sum of residual and field energies. A large gradient can still give a
small score. Cells with little signal or incomplete neighbourhoods provide
no evidence for coarsening. A short or under-resolved pilot can miss
important features. Use a longer pilot or the production preset when needed.

The planner combines this field measurement with clearance on the accepted
production mesh. It counts connected rings of same-material neighbours
away from interfaces, walls, protected cells and the PML. This matters
when the pilot mesh is too coarse to represent a small feature well.
The same checks apply to homogeneous patches in air, vacuum, soil and
other dielectrics. Curved cells do not qualify as affine patches.

For point sources and receivers, the planner keeps the interior vertices
of the cells at each site, all cells touching their vertices and the
next layer across faces. It can restore the original connectivity inside
a patch with the same vertices and exterior faces. The trial must retain
the physical geometry, material and trace support at each site. At a shared
face, ``receiver_trace="lowest"`` can select a different physical cell
after renumbering. Such a trial fails. With ``"average"`` all contributing
cells must survive. With ``geometry_fixed=True``, the planner follows
``SrcSteps`` and ``RxSteps`` through the requested shots, including a
restart offset. A subgrid uses the displacement rounded to the Yee grid.
In a standalone :doc:`study <studies>`, absolute case positions take
precedence. The planner includes scheduled dipole positions and the
positions where each receiver records. The work comparison uses the
loads for the shot being planned.

How much larger a cell can be
-----------------------------

For nominal P2 the first trial can request twice the bulk length at P3.
P4 requires an additional ring of pilot cells with scores below one
quarter of the threshold. Each further degree adds one ring and divides
the score limit by four. In these wider patches the size request grows
by one reference length per degree. When the reference requests more
than ten elements per wavelength, the planner scales the wider requests
by the ratio of that count to ten. For example, at 14 elements per
wavelength a P4 patch can request 4.2 times the reference size while
the P3 request stays at twice the size. The multiplier respects the
configured cap and a target of ten polynomial intervals per wavelength.
The planner rechecks the realised footprint of each larger simplex.
Pilot and reference cell centres inside it can lower the degree ceiling
even if the nearest centre indicates a smooth region.

When a higher order pays for itself
-----------------------------------

The first promotion compares actual area in 2D or volume in 3D with
same-material cells among the eight closest reference centres.
Let :math:`V` be the proposed measure, :math:`\bar V` the mean of those
:math:`n` reference measures and :math:`s,s_i` the new and old local
strides in fine ticks. The simplex node count grows by :math:`(p+d)/p`
from degree :math:`p-1` to :math:`p` in dimension :math:`d`. To avoid
increasing either nodes or node updates per unit area or volume, require

.. math::

   \frac{V}{\bar V} \geq \frac{p+d}{p}
   \max\left(1, \frac{n}{s\sum_{i=1}^n 1/s_i}\right).

At equal stride, P3 needs at least 10/6 times the area of a P2 triangle
or 20/10 times the volume of a P2 tetrahedron. Moving from stride four
to two doubles those thresholds. For higher promotions the comparison
uses the nearest cell of the preceding feasible plan when it has the
same material and is one degree lower. For instance, P5 needs 40% more
area or 60% more volume than P4 at equal stride.

The planner checks higher degrees in descending order, looking for two
unprotected face neighbours in the same material at that degree or
higher. It also removes isolated promotions after stability checks.
Protected degrees and the minimum degree required by the longest edge
take precedence. A smooth P4 patch can meet P2 directly through the
mixed-order numerical flux. A failed lower-degree trial does not block
a higher-degree remesh.

Checking resolution and stability
---------------------------------

Each distinct proposal uses the original CAD, boundary grading,
explicit size and material attenuation limits and accepted refinement
targets. The geometry order stays fixed. If the outer PML was specified
as a count, the trial reuses its physical thickness on the accepted mesh.
All proposals share one pilot per mesh refinement pass.

For a newly enlarged cell with longest edge :math:`L` and degree
:math:`p`, the solver checks

.. math::

   \frac{L}{p} \leq \max\left(\frac{L_\mathrm{ref}}{p_0},
                              \frac{\lambda_\mathrm{min}}{10}\right).

Here :math:`p_0` is the nominal degree. :math:`L_\mathrm{ref}` is the
longest edge among same-material cells in the eight nearest reference
centres, or zero if none match. The solver estimates the shortest
wavelength :math:`\lambda_\mathrm{min}` over the sizing band, including
samples around dispersive poles. This permits ten polynomial intervals
per wavelength or the local reference resolution if it was coarser.

Before assembling a trial, the mesher can move free interior vertices
to improve short altitudes or reduce excessive edge lengths. Its local
stability estimate uses the lowest degree needed to resolve each cell.
The solver then checks actual element lengths, order-dependent stability
limits and estimated updates at each LTS stride. It ranks feasible plans
that reduce the element count and promote at least one unprotected cell.
A protected region can force the full operator degree and prevent a saving.
Standalone four-level LTS-AB3 keeps the rounded reference output interval
and its eight fine ticks. A local stride may fall from eight to one.
If one tick is still too long, the trial fails. Uniform stepping must
meet the reference step everywhere. The standalone time window and
planned sample count stay fixed. A subgrid keeps the same number of
fine steps per Yee half step.

With ``retry_wavelength=True``, an oversized edge triggers one local
size correction per failed candidate. The planner reduces bulk multipliers
at same-material reference centroids within one offending element length.
It scales the request by the allowed-to-actual length ratio, caps it at
the assigned degree and never lowers it below one for this correction.
Existing finer targets are preserved. Overlapping corrections use the
smaller request. Gmsh regenerates the full mesh, so connectivity can also
change outside the corrected regions. The planner reuses the pilot and
rechecks degrees, wavelength, stability and both clocks. An unsuccessful
retry discards the proposal. For example, ``hp_p5_wavelength_violations``
counts the initially oversized elements and ``hp_p5_reduced_targets``
counts the size requests tightened for the retry. The final outcome is
in ``hp_p5_reason``. Extra setup may outweigh any stepping savings.

Timing feasible candidates
--------------------------

With ``calibration="auto"`` and at least 256 production intervals, the
planner times the reference and every distinct feasible candidate.
The planner processes successive candidates as they are built, keeping
the best measured and estimated plans. Each run uses private fields on
the selected CPU, CUDA or Metal backend, including hybrid Metal and
OpenMP. After three warm-up intervals, a pair of updates estimates the
cost. Expensive schedules use the median of three pairs. For fast
schedules the planner takes the median of five longer batches aiming
for 15 ms each, up to 24 updates per batch and within the available
record length.
The test includes material updates, mixed orders and local stepping.
Standalone 2D reuses the assembled sparse operator of the selected plan.
Affine 3D runs with supported loads can use compact mixed-order storage
on OpenMP as well as the accelerator backends.
For a coupled region it measures two DGTD half steps per host interval,
excluding transfers to the Yee grid and the host solve. The planner
keeps the reference unless a candidate measures at least 3% faster.

Timings are cached under ``$XDG_CACHE_HOME/gprMax/dgtd`` (by default
``~/.cache/gprMax/dgtd``) for the device, precision, thread count and
specific meshes, materials, drive positions and schedules.
Use ``"refresh"`` to replace the measurements, including on shorter runs
with at least nine intervals.
With timing disabled, unavailable or skipped on a short run, the planner
requires a decrease in estimated work. Leave hp refinement disabled
to skip all joint trials and timing.

.. _dgtd-hp-report:

Read the refinement report
--------------------------

For a small CPU example, run the following command from the repository
root. It solves a buried pipe and a background model, each with mesh
refinement alone and with joint refinement.

.. code-block:: console

   python -m examples.dgtd.hp_refinement.run --case pipe --calibration refresh

Read the last pass in the joint run. For a single subgrid or a standalone
domain, start at ``/dgtd``. For several subgrids use ``/dgtd/<id>``.

.. code-block:: python

   import h5py
   import numpy as np

   with h5py.File("runs/dgtd_hp_refinement/pipe_joint.h5") as f:
       region = f["dgtd"]
       passes = region["mesh_refinement"]
       step = passes[f"pass_{len(passes)}"].attrs
       print("Mesh pass", step["accepted"], step["reason"])
       print("Joint trial", step["hp_accepted"], step["hp_reason"])
       if step["hp_accepted"]:
           orders, counts = np.unique(region["hp/orders"][:], return_counts=True)
           for order, count in zip(orders, counts):
               print(f"P{order}", count)

The two decisions are independent. A rejected mesh pass can leave a
useful reference for the joint search. A rejected joint search keeps
the last accepted mesh at the nominal degree. The final mesh and traces
in the file always belong to the selected solve.

If the joint trial falls back to the reference, start with
``hp_reason``.

* ``pilot unavailable`` means the last pass produced no usable samples.
  Check the mesh pass's ``reason``. Earlier passes may have used different
  size targets, so their samples are discarded.
* For ``no eligible coarsening patch``, check the order bounds, then
  inspect ``hp_illuminated`` and ``hp_geometry_limited`` when present.
  A longer pilot can help if the pulse has yet to reach the region.
* For ``no clear measured saving``, compare the trial times. A smaller
  mesh can still take longer if many cells require the fine step.

.. list-table:: What to check in the last pass
   :header-rows: 1
   :widths: 27 73

   * - Question
     - Attributes and datasets
   * - Which mesh was the reference?
     - Compare ``hp_reference_mesh_sha256`` with the mesh-only run's ``mesh_sha256``. Check ``hp_reference_sync_dt`` and ``hp_reference_fine_dt``. In a subgrid the synchronisation interval is a Yee half step.
   * - Which trial won?
     - ``hp_order_ceiling`` is the selected upper bound. ``hp_work_ratio`` compares its estimated work with the accepted reference. The ordinary mesh budget ``max_work_ratio`` uses the original mesh as its denominator.
   * - Why did the P4 trial succeed or fail?
     - ``hp_p4_eligible`` counts eligible reference cells. ``hp_p4_reason`` gives the outcome. ``hp_p4_footprint_limited`` counts cells whose interiors reduced their degree ceiling. A duplicate mesh with the same orders and strides is timed only once.
   * - Where did the degree change?
     - The dataset ``hp_p4_order_counts`` gives counts from P1 to P4. ``hp_p4_promoted_cells`` excludes forced promotions. ``hp_p4_mixed_faces`` and ``hp_p4_max_degree_jump`` describe transitions.
   * - How was cost assessed?
     - ``hp_calibration`` is ``measured``, ``cached``, ``off``, ``short`` or ``unavailable`` when a feasible trial exists. Compare ``hp_p4_work_ratio`` with ``hp_p4_time_ratio`` if timed. ``hp_time_ratio`` gives the measured winner's ratio.

Replace ``p4`` with the ceiling of interest. A trial that fails early
only reports checks it reached. With ``save_trial_meshes=True``, the
dataset ``hp_p4_corners`` contains coordinates in metres (element, corner,
coordinate). ``hp_p4_orders`` holds corresponding field degrees even if
another trial wins. The corner arrays omit curved geometry nodes.

**Interpreting a timing result.** Divide ``hp_p4_step_seconds`` by
``hp_reference_step_seconds`` to get the time ratio. For insight into
where a saving comes from, compare two other ratios.

* ``hp_p4_replacement_ratio`` is the reference element count divided by
  the trial count.
* ``hp_p4_break_even_ratio`` is the mean cost per trial element
  (``hp_p4_element_seconds``) divided by ``hp_reference_element_seconds``.
  It includes storage layout, mixed faces and local step frequencies.

Dividing the break-even ratio by the replacement ratio gives the same
time ratio. For example, halving the element count with 1.6 times the
cost per element gives a time ratio of 0.8.

**Checking accuracy and total cost.** Standalone 2D estimates count
projected sparse entries at the actual local strides. Volume estimates
include operator width and an empirical cost for OpenMP LTS-AB3.
Compare end-to-end times as well. Short timings omit mesh generation
and file output and can vary with device load. Check the sample times
and compare the same physical quantity, such as the background-subtracted
echo or complex port response, against the mesh-only run and a finer
reference. A saving in time per step guarantees neither a lower total
time nor a bound on the field error.

.. _dgtd-hp-examples:

Compare local field orders in GPR and a cavity
----------------------------------------------

Two-dimensional GPR
^^^^^^^^^^^^^^^^^^^

Run the three-target comparison with a long recording window to see
when faster stepping recovers the extra setup and output cost.

.. code-block:: console

   python -m examples.dgtd.hp_refinement.run --case runtime --extended --window-ns 54 --gpu 0 --calibration refresh

Omit ``--gpu 0`` for OpenMP or replace it with ``--metal`` for Metal.
Use ``--case silhouettes`` alone for the shorter background-subtracted
comparison. The finite PEC box includes boundary reflections.

.. figure:: ../../examples/dgtd/hp_refinement/results/silhouettes/extended_54.png
   :alt: P2 and mixed P2 through P4 meshes in air and soil with three PEC targets

   On a TITAN RTX the 54 ns solve took 138.80 s with mesh refinement
   and 77.47 s with joint hp refinement, including setup and output.
   The mesh went from 19,914 to 4,600 triangles. Both runs recorded
   24,382 samples at a 2.21484 ps interval. The relative L2 difference
   between the full receiver traces was 0.00484%.

For a 240 × 120 cm domain, compare four independent upper bounds against
one mesh-only solve. The example uses the same 600 MHz pulse with an
``extra_fine`` P1 pilot and a 6.1× bulk size limit.

.. code-block:: console

   python -m examples.dgtd.hp_refinement.run --case orders --gpu 0

.. figure:: ../../examples/dgtd/hp_refinement/results/silhouettes/orders.png
   :alt: GPR candidates through P6 and measured times for the plans selected under each cap

   The top panels show the trial meshes from the widest search. The
   timing and receiver comparisons below use each search's selected
   mesh. The P4 search took the least total time (116.67 s against
   140.85 s for mesh refinement alone). The P6 trial placed 37 P6
   triangles in soil. The P6 search selected the P5 mesh for stepping.

Three-dimensional cavity
^^^^^^^^^^^^^^^^^^^^^^^^

The 3D example uses a 100 mm air cavity with a point source and three
receivers. The diagonal section intersects the actual tetrahedra and
passes through the source and the first receiver.

.. code-block:: console

   python -m examples.dgtd.hp_refinement.run --case volume --calibration refresh
   python -m examples.dgtd.hp_refinement.run --case volume --calibration refresh --gpu 0 --output runs/dgtd_hp_volume_cuda

.. figure:: ../../examples/dgtd/hp_refinement/results/volume.png
   :alt: A section through the OpenMP meshes showing large P4 tetrahedra in the cavity

   On two OpenMP threads the P4 search selected 19,434 P2, 1,841 P3
   and 84 P4 tetrahedra. The largest relative L2 difference in Ez
   was 0.801% across three receivers. Total time fell from 1,036.38 s
   to 333.05 s in this run. Both solves used 825 samples at 0.764563 ps
   intervals. Workstation load varied. Across six alternating timing
   checks the median paired stepping speedup was 1.92×, compared
   with 4.29× in the plotted run.

.. figure:: ../../examples/dgtd/hp_refinement/results/volume_cuda.png
   :alt: Diagonal section of both tetrahedral meshes, the first receiver trace and elapsed times

   With a P4 ceiling on a TITAN RTX, the planner selected 20,182 P2
   and 2,336 P3 tetrahedra, down from 44,054 P2 tetrahedra. The largest
   relative L2 difference in the three Ez traces was 0.793%. The time
   loop fell from 6.01 s to 3.90 s. For this short recording, total
   time including setup and output rose from 45.24 s to 65.72 s.

Earlier studies with prescribed degree maps
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

These historical fixed-order-map studies isolate the effect of degree
placement. The first comparison checks the echo from a buried pipe.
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

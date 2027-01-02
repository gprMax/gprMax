CST geometry reference checks
=============================

This directory contains original models for comparing the importer with
CST Studio Suite. The reference is the state of a rebuilt project. Each
test checks the surviving object names, their materials and measurements
reported by CST. An attributed STEP export supplies a second check on
global placement, holes, disconnected regions and sheets.

The normal gprMax test suite replays the text fixtures without CST.
For a first pass over your own saved designs, use a gprMax installation
with the ``cst`` extra. A directory scan follows subdirectories and
reports the project path and the failing history step when available.
It does not require CST, a mesh or any electromagnetic results.

.. code-block:: console

   python -m gprMax.toolboxes.cst "my projects" --geometry-only --resolved > inspection.json

For an independent check on a computer with CST, export a copy of each
trusted project with the first command below. Then use the gprMax
environment for the second command. Both operate on the new directory
``reference``. The JSON report checks the individual bodies before
overlap resolution. A difference in seam splitting can change the entity
counts while leaving the occupied region unchanged.

.. code-block:: console

   python testing/other_codes/cst/geometry/generate.py reference --trusted-project board.cst --trusted-project feed.cst
   python testing/other_codes/cst/geometry/audit.py reference > comparison.json

For a collection, use the following commands **only if you trust every
project in the source folder**. CST can execute macros when opening
projects. The first command preserves the original bytes and relative
paths in a new directory. It opens separate temporary copies to export
geometry so upgrades by CST cannot change the history under test.
It does not request a solver run. The second command compares each
project to its own STEP and material records. Both commands continue
after an error in one model and return a nonzero exit code on failure.

.. code-block:: console

   python testing/other_codes/cst/geometry/generate.py reference --trusted-directory "my projects"
   python testing/other_codes/cst/geometry/audit.py reference > comparison.json

Generating independent reference data needs a local installation and a
valid licence. Use a Python interpreter supported by your CST installation
with ``cst.interface`` on its import path. The generator has no dependency
on gprMax. Run the following commands from the repository root and use a
new output directory.

.. code-block:: console

   python testing/other_codes/cst/geometry/generate.py references --solve --exclude-case spiral_coil

The coil is compared separately below. Omit ``--solve`` for CAD
measurements only. Use ``--case slotted_board``
to select a single case, or repeat ``--case`` for several. The optional
``--trusted-project path/to/design.cst`` opens a copy of an existing
self-contained model and exports its final CAD and materials. Only open
trusted projects in CST, since the application can execute macros. The
generator never requests a solve of a supplied project.

Switch back to the gprMax environment with one of the
equivalent ``cst``, ``cad`` or ``step`` extras.

.. code-block:: console

   python testing/other_codes/cst/geometry/audit.py references --check-mesh > comparison.json
   python testing/other_codes/cst/geometry/native_board.py references/slotted_board.step references/trimmed_pad.step
   python -m gprMax.toolboxes.cst references/slotted_board.cst --geometry-only --resolved --probe 0 0 -0.0001

The second command constructs both examples directly with
``g.CADGeometry``. The board uses a rotated local frame and a reflected
slot. The pad uses a circular arc and a chord to reproduce the trimmed
sketch before cutting the hole for a separate pin. The command
checks the name, material, surface area, bounds and occupied volume of
each shape against the exported STEP and material map.

Omit ``--check-mesh`` for unsolved projects. For each solved project,
the audit compares the importer with the owning solid of each tetrahedron
and uniquely labelled wall triangle. This needs both ``Result/3d.slim``
and ``Result/model.gex``. It samples the linear corner centroid. If a
wall triangle has three corners on the same curved CAD face it also
checks the projection of the centroid onto that face. The report retains
the number of mismatches before projection. Each category includes up to
three example locations in metres. For the ten crossing-brick
cases the audit reads the two solids' mesh-group memberships from
``Result/model.gex``. The owner has both its exclusive group and the
common group. The audit compares that owner with the material returned by
the importer at the interior point (1.5, 2, 3) mm. It returns a nonzero
exit code for a missing or mismatched model, body, measurement or owner.

The audit checks bounds and centroids to 0.1 µm. Its relative tolerance
for areas, volumes and the symmetric difference divided by the larger
measure is 0.0002. CST counts both sides of a sheet in ``Solid.GetArea``.
The ``cst_area_m2`` measurement follows that convention. Use
``--metrics-only`` to omit Boolean intersection checks for approximate
spline or swept STEP surfaces. A failed STEP comparison can originate in
the export or its translation. Check the independent CST values in
``*.materials.json`` before using STEP as the geometry source.
If the STEP approximation has a known length error, the optional
``--length-tolerance-m`` adjusts only the bound and centroid checks.
``--intersection-tolerance-m`` controls the extra tolerance for the
intersection calculation, which defaults to zero. For instance, a
separate rounded-end plate with 35° twist and 10° taper required
``--length-tolerance-m 2.5e-7 --intersection-tolerance-m 1e-7``. The
maximum bound deviation was 0.198 µm. The CAD intersection was empty
at the default tolerance and gave a relative difference of 0.000033
with the explicit tolerance. Its replayed volume differed from the
direct CST measurement by 0.000045 mm³.

Reference observations
----------------------

In CST 2024.5 on Linux, with the HF Frequency Domain tetrahedral solver
and DefaultHF priority, the following owners were unchanged by reversing
creation order. A and B are dielectrics with relative permittivities 2
and 4. Cu is lossy metal. Zs is a tabulated opaque surface impedance.

====================  =====================  =====================
Left body material    Right body material    Common volume owner
====================  =====================  =====================
A                     B                      B
A                     PEC                    PEC
B                     Cu                     Cu
B                     Zs                     Zs
PEC                   Zs                     PEC
====================  =====================  =====================

The equal-class dielectric pair is resolved by the qualified solid name
in this configuration. Renaming and swapping materials in separate tests
confirmed this. Simulations using a different solver, mesh scheme or
version should be checked independently.

The other cases test construction and meshing.

* ``slotted_block`` subtracts a through-slot from a PEC cube. The cutter
  disappears and the remaining PEC volume is 6000 mm³.
* ``slotted_board`` extrudes a picked face, places a polygon in a rotated
  and translated WCS, mirrors a cutter and subtracts both slots. It
  inserts a via in the dielectric and joins it to the ground. The raw
  design contains B, Cu and PEC. The regions after resolving the
  remaining intersections measure 662.795, 93.515 and 180.811 mm³
  respectively. A coarse linear DGTD mesh gave 662.881 mm³ for the
  dielectric, with the small difference due to the faceted via.
* ``bent_traces`` copies the four lower edges of a substrate to create a
  PEC backing. It rounds a corner of a polygonal path, creates a sheet
  of width 1 mm with semicircular ends and mirrors it with a material
  override. The left trace uses Zs and the right uses Cu. Each covers
  17.927 mm². The dielectric volume remains 768 mm³.
* ``stepped_pad`` makes two corner cuts and selects an edge, a vertex
  and a face on the second cut. The saved selection geometry in
  ``Model.bwc`` identifies the edge used to measure the extrusion.
  The dielectric core is 3060 mm³ and the copper pad is 300 mm³.
* ``split_stock`` splits disconnected blocks and a cut rail into six
  pieces. The left block must become PEC and the middle rail piece Cu.
* ``twisted_plate`` drills a round hole and cuts a rectangular slot
  in a dielectric. It extrudes the resulting perforated face by 3 mm
  in PEC with 10° taper and 35° twist. The PEC volume is 418.589 mm³.
  Of 602 wall facets, 295 had flat centroids outside the PEC. Their
  three corners and the projected centres are on the PEC surface.
* ``tangent_loft`` connects an offset PEC block to a dielectric with
  a PEC loft of tangency 0.25. The loft occupies 115.366 mm³.
  All 520 wall triangles matched after curved-surface projection.
* ``wire_link`` converts a JEDEC5 wire into a PEC solid connecting
  pads at two elevations. The extended ends meet the pads at their
  upper faces. The wire volume is 1.66113 mm³.
* ``wire_array`` repeats both pads and the wire twice along a rotated
  working axis. The source remains PEC. The two copies become copper
  before the wires are converted into named solids. All ten bodies
  matched STEP and all 5,946 wall triangles matched the assigned metal.
* ``trimmed_pad`` trims a circle and line to an arc and chord in a tilted
  working frame. An extrusion and a PEC pin inserted through it leave
  55.2735 mm³ of dielectric.
* ``rounded_carrier`` refits a fillet as the top plane moves, saves the
  new face frame as an anchor and inserts a cylindrical PEC pin. A
  polygonal pad extruded in the restored frame joins the pin. The
  finished carrier occupies 283.2071 mm³ and the pin 9.0691 mm³.
* ``mirrored_housing`` stretches and mirrors two bricks before subtraction.
  Shearing the housing preserves the flat recessed face. Selecting it
  by number and extruding places 10.8 mm³ of copper on the floor.
* ``indexed_trace`` builds a copper outline from two arrays and an
  indexed coordinate table in a rotated frame. A PEC via displaces
  2.0106 mm³ of dielectric and 1.0053 mm³ of copper in the mesh.
* ``flexible_board`` bends a slotted PEC foil and dielectric around the
  local v axis. The 8 mm bend joins two straight ends. The foil occupies
  16.1745 mm³ and the substrate 122 mm³.
* ``cylindrical_patch`` bonds a dielectric film and a slotted copper patch
  to a 5 mm radius dielectric rod. The film occupies 23.625 mm³. The
  stretched copper occupies 5.625 mm³ and has 51.5 mm² of surface area.
* ``imprinted_pad`` projects a rotated polygon onto a dielectric block.
  The imprint creates face 7. Extruding that face by 0.5 mm produces
  11.25 mm³ of copper. The block retains its original 360 mm³.
* ``stamped_board`` imprints a PEC stamp on a dielectric substrate in
  a tilted frame. Deleting the stamp leaves face 13 on the substrate.
  Extruding that face forms a copper pad. Two insertions remove the
  same PEC via from both hosts. The final design volumes are 444.783,
  15.196 and 4.021 mm³ for the substrate, pad and via.
* ``crystal_global``, ``crystal_attached`` and ``crystal_swapped`` compare
  diagonal permittivities with a rotated solid frame and with exchanged
  x and y values. At 2.5 GHz the CST HF response of the rotated frame
  matched the global control to within 0.000001 dB on average across
  13 directions. Exchanging the values changed it by 8.69 dB on average.
  The audit compares the three patterns when the RCS files are present.
* ``four_way`` and ``four_way_reversed`` overlap dielectrics A and B,
  opaque impedance material Zs and PEC. In order of increasing X,
  each of the first three owns one 15 mm³ strip. PEC owns all four
  remaining strips in both creation orders.

For this set of 32 projects, CST 2024.5 produced 85 design bodies,
345,130 tetrahedra and 19,120 uniquely labelled wall triangles. The
material and owner checks agreed at every sampled point.

Changing-radius coil
^^^^^^^^^^^^^^^^^^^^

The additional ``spiral_coil`` case fits a 24-segment sketch to a
circular core. The PEC conductor starts at 15° and makes two turns
with 6 mm total rise and a radius ratio of 1.5. The imported volume is
78.3936 mm³. It matched all 6,197 CST tetrahedron samples and 418
labelled wall triangles after projection.

For the coil the two fitted surfaces are so close that a strict
OpenCASCADE intersection can return an empty shape. The STEP bound and
centroid differences are approximately 0.16 and 0.14 micrometres.
Use a separate comparison with 0.25 micrometre tolerances for this
example. The import and the mesh check use their original geometry.

.. code-block:: console

   python testing/other_codes/cst/geometry/generate.py curved --case spiral_coil --solve
   python testing/other_codes/cst/geometry/audit.py curved --check-mesh --length-tolerance-m 2.5e-7 --intersection-tolerance-m 2.5e-7

Optional electromagnetic comparison
-------------------------------------

After generating solved references, use unused target names outside the
reference directory. The following run settings exercise the complete
import, mesh, time integration and CST result writer.

.. code-block:: console

   python -m gprMax.toolboxes.cst references/slotted_block.cst --output block.cst --mesh fine --energy-db -45 --dft-tolerance 0.002
   python -m gprMax.toolboxes.cst references/slotted_board.cst --output board.cst --mesh coarse --energy-db -45 --dft-tolerance 0.002
   python testing/other_codes/cst/geometry/audit.py references --check-mesh --rcs block/DGTD/simulation.h5 --board-rcs board/DGTD/simulation.h5

The comparison uses absolute radar cross section at 2.5 GHz, phi = 0°
and theta from 0° to 180° in 15° increments. It reports mean absolute,
maximum and RMS differences in dB and a relative L2 difference in linear
units. These are solver comparisons, separate from the geometry checks.
There is no automatic electromagnetic agreement threshold. For the
slotted block with 48,618 DGTD tetrahedra the observed mean absolute
difference was 0.632 dB and the largest difference was 1.618 dB. Reopening
the published DGTD result in CST on an isolated copy gave a mean
absolute difference of 0.003 dB from the HDF5 samples.

Persistent pick numbers after brick operations
---------------------------------------------

The shape comes from a new CAD Boolean each time. For a later operation
that refers to a numeric ID, ``brick_ids.csv`` records the conventions
measured in CST 2024.5. Each row identifies two axis-aligned bricks in
their common local frame. For an axis, compare the lower endpoint of
the tool with the lower endpoint of the target and the upper endpoint
with the upper endpoint. Encode less than, equal and greater than by
0, 1 and 2. The digit for the axis is three times the first code plus
the second. L and H denote contact from outside the lower or upper end.
The configuration lists X, Y and Z in that order.

The topology column checks the pattern of incident vertices on all the
faces, edges and vertices. The remaining columns list the IDs in that
geometric order. An unexpected split invalidates the lookup. Neither
the table nor a saved pick supplies geometry for the solver.

To reproduce the data, use the gprMax environment with the ``step``
extra for the first and last commands. Use the CST Python environment
for the middle command. Start with an unused directory.

.. code-block:: console

   python testing/other_codes/cst/geometry/brick_picks.py prepare calibration
   python testing/other_codes/cst/geometry/brick_picks.py measure calibration
   python testing/other_codes/cst/geometry/brick_picks.py collate calibration
   diff gprMax/toolboxes/cst/brick_ids.csv calibration/brick_ids.csv

Three sets of 2,609 cases each vary the sizes, origin and proportions.
Each set contains 104,304 probes. Two more sets compare ``Insert``
against ``Subtract`` for all 665 nonempty cuts. The script checks volume,
area, uniqueness and consistency before writing the table. All 2,609
rows were consistent in the reference installation.

For an imprint, the first body's volume stays constant. Check every face,
edge and vertex on that body, including new divisions where the tool
only touches an edge. The 1,329 configurations exclude the two cases of
strict containment with disjoint boundaries. The three sizes gave
152,172 matching pick positions. The following commands reproduce the
table in a fresh directory.

.. code-block:: console

   python testing/other_codes/cst/geometry/brick_picks.py prepare stamps --imprint
   python testing/other_codes/cst/geometry/brick_picks.py measure stamps --imprint
   python testing/other_codes/cst/geometry/brick_picks.py collate stamps --imprint
   diff gprMax/toolboxes/cst/imprint_brick_ids.csv stamps/brick_ids.csv

For reflected bricks, use a fresh directory and add ``--mirrored`` to
the **measure** command. The three variants reflect both bodies and
probe positions across the x, y and z planes in turn. A separate check
reflecting only the stock or only the cutter showed that axial brick
cuts follow the cutter's handedness. Round tools retained their numbers.

Rectangular sheets
^^^^^^^^^^^^^^^^^^

Use the same environments as for bricks. The following commands
reproduce 2,136 arrangements for coplanar Booleans, a sheet imprinted
by a sheet or solid, and a sheet imprint on either end of a solid.
Two additional runs compare the 195 surviving cut shapes after
``Insert`` and ``Subtract``.

.. code-block:: console

   python testing/other_codes/cst/geometry/brick_picks.py prepare sheets --sheets
   python testing/other_codes/cst/geometry/brick_picks.py measure sheets --sheets
   python testing/other_codes/cst/geometry/brick_picks.py collate sheets --sheets
   diff gprMax/toolboxes/cst/sheet_ids.csv sheets/sheet_ids.csv

The first letter gives the axis normal to the sheet. The second
identifies a coplanar pair (P), a solid tool below, above or crossing
a sheet (D, B, X), or a sheet on the upper or lower face of a solid
(U, L). The two digits describe the spans in the other two axes.
Repeat with ``--mirrored`` on the measurement command only to reflect
both operands. This also works with ``--imprint`` for two solid bricks.

Use ``--mixed-sheets`` instead of ``--sheets`` on all three commands
for rectangular stamps which reach one edge of a solid. This tests three
orientations of the stamp relative to both a direct and a reflected
target. A reflection in the centre of the stamp preserves its position.
The first two digits of each ``mixed_sheet_ids.csv`` key give the target
handedness (0 direct, 1 reflected) and the reversed axis (0, 1 or 2).

Edge selection calibration
^^^^^^^^^^^^^^^^^^^^^^^^^^

Repeat the same workflow for constant-radius blends and 45° chamfers on
bricks. Run each ``measure`` command under CST Python and the other
commands in the gprMax environment. The second series uses the installed
``edge_ids.csv`` to pick faces on the rounded or chamfered brick.

.. code-block:: console

   python testing/other_codes/cst/geometry/edge_picks.py prepare edges
   python testing/other_codes/cst/geometry/edge_picks.py measure edges
   python testing/other_codes/cst/geometry/edge_picks.py collate edges --output edges/edge_ids.csv
   diff gprMax/toolboxes/cst/edge_ids.csv edges/edge_ids.csv
   python testing/other_codes/cst/geometry/edge_picks.py prepare edits --edits
   python testing/other_codes/cst/geometry/edge_picks.py measure edits
   python testing/other_codes/cst/geometry/edge_picks.py collate edits --output edits/edge_edit_ids.csv
   diff gprMax/toolboxes/cst/edge_edit_ids.csv edits/edge_edit_ids.csv

Three sets of 1,212 models test the selection order, dimensions, edge
treatment and radius. The 618 distinct configurations agreed across all
149,496 face, edge and vertex queries. The second series offsets each
face in both directions after a single edge treatment. It distinguishes
direct edits, local edits and local edits that refit an adjacent blend.

Repeat ``prepare`` with ``--mirrored`` to reflect the brick before
filleting or chamfering it. For ``--edits``, use
``--mirror-after`` to reflect the result before offsetting a face, or
combine the flags to reflect at both stages. The order of the two
reflections determines the pick IDs of a subsequent local edit.
The measure and collate commands use the transformations recorded
by prepare.

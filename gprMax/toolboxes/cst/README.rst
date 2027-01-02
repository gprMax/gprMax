Run a CST project with DGTD
===========================

gprMax provides an independent interoperability toolbox for supported
CST Studio Suite project files. You can build a model in CST and reopen
it there to inspect the results. gprMax's DGTD solver performs the entire
simulation on a CPU or a supported NVIDIA GPU.

gprMax is independently developed and is neither affiliated with nor
endorsed by Dassault Systèmes. CST and CST Studio Suite are trademarks
of Dassault Systèmes or its subsidiaries. You are responsible for
complying with the software licence agreements that apply to you.

1. In CST, create a self-contained 3D **HF Frequency Domain** project
   with a tetrahedral mesh. Define the geometry, materials, boundaries
   and frequency band.
2. Set up the excitation and add the field monitors you need. You can
   use a plane wave, waveguide ports or lumped ports (called discrete
   ports in CST).
3. Save the project as a ``.cst`` file and close CST. Keep your own file
   name. The examples below use ``antenna.cst``.
4. Install ``gprMax[cst]`` for CAD import and DGTD meshing.
   From the project directory, run the following command, replacing
   ``antenna.cst`` with your file name.

   .. code-block:: console

      python -m gprMax.toolboxes.cst antenna.cst

   gprMax runs the simulation with DGTD and exports the results using
   CST's folder convention. For ``antenna.cst``, it creates an ``antenna/``
   folder beside the project file.

5. When the run finishes, reopen the same ``.cst`` file in CST. The
   exported results appear in the navigation tree. If you chose to save
   a numbered copy, open the file named at the end of the run instead.

For CAD inspection alone, install ``gprMax[cad]`` and run
``python -m gprMax.toolboxes.cst antenna.cst --geometry-only``.
The reader uses Open CASCADE directly. It can rebuild solids, resolve
overlaps and export STEP without loading Gmsh or starting CST.
DGTD uses the same CAD geometry for every imported body, including
bricks, spheres and hollow cylinders. A sheet port defines a terminal
on the mesh and leaves the material in the gap unchanged.
See `Inspect geometry before meshing`_ for folder and comparison commands.

.. important::

   You still need a valid CST front-end licence to create or open projects
   and view results in CST. **We do not guarantee agreement between CST
   and DGTD results.**

Preview the model or use a GPU
------------------------------

The command above runs on the CPU. To check the imported model and DGTD
settings without starting the solver, use ``--inspect``.

.. code-block:: console

   python -m gprMax.toolboxes.cst antenna.cst --inspect

To run on the first CUDA device, use ``--gpu 0``.

.. code-block:: console

   python -m gprMax.toolboxes.cst antenna.cst --gpu 0

In Python, use ``run_project("antenna.cst", gpu=0)``. On Windows, if CUDA
cannot find ``cl.exe``, run the command in Visual Studio Developer
PowerShell with your gprMax environment active.

Where to find the results
-------------------------

The command prints the project path when the run finishes. In Python,
``run_project`` returns this path. For ``antenna.cst``, the toolbox writes
two subfolders under ``antenna/``.

* ``Result/`` contains the files that CST reads.
* ``DGTD/`` contains the solver files and ``convergence.json`` for
  each transient. A multiport sweep has one subfolder per excitation.

If either subfolder already exists, the toolbox asks before meshing.
Enter ``1``, ``2`` or ``3`` and press Enter.

.. code-block:: text

   Results destination already in use for antenna.cst
     1. Overwrite Result and DGTD in antenna
     2. Save as antenna_1.cst with results in antenna_1
     3. Exit without making changes
   Choose 1, 2 or 3:

* **1** replaces ``Result/`` and ``DGTD/`` after all selected excitations
  and exports succeed. Close the project in CST first. The project file
  and other folders stay unchanged. With ``--modes-only``, the preview
  replaces any previous transient results.
* **2** keeps the previous run. The toolbox shows the first free name
  starting at ``_1``, skipping each number where either the project file
  or the matching folder already exists. Open the new ``.cst`` file in CST.
* **3** exits before the solver starts and leaves the files unchanged.
  Closing the input stream also cancels the run.

Use ``--output trial.cst`` or ``target="trial.cst"`` to choose a separate
project name. If that file belongs to a different model, choose 2 or 3.

For unattended runs, ``--overwrite`` skips the prompt and replaces the
input project's results. In Python, ``run_project`` asks by default and
returns ``None`` on cancellation. Pass ``overwrite=True`` to replace
results or ``overwrite=False`` to choose a numbered copy automatically.
When exporting saved solver data, ``publish(..., overwrite=True)``
replaces only ``Result/``.

Inspect geometry before meshing
-------------------------------

Use ``python -m pip install "gprMax[cst]"`` for a packaged installation.
For geometry inspection alone, ``gprMax[cad]`` supplies the OpenCASCADE
binding. The ``cst`` extra also installs Gmsh on supported platforms.
Replaying a saved project needs no CST installation or vendor Python API.
From a gprMax checkout, run the following commands.

.. code-block:: console

   python -m pip install -e ".[cst]"
   python -m gprMax.toolboxes.cst model.cst --geometry-only --resolved
   python -m gprMax.toolboxes.cst model.cst --geometry-only --probe 0.001 0.002 0.003
   python -m gprMax.toolboxes.cst model.cst --geometry-only --export-step design.step
   python -m gprMax.toolboxes.cst model.cst --geometry-only --resolved --export-step regions.step
   python -m gprMax.toolboxes.cst model.cst --geometry-only --compare-mesh model/Result

These commands read the saved model without launching CST, running VBA,
writing results or starting the solver. Use global **metres** for each
``--probe X Y Z``. Repeat the option for more points. Probe inside a region
to distinguish adjacent volumes. A probe on a sheet tests the sheet itself.
The JSON output includes the operation counts, final names and materials,
world bounds, volume in m³, mesh priority order, and intersecting pairs.
``--resolved`` adds the area and volume of each surviving material region
after overlap resolution. Use ``--inspect`` for the additional solver checks.
With ``--export-step`` you also get a STEP model and a matching
``.materials.json`` file containing that selection of bodies. Both names
must be unused.

For a collection of projects, pass the directory instead of a file.
This inspects each saved project in the directory and its subdirectories.

.. code-block:: console

   python -m gprMax.toolboxes.cst "my projects" --geometry-only --resolved > geometry.json

The report groups projects by relative path. The command continues after
an import error and returns a nonzero exit code if any project fails or
its body names disagree with the saved list. Check each ``error`` field
and ``saved_body_check``, including any unapplied lofts. Successful
replay alone does not establish agreement with CST. For a dimension and
material check, compare individual projects with independent exports
as described below. To export and compare many trusted projects in
one batch, see ``testing/other_codes/cst/geometry/README.rst``.

If you have already meshed the project in CST, ``--compare-mesh``
reads ``model.gex`` and the binary ``3d.slim`` mesh in the CST
``Result`` directory. It compares the owning solid at each tetrahedron
centre and each uniquely labelled wall triangle centre. A flat triangle
across a bore can have its centre in air. When all three corners lie on
the same curved CAD face, the checker looks for a unique projection of
the centre onto the face. It checks ownership at the projected point,
independently of the label. The report includes the projection count,
largest displacement and original linear mismatch count when applicable.
Each category gives up to three mismatching coordinates in metres.
An excluded metal can have boundary triangles without any interior
tetrahedra.

.. code-block:: python

   from gprMax.toolboxes.cst import compare_mesh, read_geometry

   model = read_geometry("model.cst")
   for name, solid in model.solids.items():
       print(name, solid.material, solid.lo, solid.hi, solid.volume)
   print(model.material_at((0.001, 0.002, 0.003)))
   points = [(0.001, 0.002, 0.003), (0.0012, 0.002, 0.003)]
   print(model.owners_at(points), model.materials_at(points))
   print(compare_mesh(model, "model/Result"))  # Requires a saved CST tetrahedral mesh
   print(model.overlaps)
   print(model.saved_body_check)
   print(model.wires)
   regions = model.resolved_solids()
   design, assignments = model.write_step("design.step")
   partition, active_regions = model.write_step("regions.step", resolved=True)

``solids`` contains the surviving design objects. It retains the original
shape and material of each object involved in a remaining overlap.
``resolved_solids()`` cuts each lower-priority body with all its higher
owners in one operation. This accounts for three-way intersections without
subtracting a common region twice. A fully covered object disappears from
the returned dictionary. A disabled object remains in ``solids`` with
``active=False`` and is excluded from the simulation. Copies inherit the
simulation flag at the time of the transform. Outside the solids,
``material_at`` returns ``Vacuum``, ``PEC``, ``PMC`` or ``Background`` for
a background with other constitutive properties.

Geometry inspection can also read supported history from projects with
another solver or unsupported excitation settings. Check ``material_issues``
for electrical properties that DGTD cannot reproduce. An inspectable
model may still need changes to run with DGTD.

Using the CAD assembly
^^^^^^^^^^^^^^^^^^^^^^

Read the project with ``read_geometry`` to reuse its active material
regions. The following example inspects the parts and samples them at a
spacing of 0.25 mm.

.. code-block:: python

   from gprMax.toolboxes.cst import read_geometry

   project = read_geometry("antenna.cst")
   assembly = project.as_assembly()
   print(assembly.inspect())
   print(project.material_issues)
   voxels = assembly.voxelize(0.00025)
   print(voxels.origin, voxels.materials)

``project.voxelize(resolution)`` performs the same operations in one
call. Both paths resolve overlaps before sampling. The material names
come from CST. Use ``assembly.assigned(...)`` to map the named parts to
material identifiers in another scene. A voxel grid contains the geometry,
without CST sources or solver settings.

For a saved ``STEP.Read`` operation, the reader uses the corresponding
embedded STEP file and the working frame recorded in the history. It
does not follow external paths stored in the project. Where the history
leaves a material unresolved, the geometry remains available for
inspection and ``material_issues`` describes the missing assignment.
Resolve those materials before simulation. For a final STEP export, pass
both ``step`` and ``step_materials`` to ``read_geometry`` or ``read_project``.

Construction history
^^^^^^^^^^^^^^^^^^^^

The reader prefers ``Model/3D/ModelHistory.json``. It can also read
captioned steps in an older ``Model/3D/Model.mod`` history, including its
project units and frequency expressions. These projects need either
``Model/Parameters.json`` or an empty ``Model/3D/Model.par``. Resave in
CST if parameters are stored only in a nonempty legacy parameter file.

The reader evaluates saved parameters, scalar arithmetic, common maths
functions, bounded loops, simple string concatenation and conditional
blocks. A sketch can read a local table of coordinates. Use ``Dim``,
``Array``, ``ReDim Preserve``, ``LBound`` and ``UBound`` with integer
indices. ``For Each`` accepts one-dimensional local arrays. Array
allocation and loop execution are bounded per history entry.
Each modelling step sees the objects and selections
created by preceding steps. It keeps curve points and relative line
segments in their recorded order. The reader does not execute arbitrary
macros, launch external CAD programs or fetch linked files.

* Build bricks, rectangular sheets, circular and elliptical cylinders,
  tubes, cones, truncated spheres and tori. A positive segment count
  creates the specified facets on supported round primitives.
* Place objects in global or local working coordinate systems (WCS).
  Move, rotate, store and restore frames. Align them to picked points,
  edges or faces. Translate, rotate, mirror, scale, apply a matrix and
  create repeated copies. Align groups of solids to supported planar
  faces or rotate them about a picked face by a specified or measured
  angle. A solid's attached coordinate system is available as
  ``solid.frame``, with a global origin in metres and basis vectors in
  columns. CST's three angle values form a rotation
  vector in degrees. The direction gives the axis and the length gives
  the angle. For an individual solid, ``ShapeCenter`` uses the centre
  of its global bounding box. In a rotated WCS, ``CommonCenter`` uses
  the bounding box parallel to the working axes. CST rejects
  ``CommonCenter`` on a mixed selection.
  A nonuniform stretch or shear preserves the plane of a polygonal
  face and the end caps of tubes, including their inner loops.
  A later extrusion follows the transformed face normal.
* Save an independent placement frame with ``Anchorpoint.Store``, update
  it with ``UpdateToCurrentWCS`` and return to it with ``Restore``. In
  ``Anchorpoint.Define`` the optional flag after the name selects local
  coordinates when true. The next nine values specify the origin,
  normal and u direction. The default is global. Anchor points can be
  transformed, copied, renamed and organised into folders. Look up
  ``project.anchor_points[name]`` for the resulting global origin in
  metres and the u, v and w directions as columns of the basis.
  To build more geometry on that workplane, use
  ``plane = g.CADGeometry.WCS.from_frame(project.anchor_points[name])``
  and pass ``wcs=plane`` to ``g.CADGeometry.polygon``, ``.box`` or
  ``.cylinder``. These are ordinary Python calls with lengths in metres.
* Align a WCS with a curved face at the point nearest its current
  origin. A planar face uses its area centroid. On a curved edge
  ``Edge`` takes a tangent while ``EdgeCenter`` also uses the local
  normal of an adjacent face. Select an edge and a face explicitly
  with ``EdgeAndFace`` to choose which surface supplies the normal.
  ``RotationEdge`` requires a straight line.
* Select the connected faces of a part, a rim on a chosen face or
  a chain of free sheet edges. Move a directed edge in the plane of
  a picked face. Reversing its direction reverses the offset. The
  membership of a chain follows its topology. A sequence of later
  edits that relies on the selection order after several cuts can
  need explicit picks or a final STEP export.
* Join line, arc, rectangle, circle, ellipse, polygon, spline and analytical
  curve items in a curve folder. Copy picked solid edges to a curve,
  round or chamfer the corners of straight segments and draw traces with
  a specified width, signed thickness, join style and optional rounded
  ends. A zero-thickness trace becomes a sheet.
* Split two items in the same curve folder with ``TrimCurves.Trim``.
  ``DeleteEdges1`` and ``DeleteEdges2`` list the segment IDs to discard
  after the split. Surviving segments keep their pick IDs. For example,
  trimming a circle with a line can leave an arc and a chord that
  ``ExtrudeCurve`` follows as a closed contour. The parameter seam of
  the circle does not introduce a third edge.
* Project sketch items onto a planar or cylindrical face with
  ``Projection.Project``. A projected polygon can reverse direction,
  changing the side on which a positive thickness builds a new solid.
  With ``EmbedInTarget`` enabled, the target keeps its material and a
  closed outline cuts out a new face. The source curves stay in their
  original positions unless ``DeleteCurve`` is enabled. Reversing the
  sketch can exchange the new and retained face IDs. Use coordinate
  picks on projected polygons with more than ten sides and on curved
  targets where a fitted surface can introduce extra edges at its seams.
* Create a sheet, extrude a point list, picked face or closed contour,
  revolve a profile, sweep along a path or loft between sections.
  Taper offsets straight and curved edges along their normals. A positive
  taper widens the exterior and narrows holes for either sign of height.
  In a picked extrusion, twist rotates the whole section, including
  off-centre cut-outs, about the face centroid. Twisted profiles and continuous helical revolutions
  use interpolated sections. Analytical curves and faces are sampled
  adaptively. The approximations in a CST export and the importer can
  differ even for the same equation. Check curved features against STEP
  if their placement is critical.
* Sweep a planar section along lines, arcs, splines, analytical paths
  and tangent joins. A sketch partway along a smooth path fixes the
  section there. The importer measures taper and twist by distance along
  the guide in both directions from that reference. With
  ``ProjectProfileToPathAdvanced`` it rotates the sketch about its centre
  before locating the crossing. An unprojected oblique sketch keeps its
  starting plane. The far end is cut perpendicular to the guide.
  On an inclined straight line the taper depends on the direction of
  each side. Twisted sides and inclined circular profiles use fitted
  curves. Check tight bends, oblique end cuts and self-intersections
  against a final export.
* For a sharp corner in a polyline the adjacent runs meet on the angle
  bisector. The twist rate includes the extensions used to mitre the
  preceding bend. Combining twist with taper at a sharp corner, placing
  a displaced sketch across a corner or applying a taper that collapses
  a side can require a final STEP export.
* With ``SetSimplifyActive`` enabled, a point-list extrusion or rotation
  can replace short chords with circular arcs. The arc angle is in
  degrees and the radius tolerance is a percentage. A complete circle
  can also qualify when the required number of chords meet the radius
  tolerance at their midpoints. Check the fit against STEP for noisy
  data, especially near a tangent or the specified tolerance.
* For helical rotation, ``RadiusRatio`` controls radial travel and
  ``Height`` controls axial travel. A picked section uses the centre of
  its parent's bounding box. Off-centre holes follow the same path
  as the outer loop. The picked axis is projected into the section
  plane. ``NSteps`` specifies the number of facets per turn. Enabling
  ``SegmentedProfile`` on a faceted rotation divides side panels into
  triangles and locates the section by its average vertex. CST does
  not support faceted rotation of a perforated face.
* Loft two picked faces with a specified tangency, or connect two closed
  curve profiles using a guide path. For a guided loft the path must
  cross each profile plane once. The direction and length of the
  crossing segment determine the tangent at each end. A smooth loft
  between picked faces uses the normal to each face and the distance
  between corresponding points along the two rims.
* Create curve wires and spline, JEDEC4 and JEDEC5 bond wires. A solid
  wire model sweeps a circular section along the path. Natural ends
  stop perpendicular to the path, rounded ends use hemispheres and
  extended bond wires are trimmed at the two contact planes. For a
  curve wire the extended end depends on the last slope in the active
  working plane. Check this end carefully when the path rises away
  from the contact. CST can keep just the cap.
* Translate, mirror, rotate or scale a wire alone or together with
  solids and curves. A mixed selection uses global names such as
  ``wire$link``, ``curveitem$sketch:rim`` and ``solid$part:pad``. For a
  wire, the first scale factor applies to the whole path and radius.
  The pivot for a solid wire includes the swept section in the active
  frame. Spline bounds can differ slightly between modelling kernels.
  In a test with an 8 mm span the pivot differed by 22 micrometres.
* Keep auxiliary ``Face`` objects from picked surfaces, covered loops
  or extrusions in ``model.construction_faces``. Each entry is CAD
  geometry in metres. These surfaces have no material assignment and
  stay out of the simulation and whole-model STEP export. Offsets on
  picked faces follow the individual outward normals.
* Bend a stack of named layers with ``Bending.FlexBend``. The active WCS
  defines the plane of the flat board. The bend runs along positive u
  about an axis parallel to v. ``Centralized`` extends it to both sides of
  the origin. Give a signed angle or a positive radius. ``ULength`` limits
  the curved section and the ends stay tangent to it. Holes, slots and
  copper traces follow the same bend as the substrate.
* Apply ``Bending.Bend`` to sheets or layers touching a complete cylindrical
  face. ``FlexBending`` stretches the outer layers so their boundaries stay
  aligned. Turning it off preserves each layer's inner arc length.
  ``Bending.Wrap`` supports tangent sheets and sketch curves with an
  aligned WCS. It follows the short chords used by CST to measure
  distances and projects back onto the cylinder. This spacing was
  calibrated for CST 2024.5. On a 12 mm radius, 2 m long cylinder, a
  fitted midpoint differed from the CST pick by 5.3 micrometres.
  Check critical wrap dimensions against the final export.
  For a skewed and displaced wrap, bends over several faces,
  branching boards that require connectivity detection, material folders
  or a self-intersection, inspect the final assembly in CST and use STEP.
* Slice or split shapes, create sheets from faces, thicken sheets, shell
  solids, fillet or chamfer selected edges and move, offset, resize or
  remove supported faces. Fill the unoccupied part of a domain with
  ``Solid.FillUpSpaceAdvanced``. A solid's ``use_for_bounds`` flag determines
  whether it contributes to the extent of that domain. The separate
  ``active`` flag controls its participation in the simulation.
  Keep parts separate with ``Insert`` or ``Imprint`` when they need
  distinct material assignments.
  ``SliceShape`` keeps the positive W half under the existing name.
  Disconnected pieces on the same side form a single named body.
  ``SplitShape`` assigns separate names to disconnected volumes.
* Copying the complete boundary of a volume with ``CreateShapeFromFaces``
  creates another volume. A partial selection can be a sheet with
  several faces. Copies from a single body retain their original face,
  edge and vertex numbers. When several bodies supply the faces, each
  reserves its full range of numbers in selection order.
  Thickening follows local face normals, closes the free
  edges and intersects offset faces at creases. ``Outside``, ``Inside``
  and ``Centered`` use the orientation of the selected sheet, including
  any reversal. A thickened rectangular sheet has new pick numbers
  in the frame of the wall. A blended brick can retain the supporting planes of
  tangent fillets even after its source is deleted.
* Apply ``LocalModification`` plane and point distance constraints to
  selected flat faces. For a plane distance, CST moves the reference
  point to the requested signed coordinate on the chosen WCS axis
  (X/U, Y/V or Z/W). Each face moves by the normal component of this
  displacement. A point distance is signed along the outward normal
  from a base point. ``SetBasePoint`` with a true first argument uses
  the last picked point. With false it uses the supplied coordinates
  in the active frame. Removing a constraint leaves the face in place.
* With ``EnableInvertedFaceRemoval "True"``, an offset can eliminate
  a bevel on a convex polyhedron or move a straight-sided boss or
  pocket flush with its surrounding plane. The importer reconnects
  the remaining faces and rejects an edit that would erase the whole
  brick. More complex changes to curved or concave faces depend on
  the CAD kernel.
* Move a cylinder wall relative to its bore or caps, resize a round
  face, or offset a supporting plane of a filleted brick. On supported
  blends ``SetConsiderBlends "True"`` refits the fillet to the moved
  plane. The default can leave a step at the tangent edge.
* Open a solid with ``Solid.UnhookSelectedFaces`` or
  ``Solid.DeleteFacesForSelectedEdge``. The remaining sheet keeps its
  material. Reverse individual faces, split a free edge at an interior
  point or fill a planar opening with ``Solid.CoverSelectedEdges``.
  For two boundary edges, the reader also supports skinning, an
  unconstrained loft and sweeping the first edge along a connected
  second edge. A closed shell becomes a volume again. A sheet left
  open needs a wall material for a DGTD solve.

CST topology IDs can change after a cut or a curve edit. The reader tracks
primitive IDs and identifiable descendants. The brick Boolean and
drilling rules include new faces, edges, corners and rim start points.
After a circular imprint, a coincident end keeps its original rim
start point. A new perpendicular section starts on the opposite side.
The same rule applies to a band imprinted on the side of a cylinder.
For a tilted drill, the two ends of a major axis on the elliptical cut
can exchange roles as the cutter turns about its own axis.

For constant-radius fillets and chamfers on an uncut brick, the
reader checks the incidence of vertices on faces and edges against
CST measurements. The measurements cover every choice of one, two or
three edges and some larger groups at 45°. For an angled chamfer,
the specified depth lies on the reference face. A true direction
switch transfers the depth to the other face. Use a common reference
face when cutting several edges together. A separate check covers offsets
after a single edge treatment. Direct ``Solid`` edits and
``LocalModification`` can assign different vertex IDs to the same shape.
The importer tracks reflections before and after the edge treatment.
The tables contain identifiers only. The CAD kernel builds and measures
each new shape. Check a long sequence of dependent edits with STEP.

For rectangular sheets, a Boolean between coplanar faces and a stamp
touching the boundary of a solid can assign different IDs to equivalent
edges. The importer checks the in-plane spans and the side from which
the tool meets the surface. Reflecting a stamp about its own centre
can change which face a subsequent numeric pick refers to.

A local mirror uses the working axes at the time of the operation.
After a Boolean union renumbers the faces, an ``EdgeCenter`` pick
retains its parent face preference when that face and edge still meet.

When a reference is missing, the reader can use the saved selection
geometry in ``Model/3D/Model.bwc``. It checks the history step, name,
entity type, numeric ID and rebuilt geometry. An edge or face needs a
unique boundary match. The reader can join portions of the same arc
split by a cylinder seam for this comparison. If a planar selection
spans adjacent coplanar faces, the reader can join them on a temporary
copy for profile construction or workplane alignment. It accepts only
a unique match to the full saved boundary, including holes. The source
body keeps its original faces and IDs.

Saved selections from
ACIS 23, 24 and 29 through 35 are recognised. These records are
optional and can be incomplete.
A missing or ambiguous reference reports the history step and object
where possible. When a disconnected solid is split, the saved vertex
sequence can identify which part keeps the original name and which
parts receive numbered suffixes. For a complex edit, a coordinate
pick on a unique face or edge can avoid a
version-specific ID. General CAD healing, arbitrary face constraints,
lofts between perforated faces and some compound sweeps require an
export of the final model.

When the saved solid lists in ``Model.fct`` and ``Model.alc`` agree, the
reader compares the names with the result of replay. The preview
contains boxes. It can identify split pieces when every box matches
exactly one piece. It cannot define a solid's detailed shape.
``model.saved_body_check`` reports missing and extra names. Either
discrepancy stops a solver import. CST sometimes saves ``Loft.CreateNew``
without creating the requested body. The reader lists omitted
perforated or high-tangency lofts under ``unapplied_lofts``. An empty
check dictionary means there was no compatible pair of lists.

Separate wires are available in ``model.wires``. Lengths, radii and
endpoints are in metres. Length is measured along the reconstructed
path, so CST's numerical estimate for a spline can differ slightly.
Each unconverted solid wire also appears in ``model.solids`` under
``Wires:name`` or ``Wires/folder:name``. Converting a wire creates a
named solid with the wire's material unless the conversion specifies
another material. ``KeepWire`` controls whether the wire survives.
DGTD requires a solid wire model for each active wire. A thin wire
with only a centreline can be inspected with ``read_geometry``.
``Wire.SetUseForSimulation`` controls the ``active`` flag.

Materials after an operation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Operation
     - Surviving objects
   * - ``Add(A, B)``, ``Intersect(A, B)``, ``Subtract(A, B)``
     - The result keeps A's name and material. B is consumed. An empty result removes A.
   * - ``Insert(A, B)``
     - A loses the common region. B survives with its own material.
   * - ``Imprint(A, B)``
     - The intersection subdivides the boundary of A. B remains intact. Both objects keep their material and extent.
   * - Transform
     - In-place movement preserves the material. Copies inherit it unless a new material is specified.
   * - New extrusion
     - The extrusion has its own material, with Vacuum as the default even when the selected face belongs to PEC.

A zero-thickness sheet can share a name with a volume after a Boolean.
The reader retains both portions. For example, subtracting a sheet may
create an internal cut without changing volume. Sheet area is counted
once in the CAD measurements. CST's ``Solid.GetArea`` counts both sides.

An imprint can change the faces available to later picks even when
neither area nor volume changes. For example, placing a smaller brick
on the top face of a larger one and calling ``Solid.Imprint`` with the
larger brick first creates a separate patch on its top. The patch can
then be picked and extruded. A sheet that crosses the entire top face
but ends halfway down the sides divides only the top. Two solids with
disjoint boundaries cannot imprint one another, even if one strictly
contains the other.

Material priority in the mesh
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The following rules were measured in **CST Studio Suite 2024.5, HF
Frequency Domain, tetrahedral mesh**. A Boolean changes the design before
these rules apply. Mesh priority acts on the remaining intersections.

* For volumes, PEC wins over lossy metal, including an opaque tabulated
  surface impedance (SIBC). Both win over a normal dielectric or Vacuum.
* With ``DefaultHF``, the lexically later fully qualified solid name won
  within each tested class. For example, ``part:rib2`` won over
  ``part:rib10``. Reversing the creation order or changing individual
  automesh priorities kept the same winner in the dielectric tests.
* With ``ElectricConductivity``, a higher conductivity wins among normal
  bulk materials. Equal ranks prefer the lexically earlier material name.
  The tested lossy metals were ordered by material name within their class.
* For coincident sheets, a lossy or resistive sheet won over a PEC sheet.
  A sheet can cover a volume boundary or cut through a dielectric. The
  part strictly buried within an excluded PEC or lossy-metal volume
  does not become an interior DGTD wall.

These rules are specific to the tested solver and mesh settings. In
particular, the general FIT time-domain priority dialog can describe a
different order. Check the reported ``priority_scheme`` and probe critical
intersections before relying on a model from another configuration.
Use a surface impedance on a wall or sheet. A finite-thickness volume
assigned the CST Ohmic Sheet type has no equivalent bulk law in DGTD.
The solver adapter warns when it represents such a volume by resistive
walls on the exterior.

Compare or substitute a final STEP model
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

To inspect the result of replay in a CAD viewer, call
``model.write_step("design.step")``. The companion
``design.materials.json`` records the material, simulation flag and
measurements for each body. The writer checks the exported names, bounds
and measurements by reading both files back. Use two unused paths.
With ``resolved=True``, the export only contains active regions that
survive priority resolution. These exports describe the importer output.
Use a separate export directly from CST as the independent reference.

Export **all** final shapes in global coordinates with STEP attributes
enabled. Each manifold body or sheet needs its CST name, such as
``part|body``. A flat export can contain several pieces for the same
object. The importer refuses missing names, ambiguous assemblies and
incomplete name-to-material mappings.

.. code-block:: console

   python -m gprMax.toolboxes.cst model.cst --geometry-only --compare-step final.step --compare-materials final.materials.json
   python -m gprMax.toolboxes.cst model.cst --geometry-only --step final.step --step-materials final.materials.json

The first command compares replay and STEP per body using bounds,
centroids, volumes, surface areas and counts of faces, edges and vertices.
Different counts can reveal a missing imprint even at identical volume.
Check them alongside the other measurements because a STEP exporter
may split a curved face at its seam. The optional ``--compare-materials``
map adds the expected material and any recorded CST measurements,
activity flags and material frames. It leaves the replayed model unchanged.
In Python, pass the map or its path as ``materials=`` to ``compare_step``.

To compare the occupied regions
as well, add ``--intersection-tolerance-m 0`` to that command or call
``compare_step(model, "final.step", intersection=True)``.
For two nearly coincident fitted surfaces, the CAD kernel may return a
spurious empty intersection. Compare the bounds, centroid and mass
measurements first. To repeat the intersection with an explicit extra
tolerance, pass ``intersection_tolerance=1e-7`` for 0.1 µm, for example.
The tolerance applies to this check alone and is included in the report.
Keep it below the scale of any feature you need to distinguish.

The second command substitutes the final STEP geometry. It still reads
the electrical materials and, for a solve, the solver declarations
from the CST project. The same pair of options is available for
``--inspect``, a solver run, and as ``step=`` and ``step_materials=`` on
the Python entry points.

CST's ``STEP.WriteAll`` can omit separate wires, including solid wire
models. The reader restores missing wires from construction history.
If that history requires unsupported operations, convert the wires to
named solids in CST and export again.

STEP does not contain the CST electrical laws. Supply a JSON object
keyed by final CST names. Each value can be a material name alone or a
record with independent measurements from CST.

.. code-block:: json

   {
     "part:body": {"material": "PEC", "volume_m3": 0.000006, "cst_area_m2": 0.003},
     "part:core": "FR4"
   }

``area_m2`` denotes single-sided CAD area. ``cst_area_m2`` uses CST's
two-sided convention. A measured field that differs by more than 0.2%
stops STEP substitution. A zero volume requires a sheet. Prefer measured
records, since a visually plausible STEP export can enclose the wrong
region. If every record has an ``active`` boolean, the reader takes
the final simulation selection from the map. Otherwise it reads the
recorded simulation switches from history. Provide the explicit final
selection when disabled objects were subsequently renamed or copied.
The importer's STEP export includes each attached coordinate system
in the companion JSON. The optional ``frame`` object has a three-element
``origin`` in metres and a 3 by 3 ``basis`` whose columns are the local
axis vectors in global coordinates. STEP itself stores the final shape
in global coordinates.
The scripts in ``testing/other_codes/cst/geometry`` generate
attributed exports and measured material maps and compare them with
the importer. Use only trusted project files with the CST export script.

Ports and excitations
---------------------

Set the frequency band, port modes, excitations and monitors in CST.
Check ``excitation_plan`` in the ``--inspect`` output before a long run.

* Select **All** to compute the full S-matrix. DGTD runs one simulation
  per port and mode. Selecting a subset gives the corresponding columns.
* Select a **simultaneous excitation** for an array. DGTD drives the
  selected ports together with the saved amplitudes and phases. The
  active S-parameter of each driven channel is its outgoing wave divided
  by its incident wave. Each selected combination needs one run.
  The main project contains the independent sweep if selected, or the
  first combination otherwise. Each additional case has its own project
  under ``DGTD/``, starting with ``combination_2.cst``.

The toolbox reads each waveguide port's mode count. DGTD tracks the modes
across the band and inserts frequency anchors by midpoint refinement.
The excitation pulse also contains frequencies outside the sweep.
If it spans a modal cutoff, DGTD may solve many additional port profiles
near that frequency. These extra solves leave the requested S-parameter
frequencies unchanged.
The mode viewer starts at the solved frequency nearest the CST display
frequency. DGTD uses the saved uniform sweep if it covers the band and
otherwise samples 51 frequencies. It includes any extra far-field monitor
frequencies in the modal calculation to measure port power there.

Reactive modal flux and coupling between nonorthogonal modes can occur
in both lossy and lossless guides. If an outgoing-to-incident amplitude
ratio lacks power-wave normalization at any frequency, the entire trace
appears under **1D Results → DGTD Modal Coefficients**. Its squared
magnitude generally differs from the power ratio. DGTD uses the full
complex power matrix to compute antenna gain and realized gain even
when the trace appears in this folder. Power-wave traces appear under
**S-Parameters** or **Active S-Parameters**.

A rectangular face port becomes a fitted current sheet with the picked
width. For a discrete line port or a lumped load, the initial radius is
one hundredth of the free-space wavelength at the upper band edge.
Contact dimensions and nearby terminals can reduce it. DGTD keeps the
radius fixed as the mesh changes. Check ``feeds`` in ``--inspect``
or ``feeds.json`` in the run directory for the dimensions in metres.

DGTD warns if a discrete port has fewer than ten polynomial intervals
per shortest material wavelength in the excited band. The check uses
the native FFT of the drive, which may extend beyond the CST sweep.
The toolbox still exports S-parameters, impedance and gain. Repeat the
run with a finer mesh to check how much the results change.

DGTD settings
-------------

DGTD reads the CST geometry, materials and boundaries. It builds its own
mesh and chooses its own time step, time limit and stopping criteria.
CST solver settings for these quantities have no effect.

.. list-table::
   :header-rows: 1
   :widths: 24 24 52

   * - Command line
     - Python
     - Default and choices
   * - ``--mesh``
     - ``mesh``
     - The default is ``coarse``. From coarsest to finest, the DGTD presets are
       ``extremely_coarse``, ``extra_coarse``, ``coarser``, ``coarse``, ``normal``,
       ``fine``, ``finer``, ``extra_fine`` and ``extremely_fine``.
       Both interfaces accept ``very_coarse`` and ``very_fine`` as aliases for
       ``extra_coarse`` and ``extra_fine``.
   * - ``--refinements``
     - ``refinements``
     - 0. Request 1 or 2 local refinement passes.
   * - ``--pml-db``
     - ``pml_db``
     - −120 dB target for reflection at normal incidence in vacuum.
   * - ``--duration-ns``
     - ``duration`` (s)
     - The longer of 20 reference pulse widths and 10 domain round trips.
   * - ``--energy-db``
     - ``energy_db``
     - −30 dB, or 0.001 of peak sampled energy.
   * - ``--dft-tolerance``
     - ``dft_tolerance``
     - Off (``None``). Set ``0.01`` to check for a maximum 1% change.
   * - ``--no-convergence``
     - ``energy_db=None``
     - Early stopping is enabled. This option runs the full time window.
   * - ``--gpu``
     - ``gpu``
     - CPU. Use ``0`` for the first CUDA device.
   * - ``--modes-only``
     - ``modes_only=True``
     - Off. Preview the waveguide modes without time stepping or refinement.

DGTD uses quadratic fields and automatic local feed sizing. With
refinement enabled, the terminal reports the decision for each pass,
the mesh size and the estimated work when a candidate mesh is available.
The same diagnostics appear in ``convergence.json``, together with
the final simulated time (``time_s``) and stopping reason (``reason``).

The outer PML is a quarter wavelength thick at the upper band edge. The
target sets its cubic conductivity profile. Actual reflection depends
on the mesh and incidence angle.

Time limit and convergence
^^^^^^^^^^^^^^^^^^^^^^^^^^

Read ``time_limit_s`` in ``--inspect`` for the maximum simulated time.
The ``automatic_limits`` section gives the two estimates in seconds.

* ``pulse_limit_s`` allows 20 widths of the reference bandpass pulse.
  One width is twice the delay to the pulse centre plus one sampling interval.
* ``domain_limit_s`` allows 10 round trips along the full domain diagonal,
  including the surrounding air and excluding the PML. The estimate uses
  the largest bulk refractive index in the model, including static Debye
  and Lorentz contributions. Symmetry cuts leave the estimate unchanged.

For a 2 to 3 GHz band the pulse limit is 74.424 ns. If one round trip
takes 1.6 ns, the pulse limit applies. If it takes 15 ns, the time limit
rises to 150 ns. An explicit duration overrides both estimates.

DGTD checks field energy every half period at the lower band edge,
rounded up to a whole number of steps. After the excitation decays,
the run stops when energy stays at least 30 dB below its sampled peak
for three consecutive checks. The progress bar shows energy and the pass
count. DGTD still computes the requested S-parameters and far fields.

Add ``--dft-tolerance 0.01`` to require and display a 1% limit on the
change in the complex spectra. For a single driven waveguide mode, the
reference amplitude for weak waves has a floor of −60 dB relative to the
incident wave at each frequency. This affects only the stopping test.

``ETA`` estimates wall time to convergence. ``window`` gives the time
remaining to the limit when an earlier stop is uncertain.

Example
-------

To use a finer mesh and one refinement pass on a separate project copy,
choose either the command line or Python.

.. code-block:: console

   python -m gprMax.toolboxes.cst antenna.cst --output trial.cst --mesh fine --refinements 1

.. code-block:: python

   from gprMax.toolboxes.cst import run_project

   run_project("antenna.cst", target="trial.cst", mesh="fine", refinements=1)

One-dimensional results in CST
------------------------------

Open **1D Results** in the project tree. The available curves depend on
the excitation and the monitors saved in the project.

* **Discrete ports.** For a single driven port, **Discrete Ports** shows
  peak voltages and currents for 1 W incident power. Positive current
  flows into the model. **Reference Impedance** shows the port resistance.
  **Input Impedance** shows the complex voltage-to-current ratio at the
  driven port. Simultaneous drives give active input impedances.
  An ideal voltage drive uses its specified voltage amplitude.
* **Waveguide ports.** Under **Port Information**, select the port and
  mode, for example ``2(3)`` for mode 3 of port 2. The imaginary part
  of **Gamma** gives the phase constant in rad/m. Its real part gives
  attenuation in Np/m. **Distance (-40 dB)** gives the distance in metres
  for the field amplitude to fall by a factor of 100 where attenuation
  is positive. **Effective Dielectric Constant** gives the squared
  effective index. **Wave Impedance** comes from the transverse fields.
  **Line Impedance** appears when DGTD also computes a terminal voltage.
* **Plane waves.** For each far-field monitor, **Power Scattered** uses
  the outward flux through the closed surface surrounding the scatterer,
  normalized to a peak incident field of 1 V/m. **Cross Sections → Total
  RCS [pw]** divides this power by the incident intensity to give the
  scattering cross section in square metres. **Radar Cross Section**
  contains the directional results. Absorption requires a separate
  loss calculation.

For a complete column of power-normalized S-parameters, **Balance**
shows the square root of the outgoing power fraction. **Power** shows
the outgoing power for a 1 W drive. **Efficiencies** shows radiation
and total efficiencies at far-field monitor frequencies when the
corresponding power references are available.

Far fields in CST
------------------

Open a monitor under **Farfields**. Change the theta and phi steps in
the plot settings to evaluate new directions from the saved complex
surface currents. CST adjusts each step to divide 180° evenly. The 5°
grid in the DGTD file does not limit the CST plot. Finer sampling changes
the plot resolution without changing the simulated fields.

For **co-polarization** and **cross-polarization**, select **Ludwig 3**
and linear polarization. Set the reference axes to match the antenna,
then select the co-polar or cross-polar component. Both components come
from the same complex vector field.

For a port-driven antenna, choose **Directivity**, **Gain** or
**Realized Gain**. Directivity normalizes the radiation pattern by
radiated power. Gain uses accepted power and therefore includes losses
in the antenna. Realized gain uses incident power and also accounts for
mismatch. Open **1D Results → Power** for the three
powers at the monitor frequencies, normalized to 1 W incident.
For an ideal voltage source, DGTD uses a 50 Ω reference. Gain requires
positive net accepted power. Realized gain requires a valid incident
wave. Plane-wave projects report radar cross section (RCS).

To check beam scanning, add a far-field monitor at each frequency of
interest in CST. Excite the input port alone and leave the output port
matched. One run gives the patterns for that drive. Compare the main
lobe direction at each frequency using the same angular cut, or use the
3D pattern if the peak can move out of the cut.

Supported inputs and limits
---------------------------

.. list-table::
   :header-rows: 1
   :widths: 17 43 40

   * - Feature
     - Supported
     - Unsupported
   * - Project
     - Saved parameters and supported modelling history for a 3D tetrahedral frequency-domain solve
     - Time-domain or hexahedral models, live sweeps, VBA execution and 2D models
   * - Geometry
     - Local frames, transforms, Boolean operations, primitive and swept solids, sheets, selected face edits and attributed STEP exports
     - Arbitrary CAD macros, unresolved topology IDs, unlabelled STEP and general assembly imports through this toolbox
   * - Materials
     - Vacuum, PEC, isotropic or diagonal media, density, conductivity, Debye, Lorentz or Drude electric dispersion and impedance walls
     - Rotated tensors, magnetic dispersion, rough and coated conductors
   * - Boundaries
     - Expanded open faces with uniform clearance in vacuum and selected modal symmetry planes
     - Periodic boundaries, asymmetric background spacing and Floquet ports
   * - Excitation
     - Matched waveguide ports, discrete edge and rectangular face ports, a single voltage drive, passive RLC loads or a linear plane wave
     - Mixed modal and discrete S-matrices, time-offset combinations, current ports, arbitrary circuits and automatic de-embedding
   * - Results
     - S-parameters and supported in-band frequency monitors for electric fields, magnetic fields and far fields
     - Time monitors and monitor subvolumes

Checking imported materials
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Open ``materials.json`` in each DGTD run directory to check the properties
used in the solve. Diagonal media use the global Cartesian axes in x, y, z
order. In CST 2024.5 HF frequency-domain tests, attaching a rotated
solid frame or specifying cylindrical or spherical coordinates left
the response consistent with the global diagonal. For these settings
``project.materials[name]["coordinates"]`` records the requested reference,
representation and applied axes. Local material coordinates require a
known HF frequency-domain project. Do not extend this interpretation to
low-frequency solvers.

The importer reads supported electric poles directly. For sampled
data, enter loss as a positive value in CST. Magnetic fits can use only
constant permeability and magnetic conductivity.

For fitted properties, ``electric_fit`` and ``magnetic_fit`` record the
frequency range in Hz and the largest errors over the samples used.
The importer rejects a passive fit if the relative complex error exceeds
2% or the scaled loss error exceeds 10% at any sample. The loss error is
the absolute difference in loss divided by the greater of the specified
loss and 1% of the magnitude of the complex property.

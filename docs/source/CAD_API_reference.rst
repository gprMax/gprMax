*****************
CAD API reference
*****************

Import the module with ``from gprMax import cad``. All coordinates,
distances and radii in the Python modelling API are in metres. Rotations
use degrees. Tessellation tolerances use radians. For a worked construction sequence, see :doc:`CAD_modelling`.

Bodies and profiles
===================

The following factories return a ``cad.CADGeometry``. Supply a scalar
``material_id`` for a solid or sheet. A 3D DGTD solid also accepts three
``material_ids`` for diagonal anisotropy in the global Cartesian axes.
Tools used only for cutting or construction need no material.

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - Call
     - Geometry
   * - ``cad.Box(p1, p2)``
     - Rectangular solid between opposite corners.
   * - ``cad.Cylinder(p1, p2, radius, inner_radius=0)``
     - Solid cylinder or tube between the two cap centres.
   * - ``cad.Disk(centre, radius, inner_radius=0)``
     - Circular or annular sheet in the xy or local uv plane.
   * - ``cad.Polygon(points, holes=())``
     - Planar sheet bounded by vertices or a sketch, with optional inner contours.
   * - ``cad.loft(profiles, ruled=False)``
     - Solid between two or more simple closed profiles.

The first four factories accept ``wcs=None``. All five accept
``material_id=None`` and ``material_ids=None``. Pass these options and the
optional arguments in the table by keyword.

Sketches and working coordinates
================================

Start a contour with ``cad.Sketch(start)`` and chain ``line_to(point)``,
``arc_to(via, point)`` or ``spline_to(points, interpolate=False)``.
``close(holes=(), wcs=None, material_id=None, material_ids=None)`` returns
a planar sheet. Each inner contour describes a hole.

``cad.WCS(origin=(0, 0, 0), normal=(0, 0, 1), u=None)`` defines a
right-handed working coordinate system. The unit vectors ``u``, ``v``
and ``w`` give its local axes in global coordinates. See :doc:`CAD_placement`.

.. list-table::
   :header-rows: 1
   :widths: 44 56

   * - Call
     - Result
   * - ``cad.WCS.from_points(origin, along_u, in_plane)``
     - Construct a frame from three non-collinear positions.
   * - ``cad.WCS.from_frame(frame)``
     - Read a right-handed frame with an origin and an orthonormal basis.
   * - ``frame.point(uvw)``, ``frame.vector(uvw)``
     - Convert a position or a displacement to global coordinates. A pair lies in the uv plane.
   * - ``frame.relative(xyz)``
     - Convert a global position to local coordinates.
   * - ``frame.moved(vector, local=True)``
     - Move the origin along local axes. Use ``local=False`` for a global displacement.
   * - ``frame.rotated(axis, angle)``
     - Rotate about ``"u"``, ``"v"``, ``"w"`` or a local vector.
   * - ``frame.place(body)``
     - Place a locally defined shape in the global frame.

Editing a body
==============

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - Method
     - Result
   * - ``extrude(vector, wcs=None)``
     - Sweep a planar sheet along a vector or along the frame normal by a scalar length.
   * - ``thicken(thickness, side="outside")``
     - Grow a wall along a surface normal, inwards or on both sides.
   * - ``revolve(origin, axis, angle=360)``
     - Rotate a sheet around the specified axis to enclose a volume.
   * - ``sweep(path, wcs=None)``
     - Carry a profile along a sketch or a sequence of points.
   * - ``add(other)``, ``subtract(other)``, ``intersect(other)``
     - Boolean union, difference and intersection.
   * - ``imprint(other)``
     - Split faces along the intersection with a tool.
   * - ``face_at(point, wcs=None, tolerance=1e-10)``, ``extremal_face(side)``
     - Select a face by an interior point or an axis and sign, such as ``"z+"``.
   * - ``workplane(u=None)``
     - Construct a frame on a planar face.
   * - ``fillet(edges, radius)``, ``chamfer(edges, distance, angle=45, reference=None)``
     - Round or bevel edges selected by points, ``"all"``, ``"x"``, ``"y"``, ``"z"`` or ``"vertical"``.
   * - ``shell(thickness, openings=None)``
     - Hollow a solid and optionally remove faces at the specified points.
   * - ``offset_faces(points, distance, remove_inverted=False)``
     - Move the chosen faces by a signed distance.
   * - ``remove_faces(points)``
     - Remove a feature and heal the neighbouring faces.
   * - ``bend(radius, interval=None, wcs=None)``
     - Bend a sheet, a layer or a straight rail of constant cross section along u about the local v axis.
   * - ``project_onto(face)``
     - Project edges onto a target face and return the resulting curves.
   * - ``assigned(material_id=None, material_ids=None)``
     - Return a copy with the specified material.

``extrude``, ``revolve`` and ``sweep`` accept a local ``wcs``.
These methods, ``thicken`` and ``boolean(operation, other)`` accept
``material_id`` or ``material_ids`` to override the original material.
Boolean operations are ``"add"``, ``"subtract"``, ``"intersect"`` and
``"imprint"``. Call ``parts()`` to iterate over separate solid and sheet
components of a mixed body.

``bounds`` and ``centroid`` are in metres, ``area`` is in m² and
``volume`` is in m³. ``contains(points, surface=False, tolerance=1e-10)``
classifies positions. ``tessellate(deflection=None, angle=0.14)`` returns
vertices and triangle indices. The tessellation angle is an OpenCASCADE
angular tolerance in radians. For interoperability, ``body.shape()``
returns an OpenCASCADE shape in millimetres and
``cad.CADGeometry.from_shape(shape)`` expects the same unit.

Assemblies and placement
========================

.. list-table::
   :header-rows: 1
   :widths: 43 57

   * - Call
     - Meaning
   * - ``cad.Assembly()``
     - Start a named collection of bodies.
   * - ``model.add(body, name=...)``
     - Append a body. Access it by name with ``model[name]``.
   * - ``model.add_marker(name, position, endpoint=None)``
     - Append a point or line reference. Use a source, receiver or port name.
   * - ``model.inspect()``
     - List component names, metadata and current bounds.
   * - ``model.assigned(materials, sheet_faces=None)``
     - Apply a dictionary or CSV table and optionally select sheet faces.
   * - ``model.assignments()``
     - Return the material ID and priority of each named occurrence.
   * - ``model.ordered_parts()``
     - Iterate over active material bodies in paint order.
   * - ``model.rotate(axis, angle, about="origin")``
     - Rotate a body or assembly around an axis. The pivot may be a point, ``"origin"`` or ``"bbox"``.
   * - ``model.rotate(angles=(rx, ry, rz), order="xyz")``
     - Rotate around fixed global axes in the specified order.
   * - ``model.translate(vector)``
     - Move the entire model by a displacement.
   * - ``model.voxelize(resolution, origin=None, shape=None, supersample=1)``
     - Return :doc:`volume labels and sheet faces <CAD_voxelization>`.
   * - ``model.show(ax=None, opacity=None)``
     - Return a Matplotlib 3D axis with equal length scales.

``add`` and ``add_marker`` modify the assembly in place. Placement
methods return a new object. For a point or line marker the position and
endpoint are given in global metres.

For a single body, ``translated(vector)``, ``rotated(axis, angle)``,
``mirrored(normal)`` and ``scaled(factors)`` accept ``wcs=None``.
The last three accept ``origin=(0, 0, 0)``. For a general affine map,
use ``transformed(matrix=None, origin=(0, 0, 0), translation=(0, 0, 0))``.
Apply the matrix about the origin, then add the translation.

``cad.save_preview(model, path, title="", detail="", camera=(1, -1.45, 1), opacity=None)``
saves a labelled view of a body or assembly and returns its path.
``camera`` points from the centre of the model towards the viewer.
Both ``show`` and ``save_preview`` take an optional dictionary of opacities
by part name. Values range from 0 (transparent) to 1 (opaque).
For example, ``opacity={"substrate": 0.4}`` reveals the conductors inside
the board. Point and line markers appear in red. These display options
leave the model and its material assignments unchanged. See the
:ref:`SIW antenna <dgtd-siw-slot>` for an example.

File exchange
=============

``cad.read_step(path, materials=None, sheet_faces=None)`` returns an
assembly. ``cad.read_brep(path)`` and ``cad.read_stl(path, unit="mm")``
return a body. Both bodies and assemblies provide ``write_step(path)``
and ``write_stl(path, unit="mm", deflection=None)``. A body also provides
``write_brep(path)``. See :doc:`CAD_exchange` for metadata and units.

Voxel arrays and STEP conversion
================================

``voxelize`` accepts a scalar or three cell spacings in metres.
Its ``Voxels`` result contains the following data.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Attribute or method
     - Meaning
   * - ``origin``, ``spacing``
     - Global lower corner and cell widths in metres, in xyz order.
   * - ``data``, ``materials``
     - Cell indices into a tuple of material keys. A value of ``-1`` denotes background.
   * - ``faces``
     - Sheet material indices keyed by ``(normal_axis, i, j, k)``.
   * - ``markers``
     - Named marker centres in global coordinates.
   * - ``show(ax=None)``
     - Draw the occupied cells and sheet faces.
   * - ``write_hdf5(path, material_database=None)``
     - Save volume labels and the grid origin. Sheets require direct scene placement.

Import the following functions from ``gprMax.cad.voxelization``.
The optional ``config`` argument takes a ``ConversionConfig``.

.. code-block:: python

   from gprMax.cad.voxelization import ConversionConfig, convert_step, load_markers

   settings = ConversionConfig(voxel_size=(70e-6,) * 3)
   result = convert_step("PROBE_FED.stp", "materials.csv", "output", settings)
   port = load_markers(result.markers_file)["port1"]
   print(result.origin, port.cad_position)

Run this fragment in the :doc:`patch example directory <CAD_examples>`.

.. list-table::
   :header-rows: 1
   :widths: 47 53

   * - Function
     - Result
   * - ``inspect_step(step_file, config=None)``
     - Read component records, including their names and geometry.
   * - ``write_material_template(step_file, csv_file, config=None, overwrite=False)``
     - Write a CSV assignment template and return its path.
   * - ``convert_step(step_file, materials_csv, output_dir, config=None, write_vtk=False)``
     - Return a ``ConversionResult``. Pass ``None`` for the CSV to start from part names.
   * - ``load_markers(path)``
     - Return a dictionary of ``CADMarker`` records keyed by name.
   * - ``translate_reference_geometry(source, destination, offset)``
     - Shift a VTK reference by a displacement in metres when deliberately relocating an import.

``ConversionResult`` records ``origin``, ``spacing``, ``shape`` and
``component_cell_counts``. Its file paths are ``geometry_file``,
``materials_file``, ``manifest_file``, ``markers_file``, ``vtk_file`` and
``reference_geometry_cad_file``. Optional paths are ``None`` when absent.
A ``CADMarker`` gives its ``cad_position``, ``cad_bounds`` and, for a
line, ``cad_endpoints``. The corresponding ``local_`` values are relative
to the lower corner of the voxel array.

.. list-table:: ConversionConfig defaults
   :header-rows: 1
   :widths: 35 26 39

   * - Argument
     - Default
     - Meaning
   * - ``voxel_size``
     - ``(0.001,) * 3``
     - Cell widths in metres.
   * - ``pad_cells``
     - ``2``
     - Empty cells on each side.
   * - ``supersample``
     - ``1``
     - Samples per axis in each cell.
   * - ``sweep_axis``
     - ``"auto"``
     - Shortest dimension, or specify x, y or z.
   * - ``merge_mode``
     - ``"priority"``
     - Overlap rule. Alternatives are ``"first_wins"`` and ``"last_wins"``.
   * - ``preserve_thin_features``
     - ``True``
     - Retain thin components missed by centre sampling.
   * - ``material_grouping``
     - ``"exact"``
     - Group repeated parts. Alternatives are ``"none"`` and ``"similar"``.
   * - ``grouping_relative_tolerance``
     - ``0.01``
     - Relative tolerance for similar parts.
   * - ``linear_deflection``
     - ``None``
     - One tenth of the smallest cell size unless explicitly set.
   * - ``angular_deflection``
     - ``0.1``
     - Angular tolerance in radians.
   * - ``relative_deflection``
     - ``False``
     - Scale the linear tolerance with edge length when enabled.
   * - ``rotate_deg``
     - ``(0, 0, 0)``
     - Angles about x, y and z in degrees.
   * - ``rotate_about``
     - ``"origin"``
     - Global origin or ``"bbox"`` for the assembly centre.
   * - ``rotate_order``
     - ``"xyz"``
     - Order of rotations about fixed axes.
   * - ``translation``
     - ``(0, 0, 0)``
     - Displacement in metres after rotation.

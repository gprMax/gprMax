***************************
Building solids and sheets
***************************

.. _dgtd-cad:

Constructing a part
===================

A ``cad.CADGeometry`` represents a solid or a sheet. Each operation returns
a new body. This makes it possible to keep a cutting tool, use it at
several positions and then discard it. Only the bodies you add to an
assembly or scene become part of the model.

The example cuts a circular hole in a 0.6 mm thick pentagonal plate.
``extrude`` takes a displacement vector in metres. The two cylinder
coordinates are its cap centres.

.. code-block:: python

   from gprMax import cad

   face = cad.Polygon([(0.002, 0.002, 0.005), (0.016, 0.002, 0.005),
                       (0.018, 0.010, 0.005), (0.016, 0.018, 0.005),
                       (0.002, 0.018, 0.005)], material_id="pec")
   blank = face.extrude((0, 0, 0.0006))
   tool = cad.Cylinder((0.010, 0.010, 0.004), (0.010, 0.010, 0.007), 0.001)
   plate = blank.subtract(tool)

``subtract`` removes the intersection with the tool. ``intersect``
keeps that intersection and ``add`` takes the union. Each result
inherits the material of the first body. ``blank.imprint(tool)``
partitions the surface while retaining the volume. To put a distinct
material inside the hole, add ``blank.intersect(tool)`` as a separate
body and assign its material.

Check ``plate.volume`` in m³, ``plate.area`` in m² and ``plate.bounds``
and ``plate.centroid`` in metres. ``plate.tessellate()`` produces display
triangles. The original boundary representation remains available for
subsequent operations.

.. figure:: ../../examples/cad/boolean_operations/boolean_operations.png
   :width: 82%
   :alt: A conducting plate with a raised circular boss, a bore and a rectangular slot.

   The :doc:`Boolean example <CAD_examples>` checks the remaining volume
   against the dimensions of the three tools.

.. _dgtd-sketch:

Sketching a profile
===================

A sketch starts at a point and follows straight segments, arcs or
splines. A pair of coordinates locates a point in the local uv plane.
Three coordinates specify a point in space. The following pad uses the
long arc of a circle with a 5 mm radius. Passing through the leftmost
point selects the longer arc. Closing the sketch adds the straight chord.

.. code-block:: python

   import math
   from gprMax import cad

   plane = cad.WCS((0.002, -0.003, 0)).rotated("w", 30)
   y = math.sqrt(0.005**2 - 0.001**2)
   arc = cad.Sketch((0.001, y)).arc_to((-0.005, 0), (0.001, -y))
   profile = arc.close(wcs=plane, material_id="substrate")
   blank = profile.extrude(0.0012, wcs=plane)
   pin = cad.Cylinder((-0.002, 0, -0.001), (-0.002, 0, 0.002),
                      0.001, wcs=plane, material_id="pec")
   pad = blank.subtract(pin)

The scalar extrusion runs along the normal of the working plane.
See :doc:`CAD_placement` for local axes and rotation order.

* ``line_to(end)`` adds a segment. ``arc_to(via, end)`` adds the circular
  arc through the intermediate point.
* ``spline_to(points)`` uses one or more control points followed by
  the endpoint. Consecutive quadratic spans meet halfway between
  adjacent interior control points. Set ``interpolate=True`` to pass
  through every supplied point.
* ``close(holes=())`` makes a sheet. Each hole can be another sketch
  or a loop of vertices. For a circular annulus, use ``cad.Disk`` with
  ``inner_radius``.
* Use an open path in ``profile.sweep(path)`` for a wire or a guide.
  The profile must already lie at the start of the path. A ``wcs``
  supplied to ``sweep`` places the path.
* ``profile.revolve(origin, axis, angle=90)`` sweeps a quarter turn.
  ``cad.loft(profiles, ruled=True)`` connects successive sections with
  straight generators. The :doc:`elbow and horn examples <CAD_examples>`
  illustrate these two operations.

Picking faces and edges
=======================

Choose a point in a face, away from shared edges and holes. The picked
sheet keeps the face's holes and material. Its working frame is centred
on the area centroid, with the w axis pointing out of the solid.

.. code-block:: python

   from gprMax import cad

   core = cad.Box((-0.012, -0.009, -0.0016), (0.012, 0.009, 0),
                  material_id="core")
   bottom = core.face_at((0, 0, -0.0016))
   ground = bottom.extrude(0.0004, wcs=bottom.workplane(), material_id="pec")

The ground plane extends 0.4 mm below the core. For a curved wall,
pick the lateral face of a cylinder and thicken it in the normal
direction. This gives a tube with a 3 mm inner radius.

.. code-block:: python

   rod = cad.Cylinder((0, 0, 0), (0, 0, 0.006), 0.003)
   surface = rod.face_at((0, 0.003, 0.002))
   tube = surface.thicken(0.00025, side="outside", material_id="pec")

To round an edge, specify a point on it or select a group of edges.
This block has four vertical edges. Each operation below starts from
the same block.

.. code-block:: python

   block = cad.Box((0, 0, 0), (0.010, 0.006, 0.004), material_id="pec")
   rounded = block.fillet("vertical", 0.001)
   bevel = block.chamfer((0.010, 0.003, 0.004), 0.001)
   top = (0.005, 0.003, 0.004)
   tray = block.shell(-0.0005, openings=top)
   taller = block.offset_faces(top, 0.001)

An inward shell has negative thickness. A positive face offset moves the
picked face outwards. If moving a face past a neighbouring feature would
reverse a face, ``remove_inverted=True`` requests removal of the inverted
feature. Check the resulting shape before meshing. ``remove_faces``
removes a selected feature by extending adjacent faces.

Bending a wire
==============

A wire with a circular cross section can start as a straight cylinder.
Place its axis along the working u direction. Bending maps a length
:math:`L` of the centreline to an arc with angle :math:`L/R` in
radians, where :math:`R` is the bend radius. The following wire makes
a half turn in the *xy* plane about the global z axis.

.. code-block:: python

   from math import pi

   radius = 0.015
   frame = cad.WCS(origin=(-radius, 0, 0), u=(0, 1, 0), normal=(1, 0, 0))
   end = pi * radius / 2
   wire = cad.Cylinder((-end, 0, 0), (end, 0, 0), 0.00125,
                       material_id="pec", wcs=frame)
   arc = wire.bend(radius, wcs=frame)

The local v axis runs along z. The centre of curvature lies one radius
from the working origin along the normal, at the global origin. To leave
straight leads, specify the two local u coordinates of the part to bend
with ``interval=(u0, u1)``. The leads follow the end tangents. Keep the
bent length shorter than a full turn and the radius clear of the wire.

The :ref:`loop antenna <dgtd-bent-loop>` uses nearly a full turn.
A box cuts the two ends parallel to one another for the feed.

Named assemblies
================

An assembly keeps the components separate. Use a unique name for each
occurrence, even for two copies of the same part. ``Assembly.add``
modifies the assembly. Transforming the assembly returns a new one.

.. code-block:: python

   model = cad.Assembly()
   model.add(core, name="substrate")
   model.add(ground, name="ground")
   model.add_marker("port1", (0, 0, -0.0016), (0, 0, 0))
   print(model["ground"].bounds)
   print(model.inspect())

The marker records a line. Define the electrical port separately.
Use :doc:`CAD_exchange` to save or reload a named assembly and
:doc:`CAD_solvers` to attach it to a simulation.

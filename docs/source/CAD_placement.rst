***********************************
Coordinates, placement and rotation
***********************************

.. _cad-placement:

World coordinates
=================

The CAD model, the FDTD domain and the DGTD domain use the same Cartesian
coordinates in metres. If the CAD origin lies at the feed, the feed can
stay at ``(0, 0, 0)``. Choose two corners that enclose the antenna and
leave room for the surrounding medium and absorbing layers.

.. code-block:: python

   import gprMax as g

   lower = (-0.060, -0.040, -0.030)
   upper = ( 0.060,  0.040,  0.050)
   yee_domain = g.Domain(lower, upper)
   dg_domain = g.DGTDDomain(lower, upper)

Use just one of these domains in a standalone scene. The one-argument
forms ``g.Domain(size)`` and ``g.DGTDDomain(size)`` both place the lower
corner at zero. For a 2D problem, set one upper coordinate to ``float("inf")``.

A Yee grid with lower corner :math:`\mathbf{x}_0` and spacing
:math:`\Delta_i` places node :math:`n_i` at
:math:`x_i = x_{0,i} + n_i \Delta_i`. Cell centres lie another
:math:`\Delta_i/2` along each axis. The solver stores zero-based indices.
The lower corner can fall between multiples of the spacing. The model
extent is rounded to a whole number of cells along each finite axis.
A translation of the entire model, including the domain, preserves the
relative positions of the Yee samples. A translation of the antenna alone
generally changes the samples.

Moving a body or an assembly
=============================

``rotate`` follows the right-hand rule. A positive 90° rotation about z
maps the positive x direction onto the positive y direction. The rotation
in this example puts the centre of the pin at x = −4 mm and y = 5 mm.

.. code-block:: python

   from gprMax import cad

   pin = cad.Cylinder((0.005, 0, -0.004), (0.005, 0, 0.004), 0.001)
   placed = pin.rotate("z", 90).translate((-0.004, 0, 0))
   print(placed.centroid)

The original body is unchanged. On an assembly, a single transform
moves every occurrence and every marker together. Use ``about="bbox"``
to rotate about the centre of the complete bounding box, or supply an
explicit three-coordinate pivot in metres. The default pivot is the
world origin.

For three rotations, ``angles=(rx, ry, rz)`` always lists the x, y and z
angles, in degrees. ``order`` specifies which rotation acts first. Each
rotation uses a fixed global axis. For instance, the following calls rotate
about z first, then x, then y. The translation acts last.

.. code-block:: python

   placed = pin.rotate(angles=(30, 0, 90), order="zxy", about="bbox")
   placed = placed.translate((0.002, -0.003, 0.001))

The corresponding :doc:`command-line conversion <CAD_voxelization>`
uses ``--rotate 30 0 90 --rotate-order zxy --rotate-about bbox`` and
``--translate 0.002 -0.003 0.001``. Each STEP occurrence already includes
the placement stored in the file.

.. _dgtd-wcs:

Local working coordinates
=========================

A ``cad.WCS`` frame has an origin and three right-handed axes u, v and w.
Its normal fixes w. The projection of the specified u direction onto the
plane fixes u. The cross product of w and u gives v. Rotating the frame
uses its current local axes.

.. code-block:: python

   from gprMax import cad

   plane = cad.WCS(origin=(0.010, 0.010, 0.005))
   plane = plane.rotated("u", 20).rotated("w", -12)
   outline = [(-0.008, -0.003), (0.006, -0.003), (0.008, 0),
              (0.006, 0.003), (-0.008, 0.003)]
   face = cad.Polygon(outline, wcs=plane, material_id="pec")
   blank = face.extrude(0.0004, wcs=plane)
   slot = cad.Box((-0.005, -0.001, -0.001), (-0.002, 0.001, 0.001), wcs=plane)
   opposite = slot.mirrored((1, 0, 0), wcs=plane)
   plate = blank.subtract(slot).subtract(opposite)

The extrusion runs along w. The mirror plane passes through the working
origin and has its normal along u. The ``wcs`` argument applies to one
operation. To place a finished part built in local coordinates, call
``plane.place(part)`` once. A rotation leaves the Cartesian axes of
directional materials fixed in the global frame.

Use ``cad.WCS.from_points(origin, along_u, in_plane)`` when three reference
points are known. The first two define the positive u direction and the
third fixes the positive v side. A right-handed CST anchor frame can be
reused with ``cad.WCS.from_frame(project.anchor_points["fixture"])``.

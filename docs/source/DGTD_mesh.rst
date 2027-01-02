*********************************
Mesh generation and element order
*********************************

.. _dgtd-execution:

Choosing the mesh and field order
=================================

Choose the frequency band and preview the mesh before committing to
a long run. Inspect the smallest elements at feed gaps and sharp edges.
They can set the stable time step even when most of the domain is coarse.

.. _dgtd-first-mesh:

Mesh generation
---------------

After defining the geometry, materials, feed and monitors, add
``DGTDMesh`` to the region. It specifies how finely Gmsh should divide
the field volumes into tetrahedra. The faces follow material interfaces
and metal walls. The monopole uses the ``coarse`` preset, a 7 GHz design
frequency and 20 points per circle for results up to 6 GHz. For a new model,
start with ``normal`` and set ``max_frequency`` to cover the analysis band.
Higher frequencies and slower-wave materials have shorter wavelengths
and need smaller elements.

.. _dgtd-geometry-order:

Geometry and field order
^^^^^^^^^^^^^^^^^^^^^^^^

The mesh size controls the spacing of the corners. The **geometry order**
controls how the edges and faces between those corners fit the CAD. For
example, a linear element spans a circular wall with a chord. A quadratic
element places a third node on the arc and bends the edge through that
node. The **field order** controls how many values of each field component
the solver advances inside a tetrahedron.

For native solids and ``.geo`` models, ``geometry_order="auto"`` follows
the nominal ``field_order`` up to cubic in standalone domains and
Yee subgrids. The :ref:`joint refinement search <dgtd-hp>` preserves
this geometry order across trials. For example, a P2 reference with
a P4 ceiling still uses quadratic geometry.

.. list-table:: Automatic geometry order for generated meshes
   :header-rows: 1
   :widths: 20 26 27 27

   * - Field order
     - Geometry
     - Nodes per tetrahedron
     - Nodes per triangle
   * - P1
     - Linear
     - 4
     - 3
   * - P2
     - Quadratic
     - 10
     - 6
   * - P3 through P6
     - Cubic
     - 20
     - 10

To study field convergence on a fixed quadratic geometry, keep
``geometry_order=2`` and vary ``field_order``. The following choice
uses ten geometry nodes and twenty values per field component in each
tetrahedron.

.. code-block:: python

   region.add(g.DGTDMesh(max_frequency=7e9, geometry_order=2))
   region.add(g.DGTDSolver(field_order=3))

Gmsh sizes and optimises the corner mesh before placing the extra nodes
on the CAD. Straight elements retain the affine update. Curved elements
use the mapped volume and surface integrals and can require a shorter
time step. The coupling triangles on the six sides of a Yee subgrid
must stay affine. Check the mesh if a narrow gap or a tight bend produces
a folded tetrahedron. For generated meshes the mesher first tries to
restore a positive Jacobian with the boundary nodes fixed. A remaining
invalid element stops the build. Reduce the local size target or raise
``curvature_points`` to resolve the bend.

For a fixed ``.msh`` file, omit ``DGTDMesh``. The file determines the
geometry order at every field order. Each volume and its labelled surfaces
must use the same degree, and neighboring elements must share all nodes
along their common edges and faces. To require a particular file order,
use, for example, ``DGTDMesh(preset=None, geometry_order=2)``. A mismatch
raises an error. Use the original CAD to change the geometry order.

A narrow bend can limit the time step even when the corner mesh looks
regular. Check convergence with a smaller ``courant``. See the
:ref:`mapped element bounds <dgtd-curved-cfl>` for the calculation.

Preview and mesh data
^^^^^^^^^^^^^^^^^^^^^

Follow the :ref:`monopole mesh preview <dgtd-monopole-preview>` to
inspect a feed in ParaView or Gmsh before running a transient.

Both ``DGTDDomain`` and ``SubGridDGTD`` write a VTKHDF unstructured grid
in global metres with ``geometry_only=True``. To see a PEC object inside
a PEC enclosure, use **Threshold** on ``CellRole`` with both limits set
to **1**. This selects the physical surface triangles. A value of **0**
selects volume tetrahedra and **2** selects the outer computational
boundary, including the Yee coupling surface of a subgrid. The gprMax
ParaView macro hides **Outer boundary** by default. Use its eye icon to
show the enclosure separately.

The macro overlays **DGTD wireframe** on the visible materials. This
layer extracts every tetrahedral edge from the VTKHDF file, including
interior edges. Toggle its eye icon to hide the mesh, or select it and
adjust **Opacity** and **Line Width** in the display properties. The
initial opacity decreases for denser meshes.

Native geometry retains the distinction between the domain boundary
and explicitly modelled walls. Imported subgrids use the resolved
``yee`` boundary assignment. For standalone Gmsh imports the exporter
recognises a complete axis-aligned box by checking the area covered on
all six bounding planes. Other imported surfaces remain visible as
physical surfaces. A wall coincident with a box face cannot be
distinguished from that face by this geometric check.

``CellDimension`` selects tetrahedra (3) or all labelled triangles (2).
``Material`` indexes the resolved material or boundary names in
``material_ids``. ``TagID`` preserves the original physical groups through
``geometry_tag_ids`` and ``geometry_tag_names``. The gprMax ParaView macro
creates named filters for these arrays.

The VTKHDF preview retains all geometry nodes. Quadratic meshes use VTK
quadratic tetrahedra and triangles, and cubic meshes use VTK Lagrange
cells. In ParaView, increase **Nonlinear Subdivision Level** to display
finer subdivisions of curved faces.

The geometry-only MSH contains the physical device and can be reimported
with the same scale and origin. When a port uses a matched guide, the solver
adds the backing tetrahedra after reading this mesh. The HDF5 output includes
the device and all auxiliary guides in global metres. To plot the device, use
the first ``dgtd.attrs["physical_tetrahedra"]`` entries of ``dgtd/tet``.
To plot one guide, use the zero-based ``first_tetrahedron`` and ``tetrahedra``
attributes under ``dgtd/matched_guides/portN`` to slice the same array.
On each DGTD ``eigenmode_ports/portN`` group, the ``Termination`` attribute
is ``"Matched"`` for an auxiliary guide and ``"Domain boundary"`` for a
physical feed.

In the HDF5 group ``/dgtd``, the attributes ``order`` and
``geometry_order`` record the field and geometry degrees. The attribute
``curved_tetrahedra`` counts the cells that need the mapped update.
``vertices`` contains every geometry node. ``tet`` and ``tri`` always
index the corner nodes. To reconstruct a curved element use ``tet10`` and
``tri6`` for quadratic geometry or ``tet20`` and ``tri10`` for cubic
geometry. Each row gives the zero-based indices into ``vertices`` for
one cell. The dataset attribute ``barycentric_nodes`` gives the reference
coordinates in the same order as the columns.

.. _dgtd-mesh-presets:

Mesh sizing presets
^^^^^^^^^^^^^^^^^^^

The preset's **elements per wavelength** sets the target size within a
material. The **interface factor** reduces that size at walls and material
jumps. **Growth** controls how quickly sizes recover away from them.
**Points per circle** controls how finely the mesh follows curvature.
These are sizing targets. A narrow gap can force Gmsh to use smaller elements.

.. list-table:: Physics-controlled presets for the default P2 field
   :header-rows: 1
   :widths: 36 18 18 14 14

   * - Preset
     - Elements per wavelength
     - Interface factor
     - Growth
     - Points per circle
   * - ``extremely_coarse``
     - 2
     - 0.90
     - 1.85
     - 8
   * - ``extra_coarse``
     - 2.5
     - 0.85
     - 1.70
     - 10
   * - ``coarser``
     - 3
     - 0.80
     - 1.60
     - 12
   * - ``coarse``
     - 4
     - 0.70
     - 1.50
     - 16
   * - ``normal`` (default)
     - 5
     - 0.60
     - 1.40
     - 24
   * - ``fine``
     - 6.5
     - 0.55
     - 1.35
     - 28
   * - ``finer``
     - 8
     - 0.50
     - 1.30
     - 32
   * - ``extra_fine``
     - 10
     - 0.45
     - 1.25
     - 40
   * - ``extremely_fine``
     - 12
     - 0.40
     - 1.20
     - 48

``very_fine`` and ``very_coarse`` are aliases for the corresponding ``extra_``
presets. Override ``elements_per_wavelength``, ``interface_factor``, ``growth_rate``
or ``curvature_points`` separately. ``min_size``, ``max_size`` and ``boundary_size``
are in metres. The monopole retains the coarse preset's wavelength target
and requests 20 points per circle to resolve the feed. Set ``max_frequency``
to the highest frequency of interest. Omit ``DGTDMesh`` when importing a fixed
``.msh``.

In a lossy medium you can also set ``elements_per_attenuation_length``.
For example, a value of 4 targets four edges over the distance in which a
wave's amplitude falls to 1/e. The smaller of this target and the wavelength
target determines the bulk size before the other size limits apply.
The material sizing record includes ``attenuation_length_m`` and
``limiting_scale``. An undamped Lorentz pole in the design band makes a
wavelength target undefined for that material. Use a fixed ``.msh`` or
specify the mesh sizes in a ``.geo`` file with ``DGTDMesh(preset=None)``.

For a refinement study, replace the ``DGTDMesh`` declaration inside
``add_monopole(region)`` with the one below. It limits the target near
material jumps and walls to 1 mm while allowing the bulk target to
follow the local wavelength.

.. code-block:: python

   region.add(g.DGTDMesh(preset="fine", max_frequency=7e9, boundary_size=0.001))

Use :doc:`DGTD_refinement` for adaptive sizing and local polynomial orders.

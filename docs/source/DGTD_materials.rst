************************
Materials and dispersion
************************

Assign each bulk region a material ID. For an opaque conductor, see
:doc:`DGTD_boundaries`. In a coupled model the material at the interface
must also agree with the Yee grid, as described in :ref:`dgtd-layers`.

Bulk materials
==============

The first step is to define the materials used by the geometry. DGTD uses
the same ``g.Material`` command as Yee FDTD. Its ``id`` names a set of
electromagnetic properties. A geometry object refers to that name through
``material_id``. The :ref:`monopole <dgtd-antenna>` uses two built-in IDs, ``free_space`` for
the bore and surrounding air and ``pec`` for the conductors, so the
original script can use both names directly.

To fill the coax with a lossless dielectric of relative permittivity
2.1, insert this line in ``add_monopole(region)`` before the call to
``add_conductors(region)``.

.. code-block:: python

   region.add(g.Material(id="feed_fill", er=2.1, mr=1, se=0, sm=0))

Inside ``add_conductors``, replace the third ``cylinder`` call, which
defines the vacuum bore, with the line below. Keep the centre pin as
the fourth cylinder. Both the bore and pin start at the matched reference
plane, ``PORT_Z_MM``. Gmsh meshes the annulus between the pin and housing
and the solver assigns ``feed_fill`` to those tetrahedra.

.. code-block:: python

   cylinder(4.6, PORT_Z_MM, 0, "feed_fill")

The feed now has a lower wave speed and a different characteristic
impedance. The :ref:`monopole plots <dgtd-antenna>` use the original vacuum bore.
For a lossy dielectric, supply electric conductivity in S/m. For example,
a substrate might use
``g.Material(id="substrate", er=4.4, mr=1, se=0.005, sm=0)``.

In a ``Material`` declaration, ``er`` and ``mr`` are relative permittivity
and permeability. ``se`` and ``sm`` are electric and magnetic conductivity.
As in Yee FDTD, ``er`` and ``mr`` must each be finite and at least one.
For a bulk dielectric, use finite, nonnegative conductivities. Attach
poles to its material ID to model frequency dependence. In this Debye
example the real part of the relative permittivity approaches 2.2 at
high frequency and 3.4 at low frequency. The relaxation time is 40 ps.

.. code-block:: python

   region.add(g.Material(id="laminate_xy", er=2.2, mr=1, se=0.002, sm=0))
   region.add(g.AddDebyeDispersion(poles=1, er_delta=[1.2], tau=[40e-12],
                                   material_ids=["laminate_xy"]))
   region.add(g.Material(id="laminate_z", er=3.0, mr=1, se=0, sm=0))
   region.add(g.Box(p1=(0.011, 0.011, 0.021), p2=(0.021, 0.021, 0.022),
                    material_ids=["laminate_xy", "laminate_xy", "laminate_z"]))

The three entries in ``material_ids`` specify the diagonal material laws
along the global x, y and z axes. In this box the in-plane electric field
drives a Debye polarisation, and the normal electric field sees a constant
relative permittivity of 3.0. Use ``material_id="laminate_xy"`` for an
isotropic block with the same dispersive response along all axes. An
imported Gmsh volume accepts the same assignment, for example
``materials={"board": ("laminate_xy", "laminate_xy", "laminate_z")}``.
``AddLorentzDispersion`` and ``AddDrudeDispersion`` use the same material
IDs and pole parameters as in FDTD. The eigenmode port evaluates the
three material components at each mode-solve frequency.

To include conductor loss without resolving the skin depth,
assign a registered ``SurfaceImpedance`` ID to an opaque conductor.
This relates the tangential electric and magnetic fields at the metal
surface. Its response can vary with frequency. See :doc:`impedance_surfaces`
for the material parameters and fitting band.

For example, a copper plate elsewhere in an antenna model can use a surface
impedance fitted over the operating band. The following two declarations
define the law and assign it to the sheet that carries the current.

.. code-block:: python

   region.add(g.SurfaceImpedance(id="copper_wall", preset="copper",
                                 fit_frequency_range=(1e9, 10e9), fit_order=3))
   region.add(g.Plate(p1=(0.031, 0.032, 0.038), p2=(0.043, 0.040, 0.038),
                      material_id="copper_wall"))

.. _dgtd-subgrid-media:

Material interfaces and dispersive media
========================================

Conductivity, anisotropy and electric dispersion
------------------------------------------------

The DG volume accepts finite nonnegative ``se`` in S/m and ``sm`` in
Ω/m. To give a material a frequency-dependent permittivity, define
its high-frequency ``er`` and attach one or more Debye, Lorentz or
Drude poles. Assign one material ID for an isotropic medium or three
IDs in global x, y, z order for diagonal anisotropy.

In a 3D subgrid, give the z component a separate material ID to make
only the axial response dispersive. Here ``lower`` and ``upper`` are
opposite corners of an inclusion inside the subgrid.

.. code-block:: python

   region.add(g.Material(id="transverse", er=3, mr=1, se=0, sm=0))
   region.add(g.Material(id="axial", er=2.2, mr=1, se=0.005, sm=0))
   region.add(g.AddDebyeDispersion(poles=2, er_delta=[0.8, 0.4],
                                   tau=[40e-12, 100e-12], material_ids=["axial"]))
   region.add(g.Box(p1=lower, p2=upper,
                    material_ids=["transverse", "transverse", "axial"]))

For an imported physical group named ``dielectric``, pass
``materials={"dielectric": ("transverse", "transverse", "axial")}``
to ``GmshGeometry``. The :ref:`material argument tables <dgtd-args-material>`
list the pole parameters. A DG material can extend to a coupling face.

For a homogeneous conductive background, define the material on the
host and fill the subgrid with the same material ID. Insert any targets
after the background box. Keep the target surface clear of the coupling
faces. To add dispersion, attach poles to the host material before
using it on both grids. In this fragment the high-frequency relative
permittivity is 4 and the static value is 6.

.. code-block:: python

   scene.add(g.Material(id="soil", er=4, mr=1, se=0.05, sm=0))
   scene.add(g.AddDebyeDispersion(poles=2, er_delta=[1.2, 0.8],
                                  tau=[30e-12, 200e-12], material_ids=["soil"]))

Experimental support covers one family of Debye, Lorentz or Drude
electric poles per homogeneous background. The high-frequency permittivity,
permeability, conductivities and all pole parameters must agree across
every face. A scatterer wholly inside the DG volume can have a different
law. With a :ref:`stack of layers <dgtd-layers>`, match the full law
separately on each slab and keep host material averaging enabled.
For a dispersive background both ``"auto"`` and ``"none"`` retain geometric
Whitney coupling and advance polarisation on each shared electric edge.
The fitted spatial profiles exclude dispersive media, even when ``er``
and ``se`` coincide with a conductive calibration.

For the background assumptions used by the source and the observation
surface see :ref:`dgtd-scattered-plane-wave`.

.. _dgtd-layers:

Crossing an air–soil boundary with a DGTD subgrid
-------------------------------------------------

A shallow target can lie too close to the surface to fit a subgrid
entirely in the soil. In 3D and in both 2D modes (TM and TE), several
parallel material boundaries can cross the subgrid. Each must coincide
with a Yee grid plane strictly inside the box. Layers may be lossy or
electrically dispersive.
For rough terrain inside a subgrid, see :ref:`dgtd-terrain`.

Keep the soil on the main grid, including inside the footprint of the
subgrid. Add the part of the soil inside the box to the DGTD geometry
as well. The rest defaults to free space.

Interface checks
^^^^^^^^^^^^^^^^

* Use passive isotropic media with ``er`` and ``mr`` each at least one
  and finite nonnegative conductivities. Keep material
  averaging enabled on the host. For dispersive soils enable
  ``g.DispersiveAveraging(True)`` and match the pole laws on each side.
* Extend each layer through the one-cell exterior of the subgrid.
  Keep other targets, sources and PMLs out of that exterior. Targets
  inside the subgrid must leave the coupling boundary intact.
* Split the DG boundary at the plane. Each coupling triangle or edge
  must lie in one layer and its element must match the local host
  material. Other mesh vertices can be independent of the host grid.
* Use ``"auto"``, ``"auto-scan"`` or ``"none"`` for ``interface_matching``.
  All three select geometric Whitney coupling here. The fitted homogeneous
  profiles cannot cross a material boundary.

Shared samples use the local Yee material. At the plane, tangential
electric and normal magnetic samples use the host's mixed material,
including its magnetic averaging rule. Because the plane lies strictly
inside the box, clipping a dual cell at the exterior removes equal
fractions from its two layers. The same remaining volume multiplies
storage and conductivity. The exchange keeps the power-adjoint pairing
and uses a midpoint loss update for each distinct local rate. A transverse
edge on a dispersive interface carries the oscillators of each adjacent
material, weighted by its share of high-frequency electric storage.

Inspect the ``/dgtd`` HDF5 attributes ``yee_layer_axis``,
``yee_layer_index`` and ``yee_layer_materials`` to verify the inferred
planes. The index counts grid intervals from the origin. It is a scalar
for a single plane and an ordered vector for a stack. The JSON array
of material IDs lists the lower-coordinate side first.
``yee_electric_loss_rate`` and ``yee_magnetic_loss_rate`` contain the
sorted distinct rates in inverse seconds on the shared samples. They
remain scalars for a homogeneous exterior.

See :ref:`dgtd-material-theory` for the constitutive equations.

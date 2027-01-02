******************************
Perfectly matched layers (PML)
******************************

The standalone solver owns its outer absorber. In a coupled simulation
the Yee host owns the outer PML. Leave the :ref:`coupling interface
<dgtd-subgrid-box>` and its exterior rows clear of the host PML.

Absorbing boundaries
====================

Add ``PMLThickness`` to a standalone domain to place a **perfectly
matched layer** (PML) around its exterior. Outgoing waves lose amplitude
as they cross the layer. Its thickness is part of the box dimensions
specified by ``DGTDDomain``.

The :ref:`monopole <dgtd-antenna>` uses a 60 mm box with a 9 mm
exterior layer on all six sides. That leaves 21 mm of physical space
on each side of the antenna origin. A six-entry ``thickness_m`` can set
different depths in the order :math:`x_-,y_-,z_-,x_+,y_+,z_+`.

.. code-block:: python

   domain.add(g.PMLThickness(thickness_m=0.009))

To give the top layer a depth of 12 mm in a different model, replace the
scalar with ``(0.009, 0.009, 0.009, 0.009, 0.009, 0.012)`` and check the
clearance from the sampling surface. Specifying metres keeps the absorber
depth fixed across independent mesh refinements. With a count-based
thickness, the depth can change during ordinary mesh refinement. The
:ref:`joint hp trials <dgtd-hp>` reuse the physical depth of the accepted
mesh. A matched port has its own absorber in the auxiliary guide.

.. _dgtd-pml-profiles:

Grading an absorber
-------------------

The native 2D and 3D solvers use Cartesian UPML. The default cubic taper
works with a physical depth in metres. To change the taper, add a
``PMLCFS`` to the DG domain. Omitting ``profile_id`` sets its global
profile. Choose ``constant`` or a polynomial from ``linear`` through
``octic``. The ``forward`` direction increases conductivity towards
the terminating wall. The ``reverse`` direction puts the highest
conductivity near the entrance. A smooth rise from zero usually gives a
smaller reflection from the discretised layer.

.. code-block:: python

   domain.add(g.PMLFormulation("UPML", id="feed"))
   domain.add(g.PMLCFS(
       profile_id="feed",
       alphascalingprofile="constant", alphascalingdirection="forward",
       alphamin=0, alphamax=0,
       kappascalingprofile="constant", kappascalingdirection="forward",
       kappamin=1, kappamax=1,
       sigmascalingprofile="quartic", sigmascalingdirection="forward",
       sigmamin=0, sigmamax=None,
   ))
   domain.add(g.EigenmodePort(
       port=1, p1=(0, 0, 0), p2=(0.02286, 0.01016, 0), direction="+", modes=1,
       matched={"pml_profile": "feed"},
   ))

Put the matched port's profile
on the DG region that owns it, including in a coupled run. A named guide
can use a different taper from the exterior.

``sigmamin`` and ``sigmamax`` are in S/m. The corresponding stretch rate
is :math:`\sigma/\epsilon_0`. With zero minimum and automatic maximum
(``None``), changing polynomial order preserves the integral of the
continuous damping profile. Stronger damping may reduce the time step.
DGTD accepts one term per profile, with :math:`\alpha=0` and
:math:`\kappa=1`. Shifted or multipole RIPML belongs to the Yee solver.

Fitted interior slabs
---------------------

A standalone domain may also place a one-axis absorber inside the
physical region. This example creates a load open at ``x=0.030`` m,
with its strongest damping at ``x=0.045`` m. The slab is filled by the
materials already present.

.. code-block:: python

   domain.add(g.PMLSlab(
       p1=(0.030, 0.015, 0.015), p2=(0.045, 0.045, 0.045),
       maximum_face="xmax", profile_id="feed", id="load",
   ))

Native CAD imprints the entrance and adds PEC plates on the four sides
and far end. In 2D use an infinite upper extent along the invariant
axis. The planar slab then has two sides and one far end. For imported
Gmsh geometry or a supplied mesh use ``build_pec=False``, supply the
enclosure and ensure that facets conform to the slab bounds. Exposed
sides can cause reflection or instability. Slabs must fit wholly in the
physical mesh and cannot overlap each other or another PML. Keep probes,
sources and measuring surfaces clear of all absorbing elements. Check
the mesh resolution in the direction of damping and compare a thicker
or more finely meshed slab when measuring small reflections.

HDF5 stores custom profiles under ``dgtd/pml``. For this example
``dgtd/pml/slabs/load/elements`` identifies the triangles or tetrahedra
in the absorber. Each terminated modal port stores its resolved grading
under ``pml``.

Checking a termination
======================

Keep the source, physical region and monitor positions fixed. Increase
the thickness or refine the absorber and compare the late return at the
same probe. Check the reflected field over the full working band.
For a scattered-field calculation, use the :ref:`empty sphere control
<dgtd-scattered-plane-wave>` before adding the target.

See :ref:`dgtd-pml-theory` for the stretch equations and auxiliary fields.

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
smaller reflection from the discretized layer.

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

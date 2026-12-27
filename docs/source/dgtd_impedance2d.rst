**********************************
Surface impedance on 2D DGTD edges
**********************************

An opaque surface impedance can represent a good conductor whose skin
depth is too small to resolve in the mesh. The DGTD mesh follows the
conductor contour and omits its interior. Use the same ``SurfaceImpedance`` definition
on a standalone domain or a coupled DGTD patch in either polarization.
For the plane, component ordering and choice of time integrator, see
:doc:`DGTD_2D`. See :doc:`impedance_surfaces` for the metal fit options.

Line-port endpoint conditions
-----------------------------

An ``EigenmodePort`` line ending on a finite impedance wall uses its
complex impedance :math:`Z(f)` at every solve frequency. With the
:math:`\exp(i\omega t)` convention the outward flux term is
:math:`-i\omega E_w/Z` for TM or :math:`-i\omega ZH_w` for TE.
The ideal limits remain PEC and PMC. Stay inside the fit frequency band
of a dispersive wall. Lossy modes can have useful complex travelling-wave
coefficients while their power normalization is invalid.

Defining a wall
===============

For a circular conductor in the xy plane add the following objects to
a ``DGTDDomain`` or ``SubGridDGTD`` called ``dg``. The cylinder extends to
infinity along z. Coordinates and radius are in metres.

.. code-block:: python

    from math import inf
    import gprMax as g

    dg.add(g.DGTDMesh(max_frequency=3e9, geometry_order=2))
    dg.add(g.DGTDSolver(field_order=2))
    dg.add(g.SurfaceImpedance(id="wire", preset="copper",
                              fit_frequency_range=(0.3e9, 3e9)))
    dg.add(g.Cylinder(p1=(0.25, 0.25, 0), p2=(0.25, 0.25, inf),
                      r=0.024, material_id="wire"))

Use ``conductivity`` in S/m in place of ``preset`` to supply a bulk
conductivity. Set the fit band in Hz to cover the frequencies of interest.
The default ``fit_order="auto"`` selects the number of poles. For a constant
resistance in ohms, replace the surface definition with
``g.SurfaceImpedance(id="wire", resistance=188.0)``. Use ``material_id="pec"``
for a perfect electric conductor and ``"pmc"`` or ``resistance=inf`` for
a perfect magnetic conductor. The labels ``pec``, ``pmc``, ``interface``
and ``yee`` are reserved.

* A ``Plate`` that spans the invariant axis becomes a line segment. Each
  side has an independent wall state. This models an opaque sheet with no
  direct transmission across the segment.
* For imported Gmsh geometry, use the wall ID as the physical curve name,
  or map the curve with ``g.GmshGeometry(path, boundaries={"rim": "wire"})``.
  Supply only the regions where fields are solved. A wall on an interior
  edge separates the two retained regions.
* Keep the conductor inside the DGTD region and away from the absorbing
  layer. A coupled patch still needs its exterior Yee interface.
* Each endpoint of a closed line ``EigenmodePort`` must meet a single
  PEC, PMC or impedance wall. Place open line endpoints in the interior
  with enough clearance for the wider verification windows.

Numerical treatment
===================

Let :math:`\mathbf n` point out of the retained triangle,
:math:`\mathbf t` run counterclockwise along its edge and
:math:`\mathbf w` denote the invariant axis. The current
:math:`-\mathbf n\times\mathbf H` and tangential electric field reduce to
a pair of signed scalars,

.. math::

    (e,q) =
    \begin{cases}
        (E_w,-H_t) & \mathrm{TM},\\
        (E_t,H_w)  & \mathrm{TE}.
    \end{cases}

The product :math:`e q` gives the outward power flux in W/m².
Both schemes use the edge quadrature, local tangent and physical edge
measure of the DG curl, including on curved edges. Each quadrature point
has its own state :math:`x` for the passive law

.. math::

    e^* = D q^* + C x, \qquad \dot{x}=A x + B q^*.

For a standalone solve, the outgoing characteristic
:math:`e+Zq` of the local medium with wave impedance :math:`Z` gives

.. math::

    q^* = \frac{e + Z q - C x}{Z+D}.

RK4 and Adams–Bashforth advance the state with the triangle's fields.
The local step limit includes the spectral radius of
:math:`A-BC/(Z+D)`. Stiff fits can require small steps. Constant
resistances enter the flux directly and have no history.

In a coupled solve, each Verlet magnetic half step evaluates the current
and wall state at its midpoint. A local linear solve includes all
impedance edges of the same triangle and its magnetic conductivity.
Local time stepping places those triangles and their immediate neighbours
on the finest tier so the history advances once per magnetic half step.

Output and verification
=======================

The HDF5 group ``/dgtd`` stores ``edge_names`` and ``edge_group`` to
identify the wall edges. The JSON dataset ``impedance_models`` records
the coefficients and fit information of each used law. The group
attribute ``impedance_sha256`` gives the corresponding model hashes.

The example illuminates a circular cylinder with a pulse and compares
the 1.1 GHz scattering width in metres with a cylindrical harmonic
solution at five observation angles. The analytic solution uses the
wall impedance at that frequency. For copper this includes the fitted
model's frequency dependence.

.. code-block:: console

    python -m examples.dgtd.impedance_cylinder.dgtd_impedance_2d --mode TM
    python -m examples.dgtd.impedance_cylinder.dgtd_impedance_2d --mode TE --coupled
    python -m examples.dgtd.impedance_cylinder.dgtd_impedance_2d --mode TM --copper

The regression tests in ``tests/dgtd/test_impedance2d.py`` also check
complex reflection from a plane termination, energy balance for several
wall edges on the same triangle, and isolation across a fitted plate.

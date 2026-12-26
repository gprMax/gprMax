.. _dgtd-point-dipoles:

*****************************
Point dipoles and scans in 3D
*****************************

Place a ``HertzianDipole`` or ``MagneticDipole`` on a ``DGTDDomain`` or
``SubGridDGTD`` to drive the tetrahedral fields at a point in global metres.
In a coupled model, attach a dipole to the **region** for a DG source or
to the **scene** for a Yee source. Keep each source on its owning mesh for
the entire scan. For infinite lines on a triangular mesh see :doc:`DGTD_2D`.

Choosing the amplitude
======================

The DG waveform gives the current moment integrated over space. For a
``HertzianDipole`` this is the electric current times length in A m.
For example, 1 A along 5 mm corresponds to a waveform amplitude of
``0.005``. To match the moment of a Yee Hertzian dipole, multiply its
current amplitude by the Yee cell length along the polarisation axis.
A ``MagneticDipole`` uses a magnetic current moment in V m.
These values apply at every mesh size and field order.

Set ``polarisation`` to ``"x"``, ``"y"`` or ``"z"``. The waveform runs
from local time zero at the optional ``start`` time and is gated off after
``stop``. Both times are in seconds. RK4 evaluates the waveform at each
stage. AB3 and Verlet integrate the drive over the active part of each
interval with two-point Gauss quadrature. Source elements advance on the
finest local time step.

Each source tests the element basis at its exact position and applies the
inverse physical mass matrix, including the Jacobian of a curved element.
On a shared face, edge or vertex the adjacent elements split the load
equally. Their constitutive laws must agree. Keep dipoles away from
material jumps, walls, PML elements and exterior faces. Place a receiver
away from the singular source to study convergence.

Receiver traces and reciprocity
===============================

The default ``receiver_trace="lowest"`` samples the lowest-numbered
tetrahedron at a shared face, edge or vertex. For a reciprocity check
with this default, place both the source and the receiver strictly
inside tetrahedra. At a shared location the dipole splits its load
among the neighbours, while the default receiver samples only one.

To use the same spatial weights when exchanging a dipole and a probe,
set ``receiver_trace="average"`` on the region's solver.

.. code-block:: python

    region.add(g.DGTDSolver(field_order=3, receiver_trace="average"))

This setting applies to ``Rx`` and ``RxArray`` on a 3D DGTD mesh. It takes
the arithmetic mean of the field traces from all containing tetrahedra.
At a shared point, averaging requires a homogeneous interior. The solver
rejects a shared location on a material jump, wall, domain boundary or
PML element. Snapshots and probes on the Yee grid keep their existing
sampling conventions.

Standalone scan
===============

This example moves a magnetic dipole and a pair of probes together
through a 20 mm air-filled PEC cavity. Install the DGTD extra to mesh
the box with Gmsh.

.. code-block:: python

   import gprMax as g

   scene = g.Scene()
   scene.add(g.TimeWindow(time=0.5e-9))
   scene.add(g.Waveform(wave_type="ricker", amp=1.0, freq=6e9, id="pulse"))
   scene.add(g.SrcSteps((0.0011, 0, 0)))
   scene.add(g.RxSteps((0.0011, 0, 0)))
   box = g.DGTDDomain((0, 0, 0), (0.02, 0.02, 0.02))
   box.add(g.DGTDMesh(preset="coarser", max_frequency=6e9))
   box.add(g.MagneticDipole((0.007, 0.01, 0.01), "x", "pulse"))
   box.add(g.RxArray((0.012, 0.01, 0.01), (0.015, 0.01, 0.01), (0.003, 0, 0)))
   scene.add(box)
   g.run(scenes=[scene], n=3, geometry_fixed=True, outputfile="cavity")

The initial shot uses the declared points. Each successive shot adds one
increment to the previous positions. ``SrcSteps`` translates the dipoles,
while ``RxSteps`` translates every ``Rx`` and both ends of each ``RxArray``.
Omit either step to leave those objects fixed. A standalone scan uses
the exact displacement in metres. The step applies independently of
the tetrahedron size. Fixed geometry reuses the mesh and updates the
source and receiver interpolation for each shot.

Coupled scan
============

The coupled model uses the host scan increments, rounded to Yee cells.
The dipole below excites the field inside the DG subgrid. The second
probe measures the transmitted field on the main grid.

.. code-block:: python

   import gprMax as g

   scene = g.Scene()
   scene.add(g.Domain(p1=(0.12,) * 3))
   scene.add(g.Discretisation(p1=(0.005,) * 3))
   scene.add(g.PMLThickness(thickness=3))
   scene.add(g.TimeWindow(iterations=60))
   scene.add(g.Waveform(wave_type="ricker", amp=0.005, freq=6e9, id="pulse"))
   scene.add(g.SrcSteps((0.005, 0, 0)))
   region = g.SubGridDGTD((0.05,) * 3, (0.07,) * 3)
   region.add(g.DGTDMesh(preset="coarser", max_frequency=6e9, match_yee=True))
   region.add(g.HertzianDipole((0.055, 0.057, 0.058), "z", "pulse"))
   region.add(g.Rx((0.060, 0.063, 0.064), id="inner", outputs=["Ez"]))
   scene.add(region)
   scene.add(g.Rx((0.08, 0.06, 0.06), id="outer", outputs=["Ez"]))
   g.run(scenes=[scene], n=3, geometry_fixed=True, outputfile="scan")

Reading each shot
=================

The HDF5 group ``/dgtd/point_sources/src1`` records ``Position``,
``component``, ``waveform``, ``start``, ``stop``, ``normalization`` and
``units``. Its ``elements`` dataset lists the zero-based tetrahedron
indices. Subsequent dipoles use ``src2``, ``src3`` and so on.
Standalone receiver histories are under ``/rxs``. Coupled output uses
``/dgtd/rxs`` for native probes and ``/rxs`` for host probes.
Each 3D DG receiver group records ``ReceiverTrace`` as ``lowest`` or
``average``. Trace merging requires the same convention across shots.
Older files without this attribute use ``lowest``.
Use the component dataset's ``SampleInterval`` and ``TimeSampleOffset``
in seconds. Coupled DG probes record both electric and magnetic fields
on the host output clock, even when the solver takes multiple internal
steps between samples.
For a B-scan, see :ref:`dgtd-bscan-merge`.

***********************
Standalone DGTD domains
***********************

Finite-difference time-domain (FDTD) and discontinuous Galerkin time-domain
(DGTD) both launch a waveform and advance Maxwell's equations in time. You
can measure the reflected pulse at an antenna feed and obtain a frequency
response from a single broadband run with either method. The first choice
is how to represent the antenna in space.
For constructor arguments, units and defaults, see :ref:`dgtd-api-reference`.
For an invariant domain with a triangular mesh, see :doc:`DGTD_2D`.
To switch a shared FDTD scene to DGTD, see :doc:`solver_api`.

.. contents:: Guide sections
   :local:
   :depth: 1

First run in a closed three-dimensional cavity
==============================================

What does a probe see when a short pulse reflects from metal walls?
This complete script builds a 12 mm cube of air with perfectly conducting
walls. Run it in a writable directory with gprMax and Gmsh installed.
The mesh generator uses the dimensions in the script. No input files
are needed.

The source and receiver are 4 mm apart along x. A z-directed dipole
drives the field and the receiver records its z component. The design
frequency sets the spatial resolution. The 6 GHz pulse sets the
excitation. Linear geometry is sufficient for the six flat faces.
The fields are quadratic within each tetrahedron.

.. code-block:: python

   import gprMax as g
   import h5py
   import numpy as np

   s = g.Scene()
   s.add(g.DGTDDomain(p1=(0.012, 0.012, 0.012)))
   s.add(g.DGTDMesh(max_frequency=18e9, geometry_order=1))
   s.add(g.DGTDSolver(field_order=2, time_integrator="lts-ab3"))
   s.add(g.PMLThickness(thickness=0))
   s.add(g.TimeWindow(time=0.60e-9))
   s.add(g.Waveform(wave_type="ricker", amp=1, freq=6e9, id="pulse"))
   s.add(g.HertzianDipole(p1=(0.004, 0.006, 0.006),
                          polarisation="z", waveform_id="pulse"))
   s.add(g.Rx(p1=(0.008, 0.006, 0.006), outputs=["Ez"], id="probe"))
   g.run(scenes=[s], outputfile="small_cavity", hide_progress_bars=True)

   with h5py.File("small_cavity.h5", "r") as out:
       ez = out["rxs/rx1/Ez"]
       print("Recorded samples", ez.size)
       print("Sample spacing (s)", ez.attrs["SampleInterval"])
       print("Integration step (s)", out["dgtd"].attrs["integration_dt"])
       print("Peak |Ez| (V/m)", np.max(np.abs(ez[:])))

**Check the result.** The script writes ``small_cavity.h5``. Look for
a nonzero, finite peak and a sample interval eight times the fine step
with the default four levels. One CPU run recorded 1,735 samples.
Meshing can change the count. Use the dataset timing attributes when
constructing a time axis. The integration step tells you how often the
fastest elements advance.

**Interpret the waveform.** Zero PML thickness closes the box. The
reflected waves remain in the cavity, so decay to zero would be the
wrong stopping test. With no reference spacing the native 3D electric
source specifies current moment in A m. Increasing or decreasing the
mesh size leaves the prescribed moment unchanged.

**Try a refinement.** Increase ``max_frequency`` to ``24e9``, save to
another filename in both the run and the reader, and compare the
traces on the same time axis. Keep the physical pulse fixed. The
comparison tests sensitivity to spatial resolution. It does not
establish a universal error bound.

Choosing between FDTD and DGTD
==============================

Consider a round coaxial cable. In a **Yee FDTD model**, you choose the
Cartesian cell sizes with ``Discretisation``. When gprMax builds the model,
it maps each cylinder onto that existing lattice and assigns materials to
the field-update locations. The electric and magnetic components occupy
staggered positions. A straight wall aligned with the grid is easy to
resolve. A round conductor has a stepped outline. Smaller cells reduce
those steps. Dielectric averaging can improve the representation of a
dielectric interface on the lattice.

In a **native DGTD model**, you give the same cylinders physical radii
and materials. Gmsh first cuts the bore through the conductor and divides
the geometry into material regions. It then fills the field regions with
tetrahedra whose triangular faces follow the boundaries. This is what
*geometry first* means here. A quadratic or cubic geometry map lets the
edges of each triangle follow the circular cross section. Inside each
tetrahedron, a polynomial describes how the field varies. Neighboring
elements exchange tangential field information through their shared face,
an operation called a *numerical flux*. See :doc:`DGTD_theory` for the
equations and :doc:`gprmodelling` for the Yee update.

.. list-table:: Choosing a discretization for an antenna
   :header-rows: 1
   :widths: 22 39 39

   * - Model feature
     - Yee FDTD
     - Native DGTD
   * - Large air region or grid-aligned layers
     - A regular stencil gives inexpensive updates and predictable memory access.
     - Each tetrahedron carries several field samples and requires face updates. This extra work matters in a simple exterior.
   * - Curved metal, narrow feed or oblique wall
     - A fine Cartesian spacing may be needed across much of the grid, or a local Yee subgrid can be introduced.
     - The mesh can fit the wall and refine locally at the feed. Generating a good tetrahedral mesh adds setup time.
   * - Time step and accuracy
     - Cell spacing limits the stable step. Refine the grid to test the effect of staircasing and propagation error.
     - Small or thin tetrahedra can limit the step for the whole domain. Set the geometry order to fit the wall and the field order to resolve variation within each element.

For a grid-aligned problem with established Yee sources and materials,
FDTD is a natural starting point. Use standalone DGTD when fitting the
geometry is important throughout the device. If only the antenna needs a
fitted mesh and a large exterior can stay Cartesian, see :doc:`DGTD_subgrid`.
For measured solve times and scattering errors for FDTD, standalone DGTD
and a coupled subgrid, see :ref:`solver-sphere-comparison`. The older
:download:`sphere data <../../testing/dgtd/pec_sphere/results/comparison.csv>`
used linear geometry and earlier standalone solver settings.
For the effect of changing field and geometry orders within DGTD, see
:ref:`dgtd-sphere-orders`.


Build a model
=============

Follow the monopole from its feed to the measured pattern, or start with
the plane wave for a scattering problem. Both use the same mesh and solver
controls. For a radar survey, see :doc:`dgtd_examples`.

.. toctree::
   :maxdepth: 1

   dgtd_antenna
   dgtd_scattering
   dgtd_execution
   dgtd_results
   dgtd_api

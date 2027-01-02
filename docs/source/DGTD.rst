***************
DGTD user guide
***************

Choose a mesh for the part of the model that needs it. A ``DGTDDomain``
fits the entire model with triangles or tetrahedra. A ``SubGridDGTD``
fits a local feature and exchanges fields with the surrounding Yee grid.

Start with the :ref:`buried pipe <dgtd-ascan>` below or run the
:ref:`two-target subgrid <dgtd-targets>`. If you already have a Yee
model, see :ref:`dgtd-migration`. The :ref:`command tables <dgtd-api-reference>`
show which objects belong on the scene and which go inside a region.
Once you have a reference solution, compare :ref:`mesh refinement
<dgtd-mesh-refinement>` with :ref:`joint mesh and field order refinement
<dgtd-hp>` at the same time step.

Choosing a solver
=================

.. list-table::
   :header-rows: 1
   :widths: 18 30 25 27

   * - Solver
     - When to use it
     - Input
     - Acceleration
   * - Yee FDTD
     - A Cartesian grid resolves the whole model.
     - ``.in`` file or Python scene
     - CUDA, OpenCL or Metal. MPI supports task farming and domain decomposition.
   * - HSG subgrid
     - A small region needs finer Yee cells.
     - Python with ``SubGridHSG`` and ``subgrid=True``
     - CUDA or Metal. No MPI domain decomposition.
   * - DGTD subgrid
     - A curved interface or antenna needs a fitted mesh inside a Yee model.
     - Python with ``SubGridDGTD``. Omit ``subgrid=True`` for DGTD alone.
     - CUDA or Metal. No MPI domain decomposition.
   * - Standalone DGTD
     - Fit the whole model with triangles or tetrahedra.
     - Python with ``DGTDDomain``
     - CUDA, Metal or :ref:`MPI domain decomposition <dgtd-mpi>`.

.. note::

   **Prerequisites and platform limits**

   Install ``gprMax[dgtd]`` for DGTD meshing. This extra installs Gmsh
   on x86-64 Linux and Windows and on Intel and Apple Silicon Macs.
   Minimal Linux installations may need ``libGLU.so.1``. On ARM Linux,
   install the Gmsh Python module separately. For :doc:`CAD` workflows,
   including STEP import, use ``gprMax[cad,dgtd]``. The ``gprMax[cst]``
   extra includes the CAD tools and the mesher.
   See :doc:`DGTD_performance` for the ``cuda``,
   ``metal`` and ``mpi`` extras. Distributed DGTD requires fixed-duration
   RK4, native precision and either a triangular mesh or straight
   tetrahedra (``geometry_order=1``).


.. toctree::
   :maxdepth: 1
   :caption: Getting started

   DGTD_migration
   DGTD_2D
   DGTD_subgrid

.. toctree::
   :maxdepth: 1
   :caption: Model construction

   DGTD_geometry
   DGTD_materials
   DGTD_mesh
   DGTD_boundaries
   DGTD_PML

.. toctree::
   :maxdepth: 1
   :caption: Excitation

   DGTD_sources
   DGTD_eigenmode
   DGTD_lumped
   DGTD_plane_wave

.. toctree::
   :maxdepth: 1
   :caption: Field observation

   DGTD_output
   DGTD_frequency_monitors
   DGTD_NTFF

.. toctree::
   :maxdepth: 1
   :caption: Simulation

   DGTD_time
   DGTD_refinement
   DGTD_performance

.. toctree::
   :maxdepth: 1
   :caption: Examples and reference

   DGTD_examples
   DGTD_API_reference
   DGTD_theory

.. _dgtd-ascan:

First run over a buried pipe
============================

Can you distinguish a pipe echo from the direct arrival? Start with
the antennas centred over a metal pipe. One transmission gives a trace
of the electric field against time, called an **A-scan**. The same
script moves the antennas to collect a :ref:`B-scan <dgtd-pipe>`.

The example uses gprMax, Gmsh, NumPy, h5py and Matplotlib.
Run from the directory containing ``examples/``. Alternatively, download
:download:`run.py <../../examples/dgtd/buried_pipe/run.py>` and run
``python run.py --single --output runs/centre`` in a fresh directory.

.. code-block:: console

   python -m examples.dgtd.buried_pipe.run --single --output runs/centre

.. figure:: ../../examples/dgtd/buried_pipe/results/trace.png
   :alt: Centre shot above a metal pipe and electric field at the receiver with the return marked.

   Open ``runs/centre/trace.png``. The early pulse near 1 ns includes
   the direct arrival and ground reflection. The strongest positive
   crest between 1.65 and 2.40 ns arrives at 1.850 ns with a field
   of about 393 V/m.

How the model works
-------------------

A :ref:`2D TM model <dgtd-2d>` treats the pipe as an infinite conducting
cylinder along z. The source and receiver are 40 mm apart, 20 mm above
the soil. A 40 mm :doc:`PML <DGTD_PML>` surrounds the mesh. The solver uses
linear triangles and local time stepping for a 3.2 ns record.

.. literalinclude:: ../../examples/dgtd/buried_pipe/run.py
   :language: python
   :pyobject: make_scene

Read the A-scan
---------------

``pipe.h5`` contains the signed field :math:`E_z`. The sample interval
and time offset on the receiver dataset give its time axis. The
script also writes ``center_trace.csv`` and ``picks.csv``.

.. code-block:: python

   import h5py
   import numpy as np

   with h5py.File("runs/centre/pipe.h5") as out:
       ez = out["rxs/rx1/Ez"]
       t = ez.attrs["TimeSampleOffset"] + np.arange(ez.size) * ez.attrs["SampleInterval"]
       gate = (t >= 1.65e-9) & (t <= 2.40e-9)
       peak = np.argmax(np.where(gate, ez[:], -np.inf))
       print("Return time (ns)", t[peak] * 1e9)
       print("Field (V/m)", ez[peak])

The pipe crown is 60 mm below the surface. Allow about 0.13 ns
for the round trip in air and 0.80 ns in soil with relative permittivity
4. The Ricker pulse peaks about 0.94 ns after the start. Their sum,
1.87 ns, gives a rough check that ignores antenna offset and refraction.

Remove ``--single`` and use a new output folder to :ref:`locate the
pipe from nine traces <dgtd-pipe>`. For a local mesh inside a Yee
grid, see :ref:`the coupled pipe survey <dgtd-subgrid-pipe>`.

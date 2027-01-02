****************************
Acceleration and parallelism
****************************

Standalone execution
====================

Running on NVIDIA GPUs
----------------------

Install a compatible CUDA toolkit with ``nvcc`` and run
``python -m pip install "gprMax[cuda]"``. From a source checkout, use
``python -m pip install -e ".[cuda]"``. Select one device by its
zero-based index when you run the scene.

.. code-block:: python

   g.run(scenes=[scene], outputfile="runs/antenna", gpu=[0])

The CPU prepares the mesh and terminal geometry. CUDA advances the
fields and accumulates observations on the GPU. Native DGTD uses FP64
even when the Yee solver uses single precision. To reduce field storage
on a standalone mesh, set :ref:`mixed precision <dgtd-mixed-precision>`
on the domain's ``DGTDSolver``. Compare a short run with the same
mesh and source on the CPU by omitting ``gpu=[0]``.


.. _dgtd-domain-metal:

Running on Apple Silicon
------------------------

Run ``python -m pip install "gprMax[metal]"`` or, in a source checkout,
``python -m pip install -e ".[metal]"``. Pass ``metal=True`` to ``g.run``
and leave ``DGTDSolver(backend="auto")`` at its default or select
``backend="metal"``. See the :ref:`monopole <dgtd-monopole-gpu>` for the GPU options.

By default Metal advances DGTD fields in single precision with RK4, AB3 or
LTS-AB3. It supports P1 through P6 on straight and curved tetrahedra,
including dispersive materials, impedance walls, Cartesian PML, plane
waves, lumped terminals, rational networks and modal waveguide ports.
The GPU also computes refinement indicators, snapshot interpolation,
field energy, modal spectra and near-to-far-field integrals.

The CPU handles geometry, Gmsh meshing, waveform generation, final port
and study calculations and HDF5 output. Port modes default to CPU. Select
``mode_solver="metal"`` for the :ref:`GPU aperture solver <dgtd-cuda-modes>`.
Metal reduces energy, terminal spectra, modal spectra and radiation tiles
on the device. The CPU combines contributions from separate surface batches.

Check ``backend="Metal"`` and ``field_precision="single"`` in the
``/dgtd`` group of the output file. For double fields, pass
``metal=True, gpu_precision="double"`` to ``g.run``. This selects
``Metal+OpenMP``. The GPU uses integer operations to evaluate binary64
sums and products in triangular sparse operators, affine tetrahedral
volume terms and Runge–Kutta stages. The CPU shares those buffers for
face fluxes, curved elements, material histories, sources and diagnostics.
The cost of emulation and synchronisation can exceed a CPU-only solve.
For a native FP64 reference, run the same mesh on CPU or CUDA.
See :ref:`dgtd-subgrid-metal` for a DG region inside a Yee grid.

.. _dgtd-mixed-precision:

Mixed field precision
---------------------

For a standalone CPU, CUDA or Metal solve, select

.. code-block:: python

   region.add(g.DGTDSolver(field_order=2, precision="mixed"))

The solver stores field values and Runge–Kutta residuals in FP32. Geometry,
material and aperture preparation, sparse operator coefficients, local
updates and modal projections use FP64 arithmetic. The default ``"native"``
uses double precision on CPU and CUDA. The mixed option is independent of
the Yee precision settings in ``g.run``. Distributed MPI solves
and DGTD subgrids keep their native precision. With ``metal=True``,
mixed storage selects the hybrid ``Metal+OpenMP`` operators. The
``operator_arithmetic`` attribute records the use of software binary64
on the GPU and FP64 on the CPU.

Mixed precision retains the usual integrator selection. For AB3 and
LTS-AB3 the 3D donor histories use FP32 unless required by dynamic walls.
Planar AB3 stores rate histories and evaluates them in FP64.

For planar runs the sparse operator reads FP32 state directly. On CUDA
and Metal, straight tetrahedra can also load FP32 fields directly for
Runge–Kutta stages and local time predictions. The Metal face and volume
kernels convert each input to binary64 before arithmetic. The AB3 fluxes
use the resulting FP64 interval means.

Check ``mixed_operator_buffer`` on the 3D ``/dgtd`` group before estimating
memory savings. A value of ``"none"`` identifies direct loads. A value of
``"double"`` indicates an additional FP64 field array for OpenMP or for
operators such as mapped elements, dispersive materials, PML, dynamic
walls, voltage constraints and radiation monitors. The ``field_precision`` and
``operator_precision`` attributes distinguish storage and arithmetic.
``final_fields`` is saved as FP32 for mixed solves.

Compare with a native solve on the same mesh, time step and integrator
before relying on small reflected fields or long resonant decays. Repeated
rounding can matter when a field increment is small relative to the stored
field. The CPU, CUDA and Metal comparisons in
``tests/dgtd/test_mixed_precision.py`` cover triangular and tetrahedral
transients, receiver traces and hard voltage constraints.

.. _dgtd-mpi:

Distributed time stepping on CPUs and GPUs
------------------------------------------

Run a standalone DGTD scene with ``mpi4py`` and an MPI launcher.
Each rank advances its own elements.

Choose ``DGTDSolver(time_integrator="rk4")`` and pass ``mpi=(2, 1, 1)``
to ``gprMax.run`` on each process. This divides the mesh into two groups
along x. Counts along x, y and z multiply to the number of participating
ranks. Use one partition along the invariant axis for a planar scene.
Set ``OMPThreads`` to the CPU threads available to each process.

For CUDA, give each rank the same list of visible device IDs. For example,
``g.run(scenes=[scene], mpi=(2, 1, 1), gpu=[0, 1])`` uses one GPU per
rank on a two-GPU node. Selection restarts on each node and cycles through
the list in local rank order. With ``gpu=True`` ranks cycle through all
visible devices. If the launcher exposes only one GPU to each rank, use
``gpu=[0]``. Ranks that share a device each need memory for their own
partition and CUDA context.

Rank zero builds the geometry, sorts element centres into balanced groups
and distributes the local operators. Ranks exchange neighbouring trace
values at every Runge–Kutta stage. Only entries needed by probes and
frequency transforms return to rank zero during ordinary time steps.
Snapshots and the final state collect all elements in the original mesh
order. The usual HDF5 result includes ``dgtd/mpi/element_rank`` for the
owner of each element and ``dgtd/mpi/halo_values`` for each rank's number
of incoming scalars per stage. Allow space on rank zero for the full mesh
and assembled output. For large selected absorption volumes, output
communication can account for a substantial share of run time.

For Metal, use ``g.run(scenes=[scene], mpi=(2, 1, 1), metal=True)``.
Each rank on the same Mac uses the default GPU and its own command
queue. Allow space for all partitions that share the device.

On CUDA and single-precision Metal each rank keeps its fields, material
histories and Runge–Kutta work arrays on the GPU. It packs face traces into host
buffers for MPI, so a GPU-aware MPI library is optional. Rank zero
evaluates the global probes on the CPU. The ``backend`` attribute on
``dgtd`` reports ``MPI+CUDA`` or ``MPI+Metal``. The ``cuda_device_ids`` or
``metal_device_ids`` attribute on ``dgtd/mpi`` lists the device for each rank.

For double precision on Apple Silicon, add ``gpu_precision="double"``
to the Metal call. Each rank exchanges double-precision traces and
shares its working arrays between OpenMP and the software binary64
kernels on the GPU. The output reports ``backend="MPI+Metal+OpenMP"``.

Use ``DGTDSolver(precision="native")``, fixed-duration RK4 and an affine
tetrahedral mesh (``geometry_order=1``) or a triangular mesh. The distributed solver
supports electric and magnetic dipoles, homogeneous lossless plane-wave
illumination, bulk poles, PML, receivers, snapshots, frequency-domain
NTFF, SAR and radiometry. It also supports standalone ``GPRStudy`` and
``PlaneWaveStudy`` cases. Ports, magnetic frills, layered illumination,
mixed precision, local time stepping, convergence stopping and coupled
subgrids require another execution mode. For independent scenes consider
the separate MPI task farm.

Running a coupled simulation
============================

On CPU and CUDA the DGTD fields use double precision. The Yee fields
follow ``cpu_precision`` or ``gpu_precision`` in ``g.run`` and default to
single precision. Use ``cpu_precision="double"`` or ``gpu_precision="double"``
for a double-precision host. Pass ``gpu=[0]`` to ``g.run`` to select
CUDA device 0. At ``log_level=20``, the solver reports the selected
matching profile, its exterior width and the number of substeps per
Yee half step.

For a planar subgrid, CUDA and native Metal apply the port and plane-wave loads at
each local substep. The GPU samples receivers and accumulates modal and
radiation spectra. Requesting a snapshot transfers the
interpolated samples. The ordinary P1 pilot transfers the peak
refinement scores once at the end. With :ref:`joint refinement <dgtd-hp>`,
the pilot also samples the fields to measure local smoothness.

.. _dgtd-subgrid-metal:

Running on Apple Silicon
------------------------

Pass ``metal=True`` to ``g.run``. Leave ``DGTDSolver(backend="auto")``
at its default or specify ``backend="metal"``. Omit ``subgrid=True``,
which enables HSG subgrids. The GPU advances both grids in single
precision and transfers fields across the interface. The ``/dgtd`` group
records ``backend="Metal"`` and ``field_precision="single"``.

For double precision, pass ``metal=True, gpu_precision="double"`` to
``g.run``. Both triangular and tetrahedral regions share their fields
with OpenMP. The GPU uses software binary64 arithmetic for the Verlet
updates, including nested local steps. OpenMP evaluates face fluxes
and the Yee interface. Expect extra synchronisation and compare run
times on the same mesh. The ``/dgtd`` attributes report
``backend="Metal+OpenMP"``, ``field_precision="double"`` and
``operator_arithmetic="software binary64 + CPU FP64"``.

Metal supports straight and curved tetrahedra, impedance walls,
conductive and dispersive bulk materials, and all interface matching
profiles with Verlet or LTS-Verlet. :ref:`DGTD hp refinement <dgtd-hp>`
supports P1 through P4 in triangular and tetrahedral subgrids. Elements
at the Yee interface retain the maximum order. For a standalone tetrahedral model,
see :ref:`dgtd-domain-metal`.

.. _dgtd-planar-metal:

Planar models on Apple Silicon
==============================

Run ``python -m pip install "gprMax[metal]"``. For either a standalone
domain or a Yee grid containing a DGTD subgrid, select the device in
``g.run``. Leave ``DGTDSolver(backend="auto")`` at its default or set
``backend="metal"`` explicitly. For the :ref:`buried pipe <dgtd-ascan>`,
add ``metal=True`` to the ``g.run`` call inside ``run_scan``.

Check the ``backend`` and ``field_precision`` attributes on the ``/dgtd``
group in the output file. A native Metal solve reports ``Metal`` and ``single``.
For a double-precision reference, run the same standalone scene on
CPU by omitting the accelerator arguments.

Metal advances the triangular fields and material histories, applies
line, modal and plane-wave loads, and records probes and contour spectra.
It also evaluates refinement indicators, interpolates snapshots and
reduces the field energy at convergence checks. The CPU builds the mesh
and sparse operators, solves port modes by default, generates waveforms, checks
convergence and writes output. Small meshes can spend more time submitting
GPU work than updating the fields. Compare timings on your own mesh.

.. _dgtd-cuda-modes:

GPU mode solves for DGTD ports
==============================

Set ``mode_solver="metal"`` or ``mode_solver="cuda"`` on a DGTD
``EigenmodePort`` to solve the frequency-domain aperture problem on the
GPU. The ``metal`` and ``gpu`` arguments to ``g.run`` control time
stepping separately. The default aperture solver is
``"cpu"``, including when time stepping runs on a GPU. Both the scalar
line problem in 2D and the mixed vector problem in 3D support this option.
The :doc:`FDTD port <eigenmode_port>` uses the same solver with its own
Yee cross-section matrices.

Installation and use
--------------------

On macOS, the Metal aperture solver uses the default Metal device. It stores
each real and imaginary component as a pair of single-precision values and
keeps the original residual checks in double precision on the CPU. Its
precision is independent of the time-domain setting ``gpu_precision``.
To run the following tests, use a source checkout with pytest installed.

.. code-block:: bash

   python -m pip install ".[metal]"
   python -m pytest tests/dgtd/test_metal_port_modes.py tests/dgtd/test_cuda_port_modes.py tests/dgtd/test_port_dielectric.py -k metal

For CUDA, use the same PyCUDA installation as for CUDA time stepping. The CUDA toolkit
must provide ``nvcc`` and a loadable cuSPARSE library with the generic
``SpSV`` interface. The port solver needs no separate finite-element package.
From a gprMax checkout, install the CUDA extra and run the port tests.

.. code-block:: bash

   python -m pip install ".[cuda]"
   python -m pytest tests/dgtd/test_cuda_port*.py tests/dgtd/test_port_dielectric.py --gpu-device 0

The mode solver follows the time stepper's CUDA device selection. Otherwise
it uses the current PyCUDA context or device 0 if there is no context.
It restores the caller's context on exit. Use ``CUDA_VISIBLE_DEVICES`` to
limit the visible devices. Missing libraries and failed solves raise errors.

In an existing waveguide model, supply the port on a meshed aperture and
keep the usual band, tracking and termination settings. For example,

.. code-block:: python

   region.add(g.EigenmodeBand(id="guide", fmin=9e9, fmax=11e9, points=9))
   region.add(g.EigenmodePort(
       port=1, direction="+", modes=(1,),
       p1=(0, 0, 0), p2=(0.02286, 0.01016, 0),
       element_order=2, matched=True, mode_solver="cuda",
   ))

Factorization and diagnostics
-----------------------------

At each frequency SciPy factors one shifted sparse matrix on the CPU.
gprMax uploads the two triangular factors and their permutations once.
CUDA reuses cuSPARSE solve plans. Metal applies the sparse triangular
factors with one SIMD group per right-hand side. Both reuse the factors
across Arnoldi steps, restarts and candidate expansions. The GPU stores the transverse basis, applies the
operator, reorthogonalises each new vector and forms the refined trial
loads. The GPU recovers several candidates together before returning the
block of fields. The CPU solves the small projected problems, checks
the residuals of the recovered mixed fields, constructs physical fields
and assigns mode labels. Large line-mode overlap matrices can use either GPU backend.
Sparse triangular solves expose different amounts of parallel work on
different meshes. Even after GPU warm-up the CPU can be faster.
Compare several frequencies on the intended mesh and hardware before
selecting the solver for a long sweep.

Inspect ``CrossSectionModeSolver``, ``CrossSectionModeAlgorithm``, ``CrossSectionUnknowns`` and
``CrossSectionTransverseUnknowns`` in the port output to confirm the
solver, algorithm, mixed dimension and transverse vector length. A repeated eigenvalue
can produce a different basis for the same subspace. Compare propagation
constants, field subspaces and normalised observables.

For the reduced eigenproblem, residual check and search for modes
localised near a wall, see :ref:`dgtd-aperture-theory`.

.. _dgtd-gpu-sampling:

Field sampling on the GPU
=========================

On CUDA and Metal, planar domains and subgrids evaluate modal and plane-wave loads
on the device, including intervals that also contain a line current.
The device accumulates port and radiation spectra, samples receivers
and interpolates snapshots. A P1 mesh-refinement pilot returns one peak
score per triangle for mesh selection. Joint refinement also reads up to
33 field samples on the host to compare neighbouring cells. The
production run still returns the final fields.

The equivalent-current transform accumulates four tangential components
per face node and frequency. CUDA uses complex doubles and Metal uses
compensated complex single-precision sums. For a P2 triangle with six
nodes, either backend uses 384 bytes per frequency for these sums.
Additional angular cuts share the same transform. The frequency group
records the spatial ``trace``, ``sample_count``, ``sampling_interval``,
``sampling_offset`` and ``accumulator_bytes``. This byte count excludes
mesh data, projection buffers and other device allocations.

The fields share the DG output clock. With CUDA or native Metal, the GPU
projects both traces and, for KSIR, their outward derivatives.
It keeps a short history and deposits delayed contributions into the
receiver or far-field time bins, including layered far fields. The host
reads the completed signals.

.. _benchmarking:

************
Benchmarking
************

The benchmarks below measure Yee FDTD performance. Run them from a source
checkout. For DGTD, see :doc:`DGTD_performance` and the
:ref:`two-target comparison <dgtd-targets-comparison>`.

How to benchmark?
=================

The ``bench_simple`` module in the ``testing/benchmarking`` sub-package can be
used to benchmark gprMax on your own system. Its default matrix covers domain
sizes from 100^3 to 800^3 cells and several OpenMP thread counts, with a simple
Hertzian dipole source in free space. Run it from the repository root:

.. code-block:: none

    $ python -m testing.benchmarking.bench_simple

Domain sizes, thread counts, discretisation, time window, and output path can
be selected from the command line. Use a reduced matrix for a quick smoke test:

.. code-block:: none

    $ python -m testing.benchmarking.bench_simple --domains 0.024 --threads 1 --time-window 1e-11 --output /tmp/bench_simple

The performance metric used to measure the throughput of the solver is:

.. math::

    P = \frac{NX \cdot NY \cdot NZ \cdot NT}{T \cdot 1 \times 10^6},

where P is the throughput in millions of cells per second; NX, NY, and NZ are the number of cells in domain in the x, y, and z directions; NT is the number of time-steps in the simulation; and T is the runtime of the simulation in seconds.

NTFF benchmarking and validation
================================

The incremental cost of KSIR near-to-far-field collection can be measured with
the reusable-surface benchmark. It brackets the monitored cases with
unmonitored baseline runs and writes the complete configuration, individual
run times, collection backend, slowdown, and overhead to JSON. CPU, CUDA,
OpenCL, and Metal use the same benchmark model and configured gprMax precision.

.. code-block:: none

    $ python -m testing.benchmarking.benchmark_ntff --backend cpu --threads 8 --precision double
    $ python -m testing.benchmarking.benchmark_ntff --backend cuda --device 0 --precision single

The surface sizes, frequency counts, number of repeats, and output filename
can be changed using command-line options; run the module with ``--help`` for
the complete list.

End-to-end :ref:`analytical validation cases <analytical-comparisons>` are
provided separately. They include
dielectric and dispersive half-space reflection against Fresnel theory,
Hertzian-dipole far- and near-field comparisons, and broadband PEC- and
dielectric-sphere backscatter through the Mie resonances. The Debye-sphere
case additionally compares averaged and staircased dispersive interfaces.
Solver HDF5 files are
treated as local cache data; compact reports, CSV tables, and plots record the
comparison with the independent analytical solution.

.. code-block:: none

    $ python -m testing.validation.validate_plane_wave_dispersive_halfspace --gpu 0
    $ python -m testing.validation.validate_plane_wave_realistic_materials --gpu 0
    $ python -m testing.validation.validate_hertzian_dipole --gpu 0
    $ python -m testing.validation.planar_layered_ntff.validate_point_dipole
    $ python -m testing.validation.validate_dielectric_sphere_rcs --gpu 0
    $ python -m testing.validation.validate_debye_sphere_averaging --gpu 0
    $ python -m testing.validation.validate_pec_sphere_rcs --gpu 0

The OpenMP/Cython angular summation used by the planar-layered transform can
also be compared directly with its independent NumPy implementation:

.. code-block:: none

    $ python -m testing.benchmarking.benchmark_layered_ntff --threads 8

Omit ``--gpu`` to use the CPU. See :download:`the validation README
<../../testing/validation/README.rst>` for the scope of each case and the
output layout.

Apple Metal GPU Benchmarking
=============================

On a Mac with Apple silicon, run the same FDTD scene on the CPU and
Metal GPU with

.. code-block:: console

   python -m testing.benchmarking.benchmark_metal

The defaults use single precision, eight CPU threads, 1 mm cubic cells,
1,500 iterations and ten domain sizes from 50 to 400 cells per side.
Each backend runs one warm-up and three timed repeats at each size.
The order alternates between repeats. Throughput in millions of cell updates
per second uses the median elapsed time of the full ``gprMax.run`` call,
including setup and output. The speedup compares those median times.

The script writes timings and settings to ``metal_benchmark_results.json``
and plots throughput and speedup in ``metal_benchmark_results.png``.
For a short functional check without a plot, use

.. code-block:: console

   python -m testing.benchmarking.benchmark_metal --sizes 24 --iterations 4 --repeats 1 --warmups 0 --no-plot --output /tmp/metal_benchmark.json

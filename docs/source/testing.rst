.. _developer-testing:

**********************
Testing and validation
**********************

The manual validation archive and ReFrame regression data are development
resources and are deliberately not installed by binary wheels or PyPI source
distributions. Clone the gprMax repository when running the workflows in this
section. This keeps ordinary installations compact without removing any
validation material from the project repository.

gprMax uses several complementary forms of testing. They are kept separate
because a fast unit test, a comparison with an analytical solution, an
inter-code research study, and an HPC regression campaign provide different
evidence. A numerical comparison with another solver, for example, must not be
reported as validation against ground truth.

.. list-table:: Testing structure
    :header-rows: 1
    :widths: 22 24 54

    * - Location
      - Mechanism
      - Purpose
    * - ``tests``
      - pytest
      - Automated unit, compact integration, and real-GPU tests
    * - ``testing/validation``
      - Manual scientific drivers
      - Production gprMax results compared with independent analytical
        solutions and quantitative acceptance criteria
    * - ``testing/other_codes``
      - Reproducible studies
      - Comparisons with other numerical solvers; neither result is treated
        as ground truth
    * - ``testing/backend_consistency``
      - Diagnostic drivers
      - CPU/GPU, precision, orientation, and equivalent-configuration parity
    * - ``testing/regression``
      - Diagnostic drivers
      - Larger behavioural matrices without an independent analytical result
    * - ``testing/benchmarking``
      - Benchmark drivers
      - Runtime, memory, throughput, and scaling measurements
    * - ``reframe_tests``
      - ReFrame
      - Whole-model and HPC regression campaigns, including MPI and task-farm
        configurations

The ``testing/models_basic`` and ``testing/models_pmls`` directories contain
legacy compact model collections used by the historical regression workflow.
They can be migrated into the categories above as that workflow is
modernised.

Where to put a shared case
==========================

Start with the action a reader wants to take. A physical model can have
one scene builder and several callers.

* **Run one simulation.** Put the scene in a case folder under
  ``examples/``. Keep model inputs, a short guide and a representative
  figure or compact table together. Put execution behind a main guard
  so importing the scene never starts a solve. The example must run
  from the workspace created by ``python -m gprMax.examples copy``.
* **Investigate an effect.** Import the scene into a driver in
  ``testing/``. Vary a parameter, document the reference and archive
  the measurements consumed by the report. Keep independent analytical
  references separate from the numerical implementation they check.
* **Catch a regression.** Import the smallest representative model into
  a pytest test under ``tests/``. Assert a measurable result and explain
  its tolerance. Write outputs to ``tmp_path``. A fixture for an invalid
  input or an internal solver state can stay beside its test.

For example, ``examples/dgtd/pec_sphere/run_dgtd.py`` builds a sphere and
measures two radiation cuts. The order study under ``testing/dgtd/pec_sphere``
calls that builder for several polynomial orders.
``tests/dgtd/test_curved_benchmarks.py`` checks the model settings and
recomputes the archived errors against Mie theory without rerunning the
full sweep. The buried-pipe tests run one shot from each survey.

.. list-table:: Starting points in a source checkout
   :header-rows: 1
   :widths: 17 27 31 25

   * - Topic
     - Example
     - Study
     - Automated checks
   * - Eigenmode ports
     - :ref:`eigenmode-port-examples`
     - ``testing/eigenmode/ports``
     - ``tests/eigenmode/ports``
   * - Mode tracking
     - :ref:`eigenmode-tracking-examples`
     - ``testing/validation/eigenmode_tracking``
     - ``tests/eigenmode/tracking``
   * - Impedance walls
     - :ref:`impedance-waveguides`
     - ``testing/validation/impedance_surface``
     - ``tests/impedance_surfaces``
   * - DGTD and subgrids
     - :ref:`Standalone <dgtd-pipe>` and :ref:`coupled pipe <dgtd-subgrid-pipe>`
     - ``testing/dgtd``
     - ``tests/dgtd``

Use the domain of the assertion to place a case that spans topics.
For a copper guide, mode continuity across frequency belongs with
tracking, feed matching with ports and the wall-loss law with
impedance surfaces. The shared operator tests in
``tests/fdfd_eigenmode_solver`` check the frequency-domain discretisation.
``tests/test_guide_examples.py`` runs the first Python program of each
guide in an empty directory.

Automated pytest suite
======================

``tests`` is the standard pytest test-suite directory. Install the development
requirements and run the usual CPU selection from the repository root:

.. code-block:: console

    $ python -m pip install -r requirements.txt
    $ python -m pip install -e ".[mpi]"
    $ python -m pytest -m "not gpu and not slow"

The MPI extra is needed for the complete developer test suite. Core serial
users do not need it.

The ``tests.yml`` workflow runs ``-m unit`` on multiple platforms.
In ``pytest.yml`` a dedicated job runs ``-m "not gpu"`` on ``tests/dgtd``
and ``tests/test_guide_examples.py``. Four parallel jobs exclude both
paths and run ``-m "not unit and not gpu and not slow"``. The required
``CPU tests`` check requires all four partitions and the DGTD job to pass.

GPU tests require a separate run. Distributed fractal tests use Python 3.12
with FFTW and ``mpi4py-fft``. Parallel geometry and snapshot tests also
require MPI-enabled HDF5/h5py. To run the complete locally available suite, use

.. code-block:: console

    $ python -m pytest

Small MPI regressions can require more ranks than a CI runner has processor
slots. The pytest configuration enables oversubscription by default for both
older Open MPI and Open MPI 5/PRRTE; MPICH ignores these environment settings.
Explicit user mapping policies are preserved. This is test-only configuration
and does not change the resource policy of ordinary gprMax simulations.

The markers registered in ``pyproject.toml`` are:

``unit``
    Focused tests without a full production solve; compiled dependencies may
    still be required.

``integration``
    Exercises multiple gprMax components together or runs a complete compact
    model. The automated Hertzian-dipole and PEC-sphere comparisons are
    examples.

``gpu``
    Executes on a real CUDA, OpenCL, or Metal device. Tests that inspect generated GPU source or
    use mocks do not receive this marker because they remain ordinary CPU
    tests.

``slow``
    Normally takes more than ten seconds on a development machine.

Markers may overlap. Useful selections include:

.. code-block:: console

    $ python -m pytest -m integration
    $ python -m pytest -m slow
    $ python -m pytest -m gpu --gpu-device 0
    $ python -m pytest -m gpu -k opencl --opencl-device 0
    $ python -m pytest --durations=25

The CUDA index can alternatively be supplied through ``GPRMAX_TEST_GPU``.
Real-device tests skip when the selected device is unavailable. The shared
pytest configuration also selects the local ``shm`` OFI provider by default on
Linux, avoiding unrelated MPI provider initialisation failures during test
collection while preserving an explicit user setting.

:download:`The pytest README <../../tests/README.rst>` contains the concise
command reference, and :download:`the workflow
<../../.github/workflows/pytest.yml>` records the automated CI environment.

Adding pytest coverage
----------------------

Prefer the smallest test that can detect the failure:

* use a unit test for a formula, parser, array transformation, or generated
  kernel contract;
* use ``integration`` when the behaviour requires a compact production FDTD
  run or several gprMax subsystems;
* add ``gpu`` only when real device execution is essential, and obtain the
  device index from the ``gpu_device`` fixture rather than hard-coding zero;
* add ``slow`` when the measured runtime normally exceeds ten seconds; and
* write all temporary solver output below pytest's ``tmp_path`` or
  ``tmp_path_factory`` location.

Run ``python -m pytest --collect-only`` after adding markers. Strict-marker
checking is enabled, so misspelled or unregistered markers fail collection.
New tests should also pass the repository's Black, isort, and pre-commit
checks.

Binary distribution tests
=========================

The ``Binary distributions`` GitHub Actions workflow builds CPython
3.11--3.13 wheels for Linux x86-64, Windows AMD64, macOS x86-64, and macOS
ARM64. It also builds the source distribution. This is deliberately different
from testing an editable source checkout: each repaired wheel is installed in
an isolated environment before any test runs.

``tests/wheel_smoke.py`` then:

* imports every Cython extension, detecting missing OpenMP or other shared
  libraries;
* verifies that build-only C/Cython sources were not installed;
* lists and copies the version-matched packaged examples; and
* imports ``numpy-stl`` and performs an STL voxelisation using the packaged
  ``STLtoVoxel`` example;
* runs a compact CPU model using the installed wheel.

The workflow uses ``auditwheel``, ``delvewheel``, and ``delocate`` through
``cibuildwheel`` to repair platform wheels and bundle permitted shared-library
dependencies. ``twine check`` validates every wheel and source archive.

Pull requests trigger the full build for changes to packaging, compiled
code, package data, packaged examples, package initialisation, entry points
or the distribution tests. Most changes confined to Python modules run the
normal source tests without rebuilding every wheel. The full build also
runs weekly and can be started manually, for example when a Python change
could affect an installed package. The resulting archives are retained as
workflow artifacts but are not automatically published to PyPI.
The separate, manually dispatched ``Release distributions`` workflow reuses
these builders, verifies a complete version-matched artifact set, and can
publish directly through an approval-gated PyPI job, with TestPyPI available
as an independent optional rehearsal. See :doc:`releasing`
for the required account setup and release procedure.

Portable release builds do not use ``-march=native``. Developers may request
a private host-optimised Linux or macOS source build with
``GPRMAX_BUILD_NATIVE=1``; such a build is not suitable for redistribution.

Analytical validation
=====================

The :ref:`DGTD sphere test <dgtd-sphere>` compares the calculated radar
cross section with the Mie solution. See :doc:`DGTD_examples` for the
model inputs and the saved angular cuts.

The higher-resolution drivers in ``testing/validation`` compare normal-incidence
plane-wave reflection, Hertzian-dipole fields and antenna metrics, and PEC or
dielectric sphere RCS with independent Fresnel, dipole, and Mie solutions. The
partial-cutoff rectangular-waveguide model compares generalised TE10
transmission magnitude and phase directly with
:math:`S_{21}=\exp(-j\beta L)`.
The planar-layered NTFF case compares a Huygens surface crossing two material
interfaces with the closed-form three-layer Hertzian-dipole Green function.
A direct-time benchmark reproduces Çapoğlu's PEC-grounded slab for horizontal
and vertical Hertzian dipoles: its retained maximum errors are 0.494 and 0.915
percent of the corresponding analytical peaks. Additional layered-medium
cases compare electric and magnetic dipoles over bare PEC with exact image
theory, validate a dielectric-coated PEC against its exact short-circuited
TE/TM spectrum, reproduce Çapoğlu's eight-layer benchmark, compare interfacial and
finite-height dipoles with the independent asymptotic expressions of Engheta
and Smith, and verify the distance convergence of the GSSI-like pulse-energy
patterns reported by Warren and Giannopoulos.

The direct lossless layered time-domain transform has two additional
cross-formulation checks. Fourier transforms of its four sparse impulse
responses are compared with the established frequency-domain recursion for
random two- to five-layer stacks, both observation exteriors, every source
layer, and electric and magnetic contrast. A production FDTD test then
compares the transient transform spectrum with the independently collected
layered frequency transform for stack normals along x, y, and z. Across the
two retained frequencies and both exteriors, the largest vector difference is
0.390 percent of the frequency-domain result; changing the stack axis gives
identical errors. These are implementation verifications, not an additional
independent analytical solution.

The dispersive studies compare exact pole-residue interface averaging with
the non-averaged staircased representation for planar layers, homogeneous
spheres, and a Debye-core/Lorentz-shell sphere.
They write CSV data, PNG plots, ``summary.json`` acceptance results, and a
human-readable report. Run, for example:

.. code-block:: console

    $ python -m testing.validation.validate_hertzian_dipole --gpu 0
    $ python -m testing.validation.planar_layered_ntff.validate_point_dipole
    $ python -m testing.validation.planar_layered_ntff.validate_capoglu_paper --gpu 0
    $ python -m testing.validation.planar_layered_ntff.validate_engheta_interfacial_dipoles --gpu 0
    $ python -m testing.validation.planar_layered_ntff.validate_smith_dipole_height --gpu 0
    $ python -m testing.validation.planar_layered_ntff.validate_gssi_energy_convergence --gpu 0
    $ python -m testing.validation.validate_rational_network_literature
    $ python -m testing.validation.validate_pec_sphere_rcs --gpu 0
    $ python -m testing.validation.validate_debye_sphere_averaging --gpu 0
    $ python -m testing.validation.dispersive_averaging.validate_multilayer_fdtd
    $ python -m testing.validation.dispersive_averaging.validate_core_shell_fdtd --gpu 0
    $ python -m gprMax \
        testing/validation/rectangular_waveguide_partial_cutoff/rectangular_waveguide_partial_cutoff.in \
        --hide-progress-bars
    $ python testing/validation/rectangular_waveguide_partial_cutoff/plot_partial_cutoff.py

Omit ``--gpu`` to use the CPU solver. These full-resolution cases can take
minutes and are intentionally not all part of routine CI. Compact FDTD
counterparts are retained in pytest where they provide practical regression
coverage.

See :ref:`Analytical comparisons <analytical-comparisons>` for the formulae,
plots, and current quantitative results, and :download:`the validation README
<../../testing/validation/README.rst>` for commands and output policy.

Other-code and diagnostic studies
=================================

``testing/other_codes`` contains reproducible inter-code comparisons. The
current MATLAB Antenna Toolbox suite covers dipole, monopole, bow-tie, patch,
helix, array, port, and PEC-plate RCS models. Retained MAT files allow the
Python comparison scripts to be rerun without access to MATLAB. These studies
report agreement and modelling differences but do not define correctness
solely from another numerical solver.

See :ref:`Numerical comparisons <numerical-comparisons>` for representative
plots and links to every case. Backend-only parity studies belong under
``testing/backend_consistency``; larger diagnostic matrices without an exact
reference belong under ``testing/regression``.

Generated-data policy
=====================

Source-controlled evidence should be compact and reviewable: scripts, input
models, analytical or independently generated reference data, CSV tables,
JSON metrics, reports, and selected plots. Large gprMax HDF5 outputs, VTK
geometry, NumPy caches, and Python bytecode are reproducible working products
and should normally remain ignored. A saved output from an earlier gprMax run
is regression data, not an independent analytical reference.

ReFrame suite
=============

ReFrame is retained for whole-model and HPC regression testing. It launches
complete gprMax jobs, manages machine configurations and dependencies, and can
exercise serial, MPI, task-farm, snapshot, geometry, and Python-API variants.
It is not a replacement for focused pytest unit tests or analytical
validation. See the :doc:`ReFrame Test Suite <reframe_test_suite>` page for
installation, filtering, test classes, mixins, and regression checks.

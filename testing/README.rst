============================
Extended testing and studies
============================

The material here complements the focused automated test suite in ``tests``.
Start with a runnable model in `examples <../examples/README.rst>`_.
Reuse its scene here for a comparison and keep fast acceptance checks
in `tests <../tests/README.rst>`_. See the
`placement guide <../docs/source/testing.rst#where-to-put-a-shared-case>`_
for cases that span more than one topic.

``dgtd``
    `DGTD studies <dgtd/README.md>`_ cover subgrid stability, coupling,
    refinement, scattering error and antenna benchmarks.

``eigenmode``
    `Port and tracking checks <eigenmode/README.rst>`_ exercise driven
    waveguides, mode identification, symmetry and field profiles.
    Analytical studies of `mode tracking <validation/eigenmode_tracking/README.rst>`_
    and `impedance walls <validation/impedance_surface/README.rst>`_
    live under ``validation/``.

``validation``
    End-to-end gprMax results compared with independent analytical solutions.
    These cases may define quantitative correctness criteria and PASS/FAIL
    thresholds.

``other_codes``
    Numerical inter-code comparisons. Neither solver is ground truth, so
    these report differences rather than claim correctness validation.

``backend_consistency``
    Comparisons across compute backends, precision modes, orientations, or
    equivalent configurations. These detect inconsistencies but cannot prove
    that all compared implementations are physically correct.

``regression``
    Larger behavioural and diagnostic matrices without an independent
    analytical solution.

``benchmarking``
    Performance, memory, and scaling measurements.

``models_basic`` and ``models_pmls``
    Legacy compact model collections used by the historical regression
    workflow. They can be migrated into the categories above as that workflow
    is modernised.

``experimental``
    Experimental-measurement studies and associated models.

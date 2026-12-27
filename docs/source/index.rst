*****************
gprMax User Guide
*****************

Start with :doc:`inc_README` to install gprMax. For a first Python
simulation, :doc:`solver_api` runs the same pulse on a Yee grid and a
triangular mesh, then compares the recorded fields.

.. toctree::
    :maxdepth: 2
    :caption: Introduction

    inc_README
    release_notes
    migration_v3_v4
    features
    gprmodelling
    faqs


.. toctree::
    :maxdepth: 2
    :caption: Usage

    input_hash_cmds
    input_api
    solver_api
    helix
    sources_ports
    studies
    material_databases
    output

.. toctree::
    :maxdepth: 2
    :caption: DGTD and subgrids

    DGTD
    DGTD_2D
    DGTD_subgrid
    dgtd_examples
    dgtd_cuda_modes

.. toctree::
    :maxdepth: 2
    :caption: Impedance surfaces and modal ports

    impedance_surfaces
    eigenmode_port
    eigenmode_tracking

.. toctree::
    :maxdepth: 1
    :caption: Theory and validation

    DGTD_theory
    DGTD_subgrid_theory
    impedance_surfaces_theory
    eigenmode_port_theory
    eigenmode_tracking_theory

.. toctree::
    :maxdepth: 2
    :caption: Examples

    examples_simple_2D
    examples_antennas
    examples_advanced

.. toctree::
    :maxdepth: 2
    :caption: Toolboxes

    inc_GPRAntennaModels
    inc_AntennaPatterns
    inc_Optimisation
    inc_AustinMan
    inc_DebyeFit
    inc_LandmineModels
    inc_Materials
    inc_GeometryImport
    inc_STLtoVoxel
    inc_STEPtoVoxel
    inc_gprMaxLogo
    inc_ImpulseResponse
    inc_SFCW
    inc_FMCW
    inc_Marimo
    inc_Plotting
    inc_Utilities

.. toctree::
    :maxdepth: 2
    :caption: Performance

    accelerators
    hpc
    benchmarking

.. toctree::
    :maxdepth: 2
    :caption: Accuracy

    comparisons_analytical
    comparisons_numerical

.. toctree::
    :maxdepth: 2
    :caption: Developers

    contributing
    releasing
    testing
    reframe_test_suite

.. toctree::
    :maxdepth: 2
    :caption: Appendices

    references

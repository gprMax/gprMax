*****************
gprMax User Guide
*****************

Start with :doc:`inc_README` to install gprMax. To choose a solver,
:doc:`DGTD_migration` shows the same cylinder on three meshes and explains
how to move an existing model between them. See :doc:`DGTD_API_reference`
for command placement, supported dimensions and argument defaults.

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
    helix
    sources_ports
    studies
    material_databases
    output

.. toctree::
    :maxdepth: 2
    :caption: Solver choice and DGTD

    DGTD_migration
    DGTD
    DGTD_subgrid
    DGTD_API_reference
    DGTD_theory
    DGTD_subgrid_theory

.. toctree::
    :maxdepth: 2
    :caption: Impedance surfaces and modal ports

    impedance_surfaces
    eigenmode_port
    eigenmode_tracking

.. toctree::
    :maxdepth: 1
    :caption: Impedance and port theory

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

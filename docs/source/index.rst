*****************
gprMax User Guide
*****************

Install gprMax
==============

Choose one command for your Python environment. Each includes gprMax,
and you can add extras later. For an unreleased version, follow the
:ref:`source installation instructions <installation-source>`.

For **FDTD** with the built-in geometry library, run

.. code-block:: bash

   pip install gprMax

For **DGTD and CAD**, install the Gmsh mesher and the OpenCASCADE tools
together. This also enables STEP import and voxelization for FDTD.

.. code-block:: bash

   pip install "gprMax[cad,dgtd]"

For :doc:`DGTD meshing <DGTD_mesh>` with the built-in shapes, run

.. code-block:: bash

   pip install "gprMax[dgtd]"

For :doc:`CAD modelling and STEP exchange <CAD>` alone, run

.. code-block:: bash

   pip install "gprMax[cad]"

The :doc:`CST toolbox <inc_CST>` reads supported frequency-domain projects,
runs them with DGTD and exports results for inspection in CST. The
``cst`` extra includes both CAD and DGTD dependencies.

.. code-block:: bash

   pip install "gprMax[cst]"

You still need a valid CST front-end licence to create or reopen a project
in CST. Agreement between the two solvers is not guaranteed.
See :doc:`inc_README` for supported platforms and source builds.

Run a first model
=================

* **Start with FDTD.** Follow :doc:`examples_simple_2D` to record the
  reflection from a buried cylinder.
* **Choose a mesh.** :ref:`dgtd-migration` shows the same cylinder on
  three meshes. Try :ref:`standalone DGTD <dgtd-ascan>` for a fitted
  mesh throughout the model or :ref:`a DGTD subgrid <dgtd-targets>` for
  a local feature inside a Yee grid.
* **Model a conducting wall.** :ref:`impedance-surfaces` compares a copper
  block with a perfect conductor and shows how to fit the surface law.
* **Measure reflection and transmission.** Start with the
  :ref:`two-port waveguide <eigenmode-first-model>`. Use
  :doc:`eigenmode_tracking` to check that each mode keeps its identity
  across the frequency band.
* **Look up a command or result.** See :doc:`input_api` and
  :doc:`input_hash_cmds` for input syntax, :ref:`dgtd-api-reference` for
  command placement and :doc:`output` for HDF5 paths and sample times.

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
    :caption: Geometry and CAD

    CAD

.. toctree::
    :maxdepth: 2
    :caption: Solver choice and DGTD

    DGTD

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
    inc_CST
    inc_STLtoVoxel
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
